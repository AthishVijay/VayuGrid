"""Non-blocking graph manager.

Lifespan startup: load cached static graph + best_model.pt (or physics-regularised IDW fallback,
flagged in /health). Every 15 min (APScheduler) it ingests KSPCB + CPCB + Open-Meteo, updates
ONLY the dynamic tensors, runs torch.no_grad() inference in a worker thread, and atomically swaps
an immutable `InferenceState` (pre-serialised GeoJSON + KD-tree) so requests never block.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import torch
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from scipy.spatial import cKDTree

from data_pipeline import naqi
from data_pipeline.etl import IngestionResult, run_ingestion_cycle
from data_pipeline.history_builder import CAMS_DEFAULT, estimated_station_values, fetch_cams_current
from data_pipeline.schemas import StationSnapshot
from data_pipeline.settings import BENGALURU_WEATHER_BBOX, get_settings
from data_pipeline.stations import BY_ID, REGISTRY, haversine_km
from graph_engine.edge_builder import edge_attributes
from graph_engine.layer_injector import DYNAMIC_FEATURES, BackgroundObs, DynamicLayerInjector, DynamicLayers, StationObs, idw, weather_obs_from_points
from graph_engine.pyg_converter import NODE_FEATURES, node_features
from graph_engine.road_graph import StaticGraph, load_static_graph
from ml_core.dataset import prior_from_dyn
from ml_core.model import HORIZONS, confidence_score, mc_dropout_predict
from ml_core.train_loso import BEST_CKPT, load_checkpoint

from .explain import build_drivers

log = logging.getLogger(__name__)
REFRESH_MIN_INTERVAL_S = 60.0
# Provenance of the GNN's `traffic` input feature (reported in /health so nobody mistakes it for measured traffic).
TRAFFIC_INPUT = {
    "kind": "assumed_proxy", "measured": False,
    "description": ("Fixed Bengaluru time-of-day congestion profile (IST peaks 08:30-11:00 and 17:30-21:00, x0.75 at weekends) "
                    "multiplied by an OSM road-class weight. It is not live traffic. The checkpoint was trained with this proxy."),
    "experiment": "ml_core/traffic_experiment.py (LOSO ablation; see /api/v1/benchmarks -> traffic_experiment)",
}


@dataclass(frozen=True)
class InferenceState:
    rebuilt_at: datetime
    node_pred: np.ndarray            # [N, 4] pm25, pm10, no2, aqi
    node_conf: np.ndarray            # [N]
    seg_pred: np.ndarray             # [S, 4]
    seg_conf: np.ndarray
    seg_tree: cKDTree                # over segment midpoints (metres)
    geojson_bytes: bytes
    stations: list[dict]
    wind_features: list[dict]
    ingestion: IngestionResult
    inference_s: float
    model_mode: str
    node_h: np.ndarray = None        # [N, H, 4] forecasts at HORIZONS (h=0 nowcast)
    seg_h: np.ndarray = None         # [S, H] segment AQI per horizon
    seg_us_h: np.ndarray = None      # [S, H] segment US EPA AQI per horizon (display switch)
    horizons: tuple = HORIZONS


@dataclass
class GraphManager:
    preset: str = field(default_factory=lambda: get_settings().graph_preset)
    graph: StaticGraph | None = None
    model: torch.nn.Module | None = None
    scaler: object | None = None
    checkpoint_note: str = ""
    state: InferenceState | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=12))
    scheduler: AsyncIOScheduler | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _last_manual: float = 0.0
    mc_samples: int = 3
    cams: list = field(default_factory=list)
    cams_mode: str = "disabled"
    _last_hist: datetime | None = None

    # ------------------------------------------------------------------ lifecycle
    def load(self) -> None:
        self.graph = load_static_graph(self.preset)          # cached topology (built once if missing)
        self.injector = DynamicLayerInjector(self.graph)
        seg = self.graph.raw["segments"]
        self.seg_u, self.seg_v = seg["u"].numpy(), seg["v"].numpy()
        mids = np.array([np.mean(c, axis=0) for c in seg["coords"]])           # lon, lat
        self.seg_mid_xy = self.graph.proj.to_xy(mids[:, 0], mids[:, 1])
        if BEST_CKPT.exists():
            try:
                model, scaler, meta = load_checkpoint(BEST_CKPT)
                if meta.get("node_features") != NODE_FEATURES:
                    raise ValueError("checkpoint feature layout differs from current graph features")
                self.model, self.scaler = model, scaler
                self.history = deque(maxlen=model.cfg.seq_len)
                self.horizons = tuple(model.cfg.horizons)
                self.checkpoint_note = f"loaded {BEST_CKPT.name} (trained {meta.get('trained_at', '?')[:19]}, preset {meta.get('preset')})"
            except Exception as exc:  # noqa: BLE001
                self.model, self.checkpoint_note = None, f"checkpoint unusable ({exc}); physics-regularised IDW fallback"
        else:
            self.checkpoint_note = "best_model.pt missing; physics-regularised IDW fallback"
        log.info("graph %s: %d nodes / %d segments; %s", self.preset, self.graph.num_nodes, self.graph.num_segments, self.checkpoint_note)

    horizons: tuple = HORIZONS

    @property
    def model_mode(self) -> str:
        return "gnn" if self.model is not None else "idw_fallback"

    async def start(self, live: bool | None = None) -> None:
        self.load()
        await self.refresh(live=False)                         # instant offline state → endpoints ready
        s = get_settings()
        live = s.enable_live_fetch if live is None else live
        if live:
            asyncio.get_running_loop().create_task(self._safe_refresh())   # first live cycle in background
        self.scheduler = AsyncIOScheduler(timezone="Asia/Kolkata")
        self.scheduler.add_job(self._safe_refresh, "interval", minutes=s.refresh_interval_minutes, id="graph_refresh",
                               max_instances=1, coalesce=True, replace_existing=True)
        self.scheduler.start()

    async def stop(self) -> None:
        if self.scheduler and self.scheduler.running:
            self.scheduler.shutdown(wait=False)

    async def _safe_refresh(self) -> None:
        try:
            await self.refresh()
        except Exception:  # noqa: BLE001
            log.exception("scheduled refresh failed; keeping previous state")

    def manual_refresh_allowed(self) -> tuple[bool, float]:
        wait = REFRESH_MIN_INTERVAL_S - (time.monotonic() - self._last_manual)
        return wait <= 0, max(0.0, wait)

    def mark_manual(self) -> None:
        self._last_manual = time.monotonic()

    # ------------------------------------------------------------------ refresh cycle
    async def refresh(self, live: bool | None = None) -> InferenceState:
        async with self._lock:
            ing = await run_ingestion_cycle(live=live, persist=live is not False)
            use_net = get_settings().enable_live_fetch if live is None else bool(live)
            if use_net:
                self.cams, self.cams_mode = await fetch_cams_current(now=ing.ran_at)
            est = self._estimated_snapshots(ing.ran_at)
            if ing.freshness == "fallback":            # no fresh observations → real-data climatology estimates
                if est:
                    ing.live_snapshots = est
            else:                                      # live CPCB feed drives the model; registry stations it lacks
                self._fill_missing_stations(ing, est)  # get a bias-corrected estimate (display only, labelled EST)
            self._add_offline_stations(ing)
            new_state = await asyncio.to_thread(self._infer, ing)
            self.state = new_state                             # atomic reference swap
            return new_state

    def _estimated_snapshots(self, now: datetime) -> list[StationSnapshot]:
        out = []
        for e in estimated_station_values(now, self.cams or None):
            c = {p: round(e[p], 1) for p in ("pm25", "pm10", "no2") if np.isfinite(e[p])}
            a = naqi.aqi_vec(e["pm25"], e["pm10"], e["no2"])
            aqi = int(round(float(a))) if np.isfinite(a) else None
            subs = {p: round(float(naqi.sub_index_vec(p, v)), 1) for p, v in c.items()}
            out.append(StationSnapshot(e["station_id"], e["name"], "ESTIMATED", e["lat"], e["lon"], now, aqi, subs, c,
                                       naqi.CONCENTRATION, e["zone"]))
        return out

    @staticmethod
    def _fill_missing_stations(ing: IngestionResult, est: list[StationSnapshot]) -> None:
        """Stations absent from the live feed: climatology estimate × today's live/estimate ratio, measured at the
        stations that ARE live (median per pollutant). Replaces stale monthly-PDF values in the station list only;
        the model is driven by real live readings alone."""
        live = {s.station_id: s for s in ing.live_snapshots}
        est_by = {e.station_id: e for e in est}
        ratio = {}
        for p in ("pm25", "pm10", "no2"):
            r = [live[k].concentrations[p] / e.concentrations[p] for k, e in est_by.items()
                 if k in live and p in live[k].concentrations and e.concentrations.get(p, 0) > 0]
            ratio[p] = float(np.clip(np.median(r), 0.4, 2.5)) if len(r) >= 2 else 1.0
        by_id = {s.station_id: i for i, s in enumerate(ing.snapshots)}
        for e in est:
            if e.station_id in live:
                continue
            c = {p: round(v * ratio.get(p, 1.0), 1) for p, v in e.concentrations.items()}
            a = naqi.aqi_vec(c.get("pm25", np.nan), c.get("pm10", np.nan), c.get("no2", np.nan))
            snap = StationSnapshot(e.station_id, e.name, "ESTIMATED", e.lat, e.lon, e.timestamp,
                                   int(round(float(a))) if np.isfinite(a) else None,
                                   {p: round(float(naqi.sub_index_vec(p, v)), 1) for p, v in c.items()}, c, naqi.CONCENTRATION, e.zone)
            if e.station_id in by_id:
                ing.snapshots[by_id[e.station_id]] = snap
            else:
                ing.snapshots.append(snap)

    @staticmethod
    def _add_offline_stations(ing: IngestionResult) -> None:
        """Registry stations with no reading at all (e.g. a CPCB site not reporting) still appear, as OFFLINE."""
        have = {s.station_id for s in ing.snapshots} | {s.station_id for s in ing.live_snapshots}
        for m in REGISTRY:
            if m.station_id not in have:
                ing.snapshots.append(StationSnapshot(m.station_id, m.name, "OFFLINE", m.lat, m.lon, ing.ran_at, None, {}, {},
                                                     naqi.CONCENTRATION, m.zone))

    def _station_obs(self, ing: IngestionResult) -> list[StationObs]:
        out = []
        for s in ing.live_snapshots:
            c = s.concentrations
            if "pm25" in c or "pm10" in c:
                out.append(StationObs(s.station_id, s.lat, s.lon, c.get("pm25", np.nan), c.get("pm10", np.nan), c.get("no2", np.nan)))
        return out

    def _background(self) -> list[BackgroundObs]:
        return [BackgroundObs(c["lat"], c["lon"], c["pm25"], c["pm10"], c["no2"]) for c in self.cams]

    def _infer(self, ing: IngestionResult) -> InferenceState:
        t0 = time.perf_counter()
        g = self.graph
        stations = self._station_obs(ing)
        dyn = self.injector.build(stations, weather_obs_from_points(ing.weather), ing.ran_at, background=self._background() or None)
        if not self.history:
            self.history.extend([dyn] * self.history.maxlen)  # cold start: replicate current snapshot
        elif self._last_hist is not None and (ing.ran_at - self._last_hist).total_seconds() < 50 * 60:
            self.history[-1] = dyn                             # model steps are hourly: refresh the current hour
        else:
            self.history.append(dyn)
        if self._last_hist is None or (ing.ran_at - self._last_hist).total_seconds() >= 50 * 60:
            self._last_hist = ing.ran_at
        dist_km = torch.from_numpy(dyn.features[:, DYNAMIC_FEATURES.index("dist_to_station_km")])
        if self.model is not None:
            xs = torch.stack([self.scaler.transform(node_features(g, d)) for d in self.history])
            eas = torch.stack([edge_attributes(g.edge_index, g.node_xy, g.raw["edge_road_flag"], d.wind_uv) for d in self.history])
            with torch.no_grad():
                mean, std = mc_dropout_predict(self.model, xs, g.edge_index, eas, prior_from_dyn(dyn), n_samples=self.mc_samples)
            node_h = np.clip(mean.numpy(), 0, None)
            pred = node_h[:, 0]
            conf = confidence_score(dist_km, mean[:, 0, 3], std[:, 0, 3]).numpy()
        else:
            pred = np.clip(self._physics_idw(dyn), 0, None)
            node_h = np.repeat(pred[:, None, :], len(self.horizons), axis=1)
            conf = confidence_score(dist_km, torch.from_numpy(pred[:, 3]), torch.from_numpy(pred[:, 3]) * 0.1).numpy()
        seg_h = (node_h[self.seg_u, :, 3] + node_h[self.seg_v, :, 3]) / 2.0
        seg_c = (node_h[self.seg_u, :, :3] + node_h[self.seg_v, :, :3]) / 2.0
        seg_us_h = np.nan_to_num(naqi.us_aqi_vec(seg_c[..., 0], seg_c[..., 1], seg_c[..., 2]))
        seg_pred = (pred[self.seg_u] + pred[self.seg_v]) / 2.0
        seg_conf = (conf[self.seg_u] + conf[self.seg_v]) / 2.0
        geo = self._geojson(seg_pred, seg_conf, ing, seg_h, seg_us_h)
        st = self._stations_payload(ing, pred)
        wind = self._wind_grid(ing)
        return InferenceState(ing.ran_at, pred, conf, seg_pred, seg_conf, cKDTree(self.seg_mid_xy), geo, st, wind, ing,
                              round(time.perf_counter() - t0, 3), self.model_mode, node_h, seg_h, seg_us_h, tuple(self.horizons))

    def _physics_idw(self, dyn: DynamicLayers) -> np.ndarray:
        """IDW prior + wind-aligned advective smoothing over directed road edges (no learned weights)."""
        j = DYNAMIC_FEATURES.index("idw_pm25")
        y = dyn.features[:, j:j + 3].astype(np.float64).copy()
        if not dyn.station_nodes:
            y[:] = [40.0, 80.0, 25.0]
        ea = edge_attributes(self.graph.edge_index, self.graph.node_xy, self.graph.raw["edge_road_flag"], dyn.wind_uv).numpy()
        src, dst = self.graph.edge_index.numpy()
        w = np.where(ea[:, 3] > 0, ea[:, 3], 0.0) * ea[:, 2] / (1.0 + ea[:, 0]) + 0.2 / (1.0 + ea[:, 0])
        traffic = dyn.traffic[:, None]
        for _ in range(3):
            num = np.zeros_like(y)
            np.add.at(num, dst, w[:, None] * y[src])
            den = np.zeros(len(y))
            np.add.at(den, dst, w)
            upwind = np.divide(num, den[:, None], out=y.copy(), where=den[:, None] > 0)
            y = 0.7 * y + 0.3 * upwind
        y *= 1.0 + 0.08 * (traffic - traffic.mean())           # mild road-class traffic modulation
        obs = dyn.station_mask
        y[obs] = dyn.features[obs, 0:3]
        aqi = np.array([naqi.aqi_from_concentrations({"pm25": a, "pm10": b, "no2": c})[0] for a, b, c in y], dtype=np.float64)
        return np.column_stack([y, aqi])

    def trajectory(self, station_id: str | None = None) -> dict:
        """Model forecasts at the station's graph node for every trained horizon vs persistence."""
        st = self.state
        hz = list(st.horizons)
        stn = next((s for s in st.stations if s["station_id"] == station_id), None) if station_id else None
        series = []
        if stn is not None:
            node, d = self._node_lookup(stn["lat"], stn["lon"])
            inside = d <= 750
            for k, h in enumerate(hz):
                v = st.node_h[node, k] if inside else None
                series.append({"horizon_h": h, "label": "Now" if h == 0 else f"+{h}h",
                               "gnn": int(round(float(v[3]))) if v is not None else None,
                               "pm25": round(float(v[0]), 1) if v is not None else None, "persistence": stn["aqi"],
                               "gnn_us": naqi.us_aqi(*map(float, v[:3])) if v is not None else None,
                               "persistence_us": stn.get("us_aqi")})
        city = [int(round(float(np.median(st.node_h[:, k, 3])))) for k in range(len(hz))]
        city_us = [int(np.median(naqi.us_aqi_vec(st.node_h[:, k, 0], st.node_h[:, k, 1], st.node_h[:, k, 2]))) for k in range(len(hz))]
        return {"rebuilt_at": st.rebuilt_at.isoformat(), "horizons": hz, "city_median": city, "city_median_us": city_us, "station_id": station_id,
                "method": ("WindAwareSTGNN direct multi-horizon forecast (trained heads for each horizon)" if st.model_mode == "gnn"
                           else "IDW fallback (constant)") + "; persistence = latest station value",
                "series": series}

    # ------------------------------------------------------------------ payload builders
    def _geojson(self, seg_pred: np.ndarray, seg_conf: np.ndarray, ing: IngestionResult, seg_h: np.ndarray,
                 seg_us_h: np.ndarray) -> bytes:
        seg = self.graph.raw["segments"]
        feats = []
        for i, coords in enumerate(seg["coords"]):
            a = int(round(seg_pred[i, 3]))
            b = naqi.band_for(a)
            feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                          "properties": {"segment_id": i, "aqi": a, "pm25": round(float(seg_pred[i, 0]), 1),
                                         "pm10": round(float(seg_pred[i, 1]), 1), "no2": round(float(seg_pred[i, 2]), 1),
                                         "naqi_band": b.name, "color": b.color, "confidence": round(float(seg_conf[i]), 3),
                                         "road_class": seg["road_class"][i], "name": seg["name"][i],
                                         **{f"aqi_h{h}": int(round(float(seg_h[i, k]))) for k, h in enumerate(self.horizons) if h},
                                         **{(f"us_aqi_h{h}" if h else "us_aqi"): int(seg_us_h[i, k]) for k, h in enumerate(self.horizons)}}})
        spd, frm = self._city_wind(ing)
        meta = {"rebuilt_at": ing.ran_at.isoformat(), "model_mode": self.model_mode, "preset": self.preset,
                "wind_speed_ms": round(spd, 2), "wind_from_deg": round(frm, 1), "data_freshness": ing.freshness,
                "num_segments": len(feats), "horizons": list(self.horizons), "cams": self.cams_mode}
        return json.dumps({"type": "FeatureCollection", "features": feats, "metadata": meta}, separators=(",", ":")).encode()

    @staticmethod
    def _city_wind(ing: IngestionResult) -> tuple[float, float]:
        from data_pipeline.weather_fetcher import wind_uv
        uv = np.array([wind_uv(p.wind_speed_ms, p.wind_from_deg) for p in ing.weather]) if ing.weather else np.zeros((1, 2))
        u, v = uv.mean(0)
        return float(math.hypot(u, v)), float((math.degrees(math.atan2(-u, -v)) + 360) % 360)

    def _node_lookup(self, lat: float, lon: float) -> tuple[int, float]:
        d, i = self.graph.tree.query(self.graph.proj.to_xy(np.array([lon]), np.array([lat]))[0])
        return int(i), float(d)

    def _stations_payload(self, ing: IngestionResult, pred: np.ndarray) -> list[dict]:
        live_by_id = {s.station_id: s for s in ing.live_snapshots}
        snaps = {s.station_id: s for s in ing.snapshots}
        for s in ing.live_snapshots:   # real KSPCB/CPCB records keep precedence (with their own timestamp);
            cur = snaps.get(s.station_id)  # the synthetic nowcast only fills stations that have no real record
            if cur is None or (cur.source == "SYNTHETIC" and s.timestamp > cur.timestamp) or (s.source != "SYNTHETIC" and s.timestamp > cur.timestamp):
                snaps[s.station_id] = s
        out = []
        for s in sorted(snaps.values(), key=lambda x: -(x.aqi or 0)):
            node, d = self._node_lookup(s.lat, s.lon)
            pa = int(round(pred[node, 3])) if d <= 750 else None
            pus = naqi.us_aqi(*map(float, pred[node, :3])) if d <= 750 else None
            b = naqi.band_for(s.aqi) if s.aqi is not None else None
            c = s.concentrations
            out.append({"station_id": s.station_id, "name": s.name, "source": s.source, "lat": s.lat, "lon": s.lon, "zone": s.zone,
                        "timestamp": s.timestamp.isoformat(), "value_type": s.value_type, "aqi": s.aqi,
                        "operator": BY_ID[s.station_id].operator if s.station_id in BY_ID else None,
                        "us_aqi": naqi.us_aqi(c.get("pm25"), c.get("pm10"), c.get("no2")) if s.aqi is not None else None,
                        "naqi_band": b.name if b else None, "color": b.color if b else "#6b7280", "pm25": c.get("pm25"), "pm10": c.get("pm10"), "no2": c.get("no2"),
                        "sub_indices": s.sub_indices, "predicted_aqi": pa, "predicted_us_aqi": pus,
                        "delta": (pa - s.aqi) if (pa is not None and s.aqi is not None) else None,
                        "is_live": live_by_id.get(s.station_id) is s, "stuck_pollutants": s.stuck_pollutants})
        return out

    def _wind_grid(self, ing: IngestionResult, n: int = 7) -> list[dict]:
        from data_pipeline.weather_fetcher import wind_uv
        if not ing.weather:
            return []
        s, nn, w, e = BENGALURU_WEATHER_BBOX
        lats, lons = np.meshgrid(np.linspace(s, nn, n), np.linspace(w, e, n), indexing="ij")
        tgt = np.column_stack([lons.ravel(), lats.ravel()])
        src = np.array([[p.lon, p.lat] for p in ing.weather])
        uv = idw(tgt, src, np.array([wind_uv(p.wind_speed_ms, p.wind_from_deg) for p in ing.weather]), eps_m=1e-4)
        feats = []
        for (lo, la), (u, v) in zip(tgt, uv):
            spd = math.hypot(u, v)
            frm = (math.degrees(math.atan2(-u, -v)) + 360) % 360
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(float(lo), 5), round(float(la), 5)]},
                          "properties": {"speed_ms": round(spd, 2), "from_deg": round(frm, 1), "to_deg": round((frm + 180) % 360, 1),
                                         "u": round(float(u), 3), "v": round(float(v), 3)}})
        return feats

    # ------------------------------------------------------------------ queries
    def _station_idw(self, lat: float, lon: float) -> tuple[float, float, float, float, float]:
        """Plain inverse-distance weighting over live station readings (no wind, no road graph): the baseline the GNN is
        compared against. Returns pm25, pm10, no2, aqi, distance to the nearest station (km)."""
        live = [{"lat": o.lat, "lon": o.lon, "pm25": o.pm25, "pm10": o.pm10, "no2": o.no2} for o in self._station_obs(self.state.ingestion)]
        src = np.array([[s["lon"], s["lat"]] for s in live]).reshape(-1, 2)
        vals = np.array([[s["pm25"], s["pm10"], s["no2"]] for s in live], dtype=float).reshape(-1, 3)
        est = []
        for k, dflt in enumerate((40.0, 80.0, 25.0)):
            ok = np.isfinite(vals[:, k])
            est.append(float(idw(np.array([[lon, lat]]), src[ok], vals[ok, k], eps_m=1e-4)[0]) if ok.any() else dflt)
        pm25, pm10, no2 = est
        dmin = min((haversine_km(lat, lon, s["lat"], s["lon"]) for s in live), default=10.0)
        return pm25, pm10, no2, float(naqi.aqi_vec(pm25, pm10, no2)), dmin

    def point_facts(self, lat: float, lon: float) -> dict:
        """Point prediction plus the facts behind it (IDW baseline, wind, road, assumed traffic, dominant pollutant)."""
        st = self.state
        node, d_node = self._node_lookup(lat, lon)
        xy = self.graph.proj.to_xy(np.array([lon]), np.array([lat]))[0]
        d_seg, seg_id = st.seg_tree.query(xy)
        within = d_node <= 400.0
        i_pm25, i_pm10, i_no2, i_aqi, dmin = self._station_idw(lat, lon)
        if within:
            pm25, pm10, no2, aqi = st.seg_pred[seg_id]
            conf = float(st.seg_conf[seg_id])
            us_now = naqi.us_aqi(float(pm25), float(pm10), float(no2))
        else:   # outside the cached graph: city-wide IDW over live stations, lower confidence
            pm25, pm10, no2, aqi = i_pm25, i_pm10, i_no2, i_aqi
            us_now = naqi.us_aqi(pm25, pm10, no2)
            conf = float(np.clip(0.6 * math.exp(-dmin / 4.0), 0.05, 0.6))
        b = naqi.band_for(aqi)
        near = None
        cands = [s for s in st.stations if s["aqi"] is not None]
        if cands:
            s = min(cands, key=lambda s: haversine_km(lat, lon, s["lat"], s["lon"]))
            near = {"station_id": s["station_id"], "name": s["name"], "source": s["source"],
                    "distance_km": round(haversine_km(lat, lon, s["lat"], s["lon"]), 3), "aqi": s["aqi"],
                    "us_aqi": s.get("us_aqi"), "timestamp": s["timestamp"], "lat": s["lat"], "lon": s["lon"]}
        _, subs = naqi.aqi_from_concentrations({"pm25": float(pm25), "pm10": float(pm10), "no2": float(no2)})
        dom = max(subs, key=subs.get) if subs else None
        spd, frm = self._city_wind(st.ingestion)
        seg = self.graph.raw["segments"]
        traffic = float(self.history[-1].traffic[node]) if (within and self.history) else None
        return {"lat": lat, "lon": lon, "aqi": int(round(aqi)), "us_aqi": us_now, "naqi_band": b.name, "color": b.color,
                "pollutants": {"pm25": round(float(pm25), 1), "pm10": round(float(pm10), 1), "no2": round(float(no2), 1)},
                "confidence": round(conf, 3), "advisory": b.advisory, "nearest_station": near,
                "segment_id": int(seg_id) if within else None, "node_distance_m": round(d_node, 1), "within_graph": within,
                "forecast": [{"horizon_h": h, "aqi": (int(round(float(st.seg_h[seg_id, k]))) if within else int(round(aqi))),
                              "us_aqi": (int(st.seg_us_h[seg_id, k]) if within else us_now)}
                             for k, h in enumerate(st.horizons)],
                "model_mode": st.model_mode, "rebuilt_at": st.rebuilt_at.isoformat(),
                "idw_baseline_aqi": int(round(i_aqi)),
                "wind_speed_ms": round(spd, 2) if st.ingestion.weather else None, "wind_from_deg": round(frm, 1),
                "road_class": seg["road_class"][seg_id] if within else None, "road_name": (seg["name"][seg_id] or None) if within else None,
                "traffic_proxy": round(traffic, 3) if traffic is not None else None,
                "dominant_pollutant": dom, "dominant_sub_index": round(float(subs[dom]), 1) if dom else None}

    def point(self, lat: float, lon: float) -> dict:
        f = self.point_facts(lat, lon)
        f["drivers"], f["summary"] = build_drivers(f)
        return f

    def health(self) -> dict:
        st = self.state
        snaps = st.ingestion.snapshots if st else []
        return {
            "status": "ok" if st else "starting", "model_mode": self.model_mode, "checkpoint_loaded": self.model is not None,
            "checkpoint_note": self.checkpoint_note, "graph_preset": self.preset,
            "num_nodes": self.graph.num_nodes if self.graph else 0, "num_segments": self.graph.num_segments if self.graph else 0,
            "kspcb_station_count": sum(1 for s in snaps if s.source == "KSPCB"),
            "cpcb_station_count": sum(1 for s in snaps if s.source == "CPCB"),
            "active_station_count": len(st.ingestion.live_snapshots) if st else 0,
            "last_rebuild": st.rebuilt_at.isoformat() if st else None, "last_inference_s": st.inference_s if st else None,
            "data_freshness": st.ingestion.freshness if st else "unknown",
            "horizons": list(self.horizons), "cams_mode": self.cams_mode,
            "traffic_input": TRAFFIC_INPUT,
            "explainer": "gemini" if get_settings().gemini_api_key else "rules",
            "estimated_station_count": sum(1 for s in (st.ingestion.live_snapshots if st else []) if s.source == "ESTIMATED"),
            "sources": {k: {"ok": v.ok, "mode": v.mode, "records": v.n_records, "error": v.error,
                            "fetched_at": v.fetched_at.isoformat()} for k, v in (st.ingestion.statuses.items() if st else [])},
        }


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
