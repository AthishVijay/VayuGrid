"""Fast dynamic layers over the cached static graph (AQI, wind, traffic). Pure numpy/KD-tree,
no OSM access — designed to run in well under 2 s every 15 minutes."""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol, Sequence

import numpy as np

from .road_graph import ROAD_CLASSES, StaticGraph

log = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))
POLLUTANTS = ("pm25", "pm10", "no2")
DYNAMIC_FEATURES = [
    "pm25_obs", "pm10_obs", "no2_obs", "station_mask", "dist_to_station_km",
    "idw_pm25", "idw_pm10", "idw_no2", "wind_u", "wind_v", "wind_speed", "traffic",
    "blh_km", "temperature", "rh", "hour_sin", "hour_cos",
    "cams_pm25", "cams_pm10", "cams_no2", "doy_sin", "doy_cos", "weekend",
]
CAMS_DEFAULT = (22.0, 26.0, 17.0)
CLASS_TRAFFIC_WEIGHT = np.array([1.0, 0.9, 0.75, 0.6, 0.35, 0.3])   # per ROAD_CLASSES
assert len(CLASS_TRAFFIC_WEIGHT) == len(ROAD_CLASSES)


@dataclass
class StationObs:
    station_id: str
    lat: float
    lon: float
    pm25: float
    pm10: float
    no2: float


@dataclass
class WeatherObs:
    lat: float
    lon: float
    u: float
    v: float
    blh_m: float = 800.0
    temperature_c: float = 25.0
    rh_pct: float = 60.0


@dataclass
class BackgroundObs:
    """Regional background (Open-Meteo CAMS) PM2.5 / PM10 / NO2 at a point."""
    lat: float
    lon: float
    pm25: float
    pm10: float
    no2: float


@dataclass
class DynamicLayers:
    features: np.ndarray            # [N, len(DYNAMIC_FEATURES)] float32
    station_mask: np.ndarray        # [N] bool — nodes carrying an INPUT station observation
    station_nodes: dict[str, int]   # station_id → node index (input stations only)
    snap_dist_m: dict[str, float]
    wind_uv: np.ndarray             # [N, 2] m/s
    traffic: np.ndarray             # [N] 0..1
    elapsed_s: float


class TrafficProvider(Protocol):
    def congestion(self, graph: StaticGraph, when: datetime) -> np.ndarray: ...


class ProfileTrafficProvider:
    """Bengaluru time-of-day congestion by road class; IST peaks 08:30–11:00 and 17:30–21:00."""

    @staticmethod
    def profile(when: datetime) -> float:
        h = when.astimezone(IST)
        x = h.hour + h.minute / 60.0
        weekend = h.weekday() >= 5
        am = 1.0 / (1 + math.exp(-(x - 8.5) * 3)) * 1.0 / (1 + math.exp((x - 11.0) * 3))
        pm = 1.0 / (1 + math.exp(-(x - 17.5) * 3)) * 1.0 / (1 + math.exp((x - 21.0) * 3))
        base = 0.15 + 0.35 * (1 / (1 + math.exp(-(x - 6.5) * 2))) * (1 / (1 + math.exp((x - 23) * 2)))
        val = base + 0.55 * max(am, pm)
        return float(min(1.0, val * (0.75 if weekend else 1.0)))

    def congestion(self, graph: StaticGraph, when: datetime) -> np.ndarray:
        cls = graph.raw["node_road_class"].numpy()
        return np.clip(self.profile(when) * CLASS_TRAFFIC_WEIGHT[cls] / CLASS_TRAFFIC_WEIGHT.max(), 0.0, 1.0).astype(np.float32)


class TomTomTrafficProvider(ProfileTrafficProvider):
    """Pluggable live hook: samples TomTom Flow Segment Data at a few arterial nodes and scales the
    time-of-day profile by observed congestion (currentSpeed / freeFlowSpeed). Falls back to the
    profile on any error or when no key is configured."""

    URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"

    def __init__(self, api_key: str, n_samples: int = 8):
        self.api_key, self.n_samples = api_key, n_samples

    def congestion(self, graph: StaticGraph, when: datetime) -> np.ndarray:
        base = super().congestion(graph, when)
        if not self.api_key:
            return base
        try:
            import httpx
            cls = graph.raw["node_road_class"].numpy()
            idx = np.where(cls <= 1)[0][:: max(1, (cls <= 1).sum() // self.n_samples)][: self.n_samples]
            ratios = []
            with httpx.Client(timeout=5) as c:
                for i in idx:
                    lon, lat = graph.node_lonlat[i]
                    d = c.get(self.URL, params={"point": f"{lat},{lon}", "key": self.api_key}).json()["flowSegmentData"]
                    ratios.append(1 - d["currentSpeed"] / max(d["freeFlowSpeed"], 1))
            scale = float(np.clip(np.mean(ratios) / max(ProfileTrafficProvider.profile(when), 1e-3), 0.5, 2.0))
            return np.clip(base * scale, 0, 1).astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            log.warning("TomTom traffic failed (%s); using profile", exc)
            return base


def idw(target_xy: np.ndarray, src_xy: np.ndarray, values: np.ndarray, power: float = 2.0, eps_m: float = 50.0) -> np.ndarray:
    """Vectorised inverse-distance weighting. values: [S] or [S, K] → [N] or [N, K]."""
    d = np.linalg.norm(target_xy[:, None, :] - src_xy[None, :, :], axis=-1)        # [N, S]
    w = 1.0 / np.maximum(d, eps_m) ** power
    w /= w.sum(axis=1, keepdims=True)
    return w @ values


class DynamicLayerInjector:
    def __init__(self, graph: StaticGraph, traffic: TrafficProvider | None = None, max_snap_m: float = 1500.0):
        self.g = graph
        self.traffic_provider = traffic or ProfileTrafficProvider()
        self.max_snap_m = max_snap_m

    def snap(self, lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = self.g.proj.to_xy(np.asarray(lons), np.asarray(lats))
        dist, idx = self.g.tree.query(xy)
        return idx.astype(np.int64), dist

    def build(self, stations: Sequence[StationObs], weather: Sequence[WeatherObs], when: datetime,
              background: Sequence[BackgroundObs] | None = None, nodes: np.ndarray | None = None) -> DynamicLayers:
        """Dynamic features for all nodes, or only for `nodes` (exact same values — every feature is a
        per-node function of the station/weather/background point sets). Stations may lack a pollutant
        (NaN): per-pollutant IDW uses only stations that report it."""
        t0 = time.perf_counter()
        g = self.g
        sel = np.arange(g.num_nodes) if nodes is None else np.asarray(nodes, dtype=np.int64)
        node_xy = g.node_xy[sel]
        n = len(sel)
        feats = np.zeros((n, len(DYNAMIC_FEATURES)), dtype=np.float32)
        mask = np.zeros(n, dtype=bool)
        station_nodes: dict[str, int] = {}
        snap_d: dict[str, float] = {}
        # --- AQI layer (stations within max_snap_m of the graph, needing at least one PM value) ---
        valid = [s for s in stations if np.isfinite(s.pm25) or np.isfinite(s.pm10)]
        if valid:
            idx, dist = self.snap(np.array([s.lat for s in valid]), np.array([s.lon for s in valid]))
            keep = dist <= self.max_snap_m
            kept = [s for s, k in zip(valid, keep) if k]
            if kept:
                st_xy = g.proj.to_xy(np.array([s.lon for s in kept]), np.array([s.lat for s in kept]))
                vals = np.array([[s.pm25, s.pm10, s.no2] for s in kept], dtype=np.float64)
                prior = np.zeros((n, 3))
                for k in range(3):
                    ok = np.isfinite(vals[:, k])
                    prior[:, k] = idw(node_xy, st_xy[ok], vals[ok, k]) if ok.any() else CAMS_DEFAULT[k]
                local = {int(gi): li for li, gi in enumerate(sel)}
                sums, cnt = np.zeros((n, 3)), np.zeros(n)
                for s, i, d, v in zip(kept, idx[keep], dist[keep], vals):
                    station_nodes[s.station_id] = int(i)
                    snap_d[s.station_id] = float(d)
                    if int(i) in local:
                        li = local[int(i)]
                        sums[li] += np.where(np.isfinite(v), v, prior[li])   # missing pollutant ← neighbours' IDW
                        cnt[li] += 1
                obs = cnt > 0
                mask[obs] = True
                feats[obs, 0:3] = sums[obs] / cnt[obs, None]
                feats[:, 3] = mask
                feats[:, 4] = np.linalg.norm(node_xy[:, None, :] - st_xy[None, :, :], axis=-1).min(axis=1) / 1000.0
                feats[:, 5:8] = prior
        if not station_nodes:
            feats[:, 4] = 10.0
            feats[:, 5:8] = CAMS_DEFAULT
        # --- Wind / met layer (IDW from weather points) ---
        if weather:
            w_xy = g.proj.to_xy(np.array([w.lon for w in weather]), np.array([w.lat for w in weather]))
            met = np.array([[w.u, w.v, w.blh_m, w.temperature_c, w.rh_pct] for w in weather], dtype=np.float64)
            interp = idw(node_xy, w_xy, met) if len(weather) > 1 else np.tile(met[0], (n, 1))
        else:
            interp = np.tile([0.0, 0.0, 800.0, 25.0, 60.0], (n, 1))
        feats[:, 8:10] = interp[:, 0:2]
        feats[:, 10] = np.hypot(interp[:, 0], interp[:, 1])
        # --- Traffic layer ---
        traffic = self.traffic_provider.congestion(g, when)[sel]
        feats[:, 11] = traffic
        feats[:, 12] = interp[:, 2] / 1000.0
        feats[:, 13] = interp[:, 3]
        feats[:, 14] = interp[:, 4]
        h = when.astimezone(IST)
        ang = 2 * math.pi * (h.hour + h.minute / 60) / 24
        feats[:, 15], feats[:, 16] = math.sin(ang), math.cos(ang)
        # --- Regional background (CAMS) + seasonality ---
        if background:
            b_xy = g.proj.to_xy(np.array([b.lon for b in background]), np.array([b.lat for b in background]))
            bv = np.array([[b.pm25, b.pm10, b.no2] for b in background], dtype=np.float64)
            feats[:, 17:20] = idw(node_xy, b_xy, bv, eps_m=500.0) if len(background) > 1 else bv[0]
        else:
            feats[:, 17:20] = CAMS_DEFAULT
        doy = 2 * math.pi * (h.timetuple().tm_yday - 1) / 365.25
        feats[:, 20], feats[:, 21] = math.sin(doy), math.cos(doy)
        feats[:, 22] = float(h.weekday() >= 5)
        return DynamicLayers(feats, mask, station_nodes, snap_d, interp[:, 0:2].astype(np.float32), traffic, time.perf_counter() - t0)


def weather_obs_from_points(points) -> list[WeatherObs]:
    """Adapter from data_pipeline.weather_fetcher.WeatherPoint."""
    from data_pipeline.weather_fetcher import wind_uv
    out = []
    for p in points:
        u, v = wind_uv(p.wind_speed_ms, p.wind_from_deg)
        out.append(WeatherObs(p.lat, p.lon, u, v, p.blh_m, p.temperature_c, p.rh_pct))
    return out


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
