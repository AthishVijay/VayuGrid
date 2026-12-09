"""Graph-aligned spatiotemporal dataset shared by the LOSO trainer and all benchmark models.

Leakage contract: every input tensor is built from an explicit `input_ids` station set. The
LOSO held-out station is never in `input_ids` (features) nor in the supervised set (loss).
Targets are multi-horizon: y[t + h] for h in HORIZONS (h = 0 is the nowcast).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import torch

from data_pipeline import naqi
from data_pipeline.weather_fetcher import wind_uv
from graph_engine.edge_builder import edge_attributes
from graph_engine.layer_injector import CAMS_DEFAULT, DYNAMIC_FEATURES, BackgroundObs, DynamicLayerInjector, DynamicLayers, StationObs, WeatherObs
from graph_engine.pyg_converter import FeatureScaler, node_features
from graph_engine.road_graph import StaticGraph

from .model import HORIZONS, TARGET_SCALE

IST = timezone(timedelta(hours=5, minutes=30))
IDW_COLS = [DYNAMIC_FEATURES.index(c) for c in ("idw_pm25", "idw_pm10", "idw_no2")]


@dataclass
class SiteInfo:
    station_id: str
    name: str
    source: str
    lat: float
    lon: float
    node: int
    snap_m: float


def prior_from_dyn(dyn: DynamicLayers) -> torch.Tensor:
    """Physics-free IDW prior [n, 4] in scaled target units (PM2.5, PM10, NO2, NAQI of the IDW field)."""
    c = dyn.features[:, IDW_COLS].astype(np.float64)
    aqi = naqi.aqi_vec(c[:, 0], c[:, 1], c[:, 2])
    p = np.column_stack([c, np.nan_to_num(aqi, nan=100.0)])
    return torch.from_numpy(p).float() / TARGET_SCALE


class GraphTimeSeries:
    def __init__(self, graph: StaticGraph, history: pd.DataFrame, max_snap_m: float = 500.0, seq_len: int = 12,
                 daily_truth: pd.DataFrame | None = None, horizons: tuple[int, ...] = HORIZONS):
        self.g = graph
        self.seq_len = seq_len
        self.horizons = tuple(horizons)
        self.inj = DynamicLayerInjector(graph, max_snap_m=max_snap_m)
        df = history.dropna(subset=["pm25", "pm10", "no2"], how="all").copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        sites = df.groupby("station_id")[["name", "source", "lat", "lon"]].first().reset_index()
        idx, dist = self.inj.snap(sites.lat.to_numpy(), sites.lon.to_numpy())
        self.sites: list[SiteInfo] = [SiteInfo(r.station_id, r.name, r.source, r.lat, r.lon, int(i), float(d))
                                      for r, i, d in zip(sites.itertuples(index=False), idx, dist) if d <= max_snap_m]
        seen: set[int] = set()                    # one station per node → unambiguous supervision
        self.sites = [s for s in self.sites if not (s.node in seen or seen.add(s.node))]
        self.ids = [s.station_id for s in self.sites]
        self._col = {sid: j for j, sid in enumerate(self.ids)}
        self.times = pd.DatetimeIndex(sorted(df["timestamp"].unique()))
        self.time_index = {t: i for i, t in enumerate(self.times)}
        def wide(c, default=np.nan):
            if c not in df:
                return np.full((len(self.times), len(self.ids)), default)
            return df.pivot_table(index="timestamp", columns="station_id", values=c).reindex(index=self.times, columns=self.ids).to_numpy()
        self.conc = np.stack([wide(c) for c in ("pm25", "pm10", "no2")], axis=-1)                 # [T, S, 3]
        self.cams = np.stack([wide(f"cams_{c}", d) for c, d in zip(("pm25", "pm10", "no2"), CAMS_DEFAULT)], axis=-1)
        self.cams = np.where(np.isfinite(self.cams), self.cams, np.array(CAMS_DEFAULT))
        met = df.groupby("timestamp")[["wind_speed", "wind_from_deg", "temperature", "rh", "blh"]].mean().reindex(self.times)
        self.met = met.ffill().bfill()
        self._met_np = self.met.to_numpy()
        aqi = naqi.aqi_vec(self.conc[..., 0], self.conc[..., 1], self.conc[..., 2])
        self.targets = np.concatenate([self.conc, aqi[..., None]], axis=-1)                       # [T, S, 4] physical
        self.ist_day = np.array(self.times.tz_convert(IST).date)
        self.daily_truth = daily_truth
        self._dyn_cache: dict = {}

    # ------------------------------------------------------------------ helpers
    @property
    def num_times(self) -> int:
        return len(self.times)

    def site(self, sid: str) -> SiteInfo:
        return self.sites[self._col[sid]]

    def weather_at(self, t: int) -> list[WeatherObs]:
        spd, frm, temp, rh, blh = self._met_np[t]
        u, v = wind_uv(float(spd), float(frm))
        s, n, w, e = self.g.raw["bbox"]
        return [WeatherObs((s + n) / 2, (w + e) / 2, u, v, float(blh), float(temp), float(rh))]

    def background_at(self, t: int) -> list[BackgroundObs]:
        """CAMS model background at every site (model data, available everywhere — not an observation)."""
        return [BackgroundObs(s.lat, s.lon, *map(float, self.cams[t, j])) for j, s in enumerate(self.sites)]

    def stations_at(self, t: int, input_ids: frozenset[str]) -> list[StationObs]:
        out = []
        for j, sid in enumerate(self.ids):
            if sid not in input_ids:
                continue
            pm25, pm10, no2 = self.conc[t, j]
            if np.isfinite(pm25) or np.isfinite(pm10):
                s = self.sites[j]
                out.append(StationObs(sid, s.lat, s.lon, float(pm25), float(pm10), float(no2)))
        return out

    def dynamic(self, t: int, input_ids: frozenset[str], nodes: torch.Tensor | None = None) -> DynamicLayers:
        nk = None if nodes is None else hash(nodes.numpy().tobytes())
        key = (t, input_ids, nk)
        if key not in self._dyn_cache:
            if len(self._dyn_cache) > 4096:
                self._dyn_cache.clear()
            ts: datetime = self.times[t].to_pydatetime()
            self._dyn_cache[key] = self.inj.build(self.stations_at(t, input_ids), self.weather_at(t), ts,
                                                  background=self.background_at(t), nodes=None if nodes is None else nodes.numpy())
        return self._dyn_cache[key]

    # ------------------------------------------------------------------ model tensors
    def window(self, t_end: int, input_ids: frozenset[str], scaler: FeatureScaler | None,
               sub: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor, DynamicLayers]:
        """x_seq [T, n, F], edge_attr_seq [T, e, 4] for steps (t_end-seq_len+1 .. t_end).
        `sub` = (subset nodes, relabelled sub edge_index, edge mask) restricts to a computational subgraph."""
        nodes = None if sub is None else sub[0]
        ei = self.g.edge_index if sub is None else sub[1]
        xy = self.g.node_xy if sub is None else self.g.node_xy[nodes.numpy()]
        flag = self.g.raw["edge_road_flag"] if sub is None else self.g.raw["edge_road_flag"][sub[2]]
        xs, eas, last = [], [], None
        for t in range(t_end - self.seq_len + 1, t_end + 1):
            dyn = self.dynamic(t, input_ids, nodes)
            x = node_features(self.g, dyn, nodes)
            xs.append(scaler.transform(x) if scaler else x)
            eas.append(edge_attributes(ei, xy, flag, dyn.wind_uv))
            last = dyn
        return torch.stack(xs), torch.stack(eas), last

    def node_targets(self, t: int, sup_ids: frozenset[str], nodes: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(target [n, H, 4] scaled, element mask [n, H, 4]) using ONLY stations in `sup_ids`."""
        n = self.g.num_nodes if nodes is None else len(nodes)
        local = None if nodes is None else {int(g): i for i, g in enumerate(nodes.tolist())}
        H = len(self.horizons)
        y = torch.zeros(n, H, 4)
        mask = torch.zeros(n, H, 4, dtype=torch.bool)
        for j, sid in enumerate(self.ids):
            if sid not in sup_ids:
                continue
            node = self.sites[j].node
            li = node if local is None else local.get(node)
            if li is None:
                continue
            for k, h in enumerate(self.horizons):
                if t + h >= self.num_times:
                    continue
                v = self.targets[t + h, j]
                ok = np.isfinite(v)
                if ok.any():
                    y[li, k] = torch.from_numpy(np.where(ok, v, 0.0)).float() / TARGET_SCALE
                    mask[li, k] = torch.from_numpy(ok)
        return y, mask

    def station_targets(self, sid: str, times: list[int]) -> np.ndarray:
        """Physical targets [len(times), H, 4] at one station (NaN where missing / beyond the series)."""
        j = self._col[sid]
        out = np.full((len(times), len(self.horizons), 4), np.nan)
        for i, t in enumerate(times):
            for k, h in enumerate(self.horizons):
                if t + h < self.num_times:
                    out[i, k] = self.targets[t + h, j]
        return out

    def prior(self, t: int, input_ids: frozenset[str], nodes: torch.Tensor | None = None) -> torch.Tensor:
        return prior_from_dyn(self.dynamic(t, input_ids, nodes))

    def fit_scaler(self, train_ids: frozenset[str], t_indices: list[int]) -> FeatureScaler:
        """Scaler statistics from TRAINING-fold inputs only (held-out station excluded)."""
        rng = np.random.default_rng(0)
        sample = torch.from_numpy(rng.choice(self.g.num_nodes, size=min(self.g.num_nodes, 3000), replace=False))
        nodes = torch.unique(torch.cat([sample, torch.tensor([s.node for s in self.sites])]))
        xs, masks = [], []
        for t in t_indices:
            dyn = self.dynamic(t, train_ids, nodes)
            xs.append(node_features(self.g, dyn, nodes))
            masks.append(torch.from_numpy(dyn.station_mask))
        return FeatureScaler().fit(torch.cat(xs), torch.cat(masks))

    def split_times(self, train_frac: float = 0.75) -> tuple[list[int], list[int]]:
        """Chronological split with a max-horizon gap so no training target falls in the eval block."""
        start = self.seq_len - 1
        cut = int(start + (self.num_times - start) * train_frac)
        gap = max(self.horizons)
        return list(range(start, cut - gap)), list(range(cut, self.num_times))

    def daily_real(self, sid: str, days) -> np.ndarray:
        """REAL KSPCB daily means [len(days), 4] (pm25, pm10, no2, AQI) — NaN where not reported."""
        out = np.full((len(days), 4), np.nan)
        if self.daily_truth is None or sid not in self.daily_truth.index.get_level_values(0):
            return out
        d = self.daily_truth.loc[sid]
        for i, day in enumerate(days):
            if day in d.index:
                out[i, :3] = d.loc[day, ["pm25", "pm10", "no2"]].to_numpy(dtype=float)
        out[:, 3] = naqi.aqi_vec(out[:, 0], out[:, 1], out[:, 2])
        return out


def daily_means(ds: GraphTimeSeries, times: list[int], values: np.ndarray, min_hours: int = 4) -> tuple[list, np.ndarray]:
    """Average hourly physical values [len(times), 4] into IST days → (days, [D, 4]); AQI from daily means."""
    days = ds.ist_day[np.asarray(times)]
    uniq = sorted(set(days))
    out = np.full((len(uniq), 4), np.nan)
    for i, d in enumerate(uniq):
        sel = values[days == d, :3]
        cnt = np.isfinite(sel).sum(0)
        with np.errstate(all="ignore"):
            out[i, :3] = np.where(cnt >= min_hours, np.nanmean(sel, axis=0), np.nan)
    out[:, 3] = naqi.aqi_vec(out[:, 0], out[:, 1], out[:, 2])
    return uniq, out
