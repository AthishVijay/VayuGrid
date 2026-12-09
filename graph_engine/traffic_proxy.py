"""EXPERIMENTAL traffic-exposure proxy features. These are assumptions, not measured traffic.

There is no reliable, keyless, historical traffic feed for Bengaluru that lines up with the 2-year KSPCB training
record. So this module derives *proxies* only from data the project already has:

- ``d_major_km``: distance from a site to the nearest trunk/primary road (OSM, cached static graph).
- ``major_km_500m``: length of trunk/primary road within 500 m of the site (km).
- ``peak``: 1 during assumed Bengaluru weekday rush hours (IST 08:30–11:00 and 17:30–21:00), else 0. These are
  the same windows the GNN's existing ``ProfileTrafficProvider`` assumes. They are not derived from traffic counts.
- ``peak_x_proximity``: ``peak × exp(-d_major / 200 m)``, the hypothesis that rush-hour emissions matter most
  close to a major road.

The GNN checkpoint's 34 inputs are left unchanged. These features are evaluated only in the LOSO ablation
(``ml_core/traffic_experiment.py``) until that ablation gives a reason to retrain.
"""
from __future__ import annotations

from datetime import timedelta, timezone

import numpy as np
from scipy.spatial import cKDTree

from .road_graph import StaticGraph

IST = timezone(timedelta(hours=5, minutes=30))
MAJOR_CLASSES = ("trunk", "primary")
PEAK_WINDOWS_IST = ((8.5, 11.0), (17.5, 21.0))
PROXIMITY_SCALE_M = 200.0
FEATURE_NAMES = ["d_major_km", "major_km_500m", "peak", "peak_x_proximity"]


def _densify(xy: np.ndarray, step_m: float) -> np.ndarray:
    out = [xy[:1]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + (b - a) * t)
    return np.concatenate(out)


class MajorRoadIndex:
    """KD-tree over points every ~25 m along the trunk/primary roads of the cached static graph."""

    def __init__(self, graph: StaticGraph, step_m: float = 25.0):
        seg = graph.raw["segments"]
        pts = []
        for coords, cls in zip(seg["coords"], seg["road_class"]):
            if cls in MAJOR_CLASSES:
                c = np.asarray(coords, dtype=np.float64)
                pts.append(_densify(graph.proj.to_xy(c[:, 0], c[:, 1]), step_m))
        self.proj, self.step_m = graph.proj, step_m
        self.xy = np.concatenate(pts) if pts else np.zeros((0, 2))
        self.tree = cKDTree(self.xy) if len(self.xy) else None

    def static_features(self, lat: float, lon: float) -> tuple[float, float]:
        """(distance to nearest major road in km, km of major road within 500 m)."""
        if self.tree is None:
            return float("nan"), 0.0
        p = self.proj.to_xy(np.array([lon]), np.array([lat]))[0]
        d, _ = self.tree.query(p)
        n_in = len(self.tree.query_ball_point(p, r=500.0))
        return float(d) / 1000.0, n_in * self.step_m / 1000.0


def peak_indicator(times_utc) -> np.ndarray:
    """1.0 inside the assumed weekday IST rush-hour windows, else 0.0. `times_utc`: tz-aware pandas DatetimeIndex."""
    ist = times_utc.tz_convert(IST)
    h = ist.hour.to_numpy() + ist.minute.to_numpy() / 60.0
    weekday = ist.weekday.to_numpy() < 5
    inside = np.zeros(len(h), dtype=bool)
    for a, b in PEAK_WINDOWS_IST:
        inside |= (h >= a) & (h < b)
    return (inside & weekday).astype(np.float64)


def proxy_features(index: MajorRoadIndex, lat: float, lon: float, times_utc) -> np.ndarray:
    """[n, 4] in FEATURE_NAMES order for one site over `times_utc`."""
    d_km, km500 = index.static_features(lat, lon)
    peak = peak_indicator(times_utc)
    prox = np.exp(-(d_km * 1000.0) / PROXIMITY_SCALE_M) if np.isfinite(d_km) else 0.0
    n = len(peak)
    return np.column_stack([np.full(n, d_km), np.full(n, km500), peak, peak * prox])
