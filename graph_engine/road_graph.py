"""Static Bengaluru road-segment graph: OSMnx download → ~250 m subdivision → largest component
→ static node features → cached once to data/cache/bengaluru_static_graph_{preset}.pt.

The 15-minute loop NEVER calls `build_static_graph`; it only loads the cache (`load_static_graph`).
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from data_pipeline.settings import CACHE_DIR, GRAPH_FILTERS, GRAPH_PRESETS

log = logging.getLogger(__name__)
SEGMENT_M = 250.0
ROAD_CLASSES = ["trunk", "primary", "secondary", "tertiary", "residential", "other"]
DEFAULT_LANES = {"trunk": 3.0, "primary": 2.5, "secondary": 2.0, "tertiary": 1.5, "residential": 1.0, "other": 1.0}
HIGHWAY_TO_CLASS = {
    "motorway": "trunk", "motorway_link": "trunk", "trunk": "trunk", "trunk_link": "trunk",
    "primary": "primary", "primary_link": "primary", "secondary": "secondary", "secondary_link": "secondary",
    "tertiary": "tertiary", "tertiary_link": "tertiary", "residential": "residential", "living_street": "residential",
}
STATIC_FEATURES = ["lat_n", "lon_n", *[f"class_{c}" for c in ROAD_CLASSES], "lane_count", "node_degree", "road_density"]
PROXIMITY_M = 120.0
PROXIMITY_K = 2


def cache_path(preset: str) -> Path:
    return CACHE_DIR / f"bengaluru_static_graph_{preset}.pt"


@dataclass
class LocalProjection:
    """Equirectangular local projection (metres) — accurate to <0.1 % over a 20 km city box."""
    lat0: float
    lon0: float

    @property
    def kx(self) -> float:
        return 111_320.0 * math.cos(math.radians(self.lat0))

    ky: float = 110_540.0

    def to_xy(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        return np.stack([(np.asarray(lon) - self.lon0) * self.kx, (np.asarray(lat) - self.lat0) * self.ky], axis=-1)

    def to_lonlat(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy)
        return np.stack([xy[..., 0] / self.kx + self.lon0, xy[..., 1] / self.ky + self.lat0], axis=-1)


def _first(v: Any) -> Any:
    return v[0] if isinstance(v, (list, tuple)) and v else v


def _lanes(v: Any) -> float | None:
    vals = v if isinstance(v, (list, tuple)) else [v]
    nums = []
    for x in vals:
        try:
            nums.append(float(str(x).split(";")[0]))
        except (TypeError, ValueError):
            continue
    return float(np.mean(nums)) if nums else None


def _cut_polyline(xy: np.ndarray, cum: np.ndarray, d0: float, d1: float) -> np.ndarray:
    """Sub-polyline of `xy` between arc-lengths d0 < d1 (includes interior vertices)."""
    def at(d: float) -> np.ndarray:
        i = int(np.clip(np.searchsorted(cum, d, side="right") - 1, 0, len(cum) - 2))
        seg = cum[i + 1] - cum[i]
        t = 0.0 if seg <= 0 else (d - cum[i]) / seg
        return xy[i] + t * (xy[i + 1] - xy[i])
    inner = [xy[i] for i in range(len(cum)) if d0 < cum[i] < d1]
    return np.array([at(d0), *inner, at(d1)])


def subdivide_edges(edges: list[dict], node_lonlat: dict[Any, tuple[float, float]], proj: LocalProjection,
                    seg_m: float = SEGMENT_M) -> tuple[np.ndarray, list[dict]]:
    """Split every road edge into ~seg_m pieces. Returns (node_lonlat [N,2], segments)."""
    index: dict[Any, int] = {}
    coords: list[tuple[float, float]] = []

    def nid(key: Any, lonlat: tuple[float, float]) -> int:
        if key not in index:
            index[key] = len(coords)
            coords.append((float(lonlat[0]), float(lonlat[1])))
        return index[key]

    segments: list[dict] = []
    for eid, e in enumerate(edges):
        u, v = e["u"], e["v"]
        geom = np.asarray(e["geometry"], dtype=float)          # [[lon, lat], ...]
        pu = np.asarray(node_lonlat[u])
        if np.linalg.norm(geom[0] - pu) > np.linalg.norm(geom[-1] - pu):
            geom = geom[::-1]
        xy = proj.to_xy(geom[:, 0], geom[:, 1])
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        length = float(cum[-1])
        if length <= 0.5:
            continue
        n = max(1, int(round(length / seg_m)))
        cuts = np.linspace(0.0, length, n + 1)
        prev = nid(("osm", u), node_lonlat[u])
        for k in range(n):
            part = _cut_polyline(xy, cum, cuts[k], cuts[k + 1])
            ll = proj.to_lonlat(part)
            nxt = nid(("osm", v), node_lonlat[v]) if k == n - 1 else nid(("sub", eid, k), tuple(ll[-1]))
            if nxt != prev:
                segments.append({"u": prev, "v": nxt, "coords": np.round(ll, 6).tolist(), "length_m": float(cuts[k + 1] - cuts[k]),
                                 "road_class": e["road_class"], "lanes": e["lanes"], "name": e["name"]})
            prev = nxt
    return np.asarray(coords, dtype=float), segments


def largest_component(n_nodes: int, segments: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Keep only the largest connected component; returns (old→new map with -1 for dropped, segments)."""
    u = np.array([s["u"] for s in segments])
    v = np.array([s["v"] for s in segments])
    adj = coo_matrix((np.ones(len(u)), (u, v)), shape=(n_nodes, n_nodes))
    ncomp, labels = connected_components(adj, directed=False)
    keep_label = np.bincount(labels).argmax()
    keep = labels == keep_label
    mapping = -np.ones(n_nodes, dtype=np.int64)
    mapping[keep] = np.arange(keep.sum())
    segs = []
    for s in segments:
        if keep[s["u"]] and keep[s["v"]]:
            segs.append({**s, "u": int(mapping[s["u"]]), "v": int(mapping[s["v"]])})
    return mapping, segs


def _download_osm(bbox: tuple[float, float, float, float], custom_filter: str | None = None) -> tuple[list[dict], dict[Any, tuple[float, float]], dict]:
    import osmnx as ox

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(CACHE_DIR / "osmnx")
    ox.settings.log_console = False
    ox.settings.requests_timeout = 180
    s, n, w, e = bbox
    kw = {"custom_filter": custom_filter} if custom_filter else {"network_type": "drive"}
    G = ox.graph_from_bbox((w, s, e, n), simplify=True, retain_all=False, truncate_by_edge=True, **kw)
    G = ox.truncate.largest_component(G, strongly=False)
    Gu = ox.convert.to_undirected(G)
    node_lonlat = {nid: (d["x"], d["y"]) for nid, d in Gu.nodes(data=True)}
    edges = []
    for u, v, _k, d in Gu.edges(keys=True, data=True):
        geom = list(d["geometry"].coords) if "geometry" in d else [node_lonlat[u], node_lonlat[v]]
        cls = HIGHWAY_TO_CLASS.get(str(_first(d.get("highway", "other"))), "other")
        edges.append({"u": u, "v": v, "geometry": geom, "road_class": cls,
                      "lanes": _lanes(d.get("lanes")) or DEFAULT_LANES[cls], "name": str(_first(d.get("name", "")) or "")})
    stats = {"source": "osm", "filter": "main_roads" if custom_filter else "drive", "osm_nodes": Gu.number_of_nodes(), "osm_edges": Gu.number_of_edges()}
    return edges, node_lonlat, stats


def _synthetic_grid(bbox: tuple[float, float, float, float], spacing_m: float = 500.0) -> tuple[list[dict], dict, dict]:
    """Offline fallback only (flagged source='synthetic_grid'): Manhattan grid with arterials."""
    s, n, w, e = bbox
    proj = LocalProjection((s + n) / 2, (w + e) / 2)
    nx_ = max(2, int((e - w) * proj.kx / spacing_m))
    ny_ = max(2, int((n - s) * proj.ky / spacing_m))
    lons, lats = np.linspace(w, e, nx_), np.linspace(s, n, ny_)
    node_lonlat = {(i, j): (lons[i], lats[j]) for i in range(nx_) for j in range(ny_)}
    edges = []
    for i in range(nx_):
        for j in range(ny_):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < nx_ and j + dj < ny_:
                    art = (i % 4 == 0 and dj) or (j % 4 == 0 and di)
                    cls = "primary" if art else "residential"
                    edges.append({"u": (i, j), "v": (i + di, j + dj), "geometry": [node_lonlat[(i, j)], node_lonlat[(i + di, j + dj)]],
                                  "road_class": cls, "lanes": DEFAULT_LANES[cls], "name": ""})
    return edges, node_lonlat, {"source": "synthetic_grid"}


def static_node_features(node_lonlat: np.ndarray, segments: list[dict], proj: LocalProjection,
                         bbox: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    n = len(node_lonlat)
    rank = {c: i for i, c in enumerate(ROAD_CLASSES)}
    best = np.full(n, len(ROAD_CLASSES) - 1)
    lane_sum, deg = np.zeros(n), np.zeros(n)
    for s in segments:
        r = rank[s["road_class"]]
        for x in (s["u"], s["v"]):
            best[x] = min(best[x], r)
            lane_sum[x] += s["lanes"]
            deg[x] += 1
    onehot = np.eye(len(ROAD_CLASSES))[best]
    lanes = lane_sum / np.maximum(deg, 1)
    # road-density proxy: km of road within 500 m radius / km² (segment midpoints, length-weighted)
    xy_nodes = proj.to_xy(node_lonlat[:, 0], node_lonlat[:, 1])
    mids = np.array([np.mean(proj.to_xy(np.array(s["coords"])[:, 0], np.array(s["coords"])[:, 1]), axis=0) for s in segments])
    lens = np.array([s["length_m"] for s in segments])
    tree = cKDTree(mids)
    density = np.array([lens[idx].sum() / 1000.0 for idx in tree.query_ball_point(xy_nodes, r=500.0)]) / (math.pi * 0.25)
    s_, n_, w_, e_ = bbox
    lat_n = (node_lonlat[:, 1] - s_) / (n_ - s_)
    lon_n = (node_lonlat[:, 0] - w_) / (e_ - w_)
    x = np.column_stack([lat_n, lon_n, onehot, lanes, deg, density]).astype(np.float32)
    return x, best


def build_edges(node_lonlat: np.ndarray, segments: list[dict], proj: LocalProjection) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directed edges: both directions of each road segment (road_flag=1) + short proximity links (road_flag=0)."""
    u = np.array([s["u"] for s in segments])
    v = np.array([s["v"] for s in segments])
    src = np.concatenate([u, v])
    dst = np.concatenate([v, u])
    flag = np.ones(len(src))
    xy = proj.to_xy(node_lonlat[:, 0], node_lonlat[:, 1])
    existing = set(zip(src.tolist(), dst.tolist()))
    tree = cKDTree(xy)
    dd, nn = tree.query(xy, k=PROXIMITY_K + 4, distance_upper_bound=PROXIMITY_M)
    pairs: set[tuple[int, int]] = set()
    for i in range(len(xy)):
        added = 0
        for d, j in zip(dd[i, 1:], nn[i, 1:]):
            if not np.isfinite(d) or added >= PROXIMITY_K:
                break
            if (i, int(j)) not in existing:
                pairs.add((min(i, int(j)), max(i, int(j))))
                added += 1
    if pairs:
        pa = np.array(sorted(pairs))
        src = np.concatenate([src, pa[:, 0], pa[:, 1]])
        dst = np.concatenate([dst, pa[:, 1], pa[:, 0]])
        flag = np.concatenate([flag, np.zeros(2 * len(pa))])
    ei = np.stack([src, dst]).astype(np.int64)
    dist = np.linalg.norm(xy[ei[1]] - xy[ei[0]], axis=1)
    return ei, flag.astype(np.float32), dist.astype(np.float32)


def build_static_graph(preset: str = "dev", *, force: bool = False, allow_synthetic: bool = True) -> dict:
    """Build (or load) the cached static graph for `preset`. Expensive: run once, offline of the 15-min loop."""
    path = cache_path(preset)
    if path.exists() and not force:
        return torch.load(path, weights_only=False)
    bbox = GRAPH_PRESETS[preset]
    t0 = time.perf_counter()
    try:
        edges, node_ll_map, stats = _download_osm(bbox, GRAPH_FILTERS.get(preset))
    except Exception as exc:  # noqa: BLE001
        if not allow_synthetic:
            raise
        log.warning("OSMnx download failed (%s) → synthetic grid fallback", exc)
        edges, node_ll_map, stats = _synthetic_grid(bbox)
        stats["error"] = str(exc)[:300]
    proj = LocalProjection((bbox[0] + bbox[1]) / 2, (bbox[2] + bbox[3]) / 2)
    node_ll, segments = subdivide_edges(edges, node_ll_map, proj)
    mapping, segments = largest_component(len(node_ll), segments)
    node_ll = node_ll[mapping >= 0]
    x_static, road_cls = static_node_features(node_ll, segments, proj, bbox)
    ei, road_flag, dist = build_edges(node_ll, segments, proj)
    graph = {
        "preset": preset, "bbox": bbox, "proj": (proj.lat0, proj.lon0), "built_at": datetime.now(timezone.utc).isoformat(),
        "build_seconds": round(time.perf_counter() - t0, 2), "stats": {**stats, "segment_m": SEGMENT_M},
        "node_lonlat": torch.tensor(node_ll, dtype=torch.float64),
        "static_x": torch.tensor(x_static), "static_feature_names": STATIC_FEATURES,
        "node_road_class": torch.tensor(road_cls, dtype=torch.long),
        "edge_index": torch.tensor(ei), "edge_road_flag": torch.tensor(road_flag), "edge_dist_m": torch.tensor(dist),
        "segments": {
            "u": torch.tensor([s["u"] for s in segments]), "v": torch.tensor([s["v"] for s in segments]),
            "coords": [s["coords"] for s in segments], "length_m": torch.tensor([s["length_m"] for s in segments]),
            "road_class": [s["road_class"] for s in segments], "name": [s["name"] for s in segments],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graph, path)
    log.info("built %s graph: %d nodes, %d segments, %d directed edges in %.1fs", preset, len(node_ll), len(segments), ei.shape[1], graph["build_seconds"])
    return graph


@dataclass
class StaticGraph:
    raw: dict
    proj: LocalProjection
    node_lonlat: np.ndarray        # [N, 2] lon, lat
    node_xy: np.ndarray            # [N, 2] metres
    tree: cKDTree                  # over node_xy

    @property
    def num_nodes(self) -> int:
        return len(self.node_lonlat)

    @property
    def num_segments(self) -> int:
        return len(self.raw["segments"]["coords"])

    @property
    def edge_index(self) -> torch.Tensor:
        return self.raw["edge_index"]


def load_static_graph(preset: str = "dev", build_if_missing: bool = True) -> StaticGraph:
    """Load the cached static topology (fast). Builds once if the cache is missing."""
    path = cache_path(preset)
    raw = torch.load(path, weights_only=False) if path.exists() else (build_static_graph(preset) if build_if_missing else None)
    if raw is None:
        raise FileNotFoundError(path)
    proj = LocalProjection(*raw["proj"])
    ll = raw["node_lonlat"].numpy()
    xy = proj.to_xy(ll[:, 0], ll[:, 1])
    return StaticGraph(raw, proj, ll, xy, cKDTree(xy))
