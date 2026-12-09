"""Gate 2 — cached dev graph: zero NaNs, wind cosines in [-1, 1], single component, <2 s dynamic update."""
import time
from datetime import datetime, timezone

import numpy as np
import pytest
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from data_pipeline.etl import synthetic_snapshots
from data_pipeline.weather_fetcher import climatology
from graph_engine.edge_builder import edge_attributes
from graph_engine.layer_injector import (DYNAMIC_FEATURES, DynamicLayerInjector, ProfileTrafficProvider, StationObs,
                                         WeatherObs, weather_obs_from_points)
from graph_engine.pyg_converter import NODE_FEATURES, FeatureScaler, to_pyg
from graph_engine.road_graph import cache_path, load_static_graph, subdivide_edges, LocalProjection

NOW = datetime(2026, 12, 4, 13, 0, tzinfo=timezone.utc)   # 18:30 IST — evening peak


@pytest.fixture(scope="module")
def graph():
    return load_static_graph("dev")          # builds once if the cache is missing


@pytest.fixture(scope="module")
def stations():
    return [StationObs(s.station_id, s.lat, s.lon, s.concentrations["pm25"], s.concentrations["pm10"], s.concentrations["no2"])
            for s in synthetic_snapshots(NOW)]


def test_cache_file_and_counts(graph):
    assert cache_path("dev").exists()
    assert graph.num_nodes > 500 and graph.num_segments > 500
    assert graph.raw["preset"] == "dev"
    lon, lat = graph.node_lonlat[:, 0], graph.node_lonlat[:, 1]
    s, n, w, e = graph.raw["bbox"]
    assert lat.min() > s - 0.01 and lat.max() < n + 0.01 and lon.min() > w - 0.01 and lon.max() < e + 0.01


def test_single_connected_component(graph):
    ei = graph.edge_index.numpy()
    road = graph.raw["edge_road_flag"].numpy() > 0.5
    n = graph.num_nodes
    adj = coo_matrix((np.ones(road.sum()), (ei[0, road], ei[1, road])), shape=(n, n))
    ncomp, _ = connected_components(adj, directed=False)
    assert ncomp == 1


def test_segments_about_250m(graph):
    L = graph.raw["segments"]["length_m"]
    assert float(L.max()) <= 250 * 1.5 + 1
    assert all(len(c) >= 2 for c in graph.raw["segments"]["coords"])


def test_subdivision_splits_long_edge():
    proj = LocalProjection(12.97, 77.59)
    lon2 = 77.59 + 1000 / proj.kx      # 1 km straight road
    edges = [{"u": "a", "v": "b", "geometry": [(77.59, 12.97), (lon2, 12.97)], "road_class": "primary", "lanes": 2, "name": "x"}]
    nodes, segs = subdivide_edges(edges, {"a": (77.59, 12.97), "b": (lon2, 12.97)}, proj)
    assert len(segs) == 4 and len(nodes) == 5
    assert all(abs(s["length_m"] - 250) < 1 for s in segs)


def test_static_features_finite(graph):
    x = graph.raw["static_x"]
    assert torch.isfinite(x).all()
    assert torch.allclose(x[:, 2:8].sum(1), torch.ones(len(x)))      # one-hot road class


def test_dynamic_layers_no_nan_and_fast(graph, stations):
    inj = DynamicLayerInjector(graph)
    wx = weather_obs_from_points(climatology(NOW))
    t0 = time.perf_counter()
    dyn = inj.build(stations, wx, NOW)
    data = to_pyg(graph, dyn)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"dynamic update took {elapsed:.2f}s"
    assert data.x.shape == (graph.num_nodes, len(NODE_FEATURES))
    assert torch.isfinite(data.x).all() and torch.isfinite(data.edge_attr).all()
    assert data.station_mask.sum() >= 1
    assert data.node_coords.shape == (graph.num_nodes, 2)


def test_wind_cosines_bounded_and_aligned(graph):
    # uniform wind blowing toward +x (east): eastward edges → cos≈+1, westward → cos≈-1
    n = graph.num_nodes
    ea = edge_attributes(graph.edge_index, graph.node_xy, graph.raw["edge_road_flag"], np.tile([3.0, 0.0], (n, 1)))
    cos = ea[:, 3]
    assert torch.isfinite(ea).all() and cos.min() >= -1.0 and cos.max() <= 1.0
    dx = torch.as_tensor(graph.node_xy[graph.edge_index[1]] - graph.node_xy[graph.edge_index[0]], dtype=torch.float32)
    ref = dx[:, 0] / dx.norm(dim=1).clamp_min(1e-6)
    assert torch.allclose(cos, ref, atol=1e-4)
    # zero wind → cos 0 (no NaN)
    ea0 = edge_attributes(graph.edge_index, graph.node_xy, graph.raw["edge_road_flag"], np.zeros((n, 2)))
    assert torch.isfinite(ea0).all() and ea0[:, 3].abs().max() == 0


def test_wind_idw_interpolation(graph):
    inj = DynamicLayerInjector(graph)
    wx = [WeatherObs(12.9, 77.5, 2.0, -1.0), WeatherObs(13.1, 77.7, 2.0, -1.0)]
    dyn = inj.build([], wx, NOW)
    assert np.allclose(dyn.wind_uv, [2.0, -1.0], atol=1e-5)


def test_traffic_peak_hours():
    p = ProfileTrafficProvider.profile
    peak_am = datetime(2026, 12, 3, 4, 0, tzinfo=timezone.utc)     # 09:30 IST Thursday
    peak_pm = datetime(2026, 12, 3, 13, 30, tzinfo=timezone.utc)   # 19:00 IST
    night = datetime(2026, 12, 2, 21, 30, tzinfo=timezone.utc)     # 03:00 IST
    assert p(peak_am) > 0.6 and p(peak_pm) > 0.6 and p(night) < 0.3


def test_loso_masking_removes_station(graph, stations):
    inj = DynamicLayerInjector(graph)
    full = inj.build(stations, [], NOW)
    held = next(iter(full.station_nodes))
    node = full.station_nodes[held]
    masked = inj.build([s for s in stations if s.station_id != held], [], NOW)
    assert held not in masked.station_nodes
    shared = node in masked.station_nodes.values()          # another station snapped to the same node?
    assert bool(masked.station_mask[node]) == shared
    if not shared:
        for c in ("pm25_obs", "pm10_obs", "no2_obs"):
            assert masked.features[node, DYNAMIC_FEATURES.index(c)] == 0


def test_scaler_keeps_unobserved_zero(graph, stations):
    inj = DynamicLayerInjector(graph)
    dyn = inj.build(stations, [], NOW)
    from graph_engine.pyg_converter import node_features
    x = node_features(graph, dyn)
    sc = FeatureScaler().fit(x, dyn.station_mask)
    xs = sc.transform(x)
    j = NODE_FEATURES.index("pm25_obs")
    assert torch.all(xs[~torch.from_numpy(dyn.station_mask), j] == 0)
    assert torch.isfinite(xs).all()


def test_dynamic_loop_never_touches_osm(graph, stations, monkeypatch):
    import osmnx
    monkeypatch.setattr(osmnx, "graph_from_bbox", lambda *a, **k: (_ for _ in ()).throw(AssertionError("OSM download in loop!")))
    g2 = load_static_graph("dev")
    DynamicLayerInjector(g2).build(stations, [], NOW)
