"""Build/cache the static road graph once and report counts + dynamic-layer latency.

Usage: .venv/bin/python scripts/build_graph.py [--preset dev|city] [--force]
"""
from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline.etl import synthetic_snapshots  # noqa: E402
from data_pipeline.weather_fetcher import climatology  # noqa: E402
from graph_engine.layer_injector import DynamicLayerInjector, StationObs, weather_obs_from_points  # noqa: E402
from graph_engine.pyg_converter import to_pyg  # noqa: E402
from graph_engine.road_graph import build_static_graph, cache_path, load_static_graph  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="dev")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    raw = build_static_graph(a.preset, force=a.force)
    g = load_static_graph(a.preset, build_if_missing=False)
    print(f"cache: {cache_path(a.preset)}  ({cache_path(a.preset).stat().st_size / 1e6:.1f} MB)")
    print(f"source={raw['stats'].get('source')} built_at={raw['built_at']} build_seconds={raw['build_seconds']}")
    print(f"nodes={g.num_nodes}  segments={g.num_segments}  directed_edges={g.edge_index.shape[1]} "
          f"(road={int(raw['edge_road_flag'].sum())}, proximity={int((raw['edge_road_flag'] == 0).sum())})")
    now = datetime.now(timezone.utc)
    stations = [StationObs(s.station_id, s.lat, s.lon, s.concentrations["pm25"], s.concentrations["pm10"], s.concentrations["no2"])
                for s in synthetic_snapshots(now)]
    wx = weather_obs_from_points(climatology(now))
    inj = DynamicLayerInjector(g)
    lat = []
    for _ in range(10):
        t0 = time.perf_counter()
        dyn = inj.build(stations, wx, now)
        data = to_pyg(g, dyn)
        lat.append(time.perf_counter() - t0)
    print(f"dynamic layer update (AQI+wind+traffic+edge_attr+PyG): median {statistics.median(lat) * 1000:.1f} ms, "
          f"max {max(lat) * 1000:.1f} ms  → {'OK <2s' if max(lat) < 2 else 'TOO SLOW'}")
    print(f"stations snapped: {len(dyn.station_nodes)}  x={tuple(data.x.shape)} edge_attr={tuple(data.edge_attr.shape)}")
    return 0 if max(lat) < 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
