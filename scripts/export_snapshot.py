"""Export a static, shareable snapshot of the dashboard.

Builds the frontend with VITE_SNAPSHOT=1 (relative paths, no backend) and writes the running API's current
responses into frontend/dist-snapshot/data/*.json. The result opens anywhere without a server or API keys.

    ./scripts/dev.sh &                         # backend must be running on :8000
    .venv/bin/python scripts/export_snapshot.py
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "frontend"
OUT = FRONT / "dist-snapshot"
API = os.environ.get("SNAPSHOT_API", "http://127.0.0.1:8000")
TILES = ROOT / "data" / "cache" / "s2tiles"      # from scripts/fetch_satellite_tiles.py
KEEP = ("segment_id", "aqi", "pm25", "pm10", "no2", "confidence", "road_class", "name",
        "aqi_h1", "aqi_h3", "aqi_h6", "aqi_h12", "aqi_h24",
        "us_aqi", "us_aqi_h1", "us_aqi_h3", "us_aqi_h6", "us_aqi_h12", "us_aqi_h24")


def get(client: httpx.Client, path: str):
    r = client.get(f"{API}{path}", timeout=120)
    r.raise_for_status()
    return r.json()


def slim_geojson(g: dict) -> dict:
    for f in g["features"]:
        f["properties"] = {k: f["properties"][k] for k in KEEP if k in f["properties"]}
        f["geometry"]["coordinates"] = [[round(x, 5), round(y, 5)] for x, y in f["geometry"]["coordinates"]]
    return g


def dump(name: str, obj) -> int:
    p = OUT / "data" / f"{name}.json"
    p.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
    return p.stat().st_size


def main() -> int:
    subprocess.run(["npm", "run", "build"], cwd=FRONT, check=True, env={**os.environ, "VITE_SNAPSHOT": "1"})
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with httpx.Client() as c:
        stations = get(c, "/api/v1/stations")
        payload = {
            "health": get(c, "/health"),
            "geojson": slim_geojson(get(c, "/api/v1/aqi/geojson")),
            "stations": stations,
            "wind": get(c, "/api/v1/wind/geojson"),
            "benchmarks": get(c, "/api/v1/benchmarks"),
            "trajectory": {s["station_id"]: get(c, f"/api/v1/aqi/trajectory?station_id={s['station_id']}") for s in stations},
        }
    if TILES.exists():                         # bundled satellite basemap (the snapshot's CSP blocks remote tiles)
        sys.path.insert(0, str(ROOT))
        from scripts.fetch_satellite_tiles import ATTRIBUTION, ZOOMS
        payload["satellite"] = {
            "attribution": ATTRIBUTION, "minzoom": min(ZOOMS), "maxzoom": max(ZOOMS),
            "bounds": [77.46, 12.77, 77.78, 13.14],
            "tiles": {f"{p.parent.parent.name}/{p.parent.name}/{p.stem}": base64.b64encode(p.read_bytes()).decode()
                      for p in sorted(TILES.glob("*/*/*.jpg"))},
        }
    else:
        print("(no satellite tiles cached — run scripts/fetch_satellite_tiles.py to enable the Satellite view)")
    for name, obj in payload.items():
        print(f"data/{name}.json  {dump(name, obj) / 1e6:.2f} MB")
    print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
