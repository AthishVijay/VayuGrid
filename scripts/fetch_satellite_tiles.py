"""Download Sentinel-2 cloudless satellite tiles for the Bengaluru bbox (one-time, cached).

Imagery: "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus
Sentinel data 2016)", licensed CC BY 4.0, so it may be bundled into the shareable snapshot with attribution.
The snapshot cannot load remote tiles (strict CSP), so export_snapshot.py packs these into data/satellite.json.

    .venv/bin/python scripts/fetch_satellite_tiles.py
"""
from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline.settings import GRAPH_PRESETS  # noqa: E402

CACHE = ROOT / "data" / "cache" / "s2tiles"
URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"
ZOOMS = range(10, 15)            # 10 m imagery: z14 ≈ 9.5 m/px, deeper zooms add nothing
ATTRIBUTION = ('Sentinel-2 cloudless – s2maps.eu by EOX IT Services GmbH '
               '(contains modified Copernicus Sentinel data 2016), CC BY 4.0')


def tile_xy(lat: float, lon: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def tile_list(bbox: tuple[float, float, float, float]) -> list[tuple[int, int, int]]:
    s, n, w, e = bbox
    out = []
    for z in ZOOMS:
        x0, y0 = tile_xy(n, w, z)
        x1, y1 = tile_xy(s, e, z)
        out += [(z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    return out


async def main(preset: str = "bengaluru") -> int:
    tiles = tile_list(GRAPH_PRESETS[preset])
    todo = [t for t in tiles if not (CACHE / f"{t[0]}/{t[1]}/{t[2]}.jpg").exists()]
    print(f"{len(tiles)} tiles, {len(todo)} to download")
    sem = asyncio.Semaphore(4)
    failed = []

    async def one(client: httpx.AsyncClient, z: int, x: int, y: int) -> None:
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.get(URL.format(z=z, x=x, y=y), timeout=30)
                    r.raise_for_status()
                    p = CACHE / f"{z}/{x}/{y}.jpg"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(r.content)
                    return
                except httpx.HTTPError:
                    await asyncio.sleep(1 + attempt)
            failed.append((z, x, y))

    async with httpx.AsyncClient(headers={"User-Agent": "aqi-dashboard-tile-cache/1.0"}) as client:
        await asyncio.gather(*(one(client, *t) for t in todo))
    print(f"done; {len(failed)} failed" + (f": {failed[:5]}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(*sys.argv[1:])))
