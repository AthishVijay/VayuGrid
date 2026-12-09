"""Open-Meteo (free, no key) real-time + 24 h hourly weather on a grid over Bengaluru."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from .http_utils import get_with_retries
from .schemas import FetchStatus
from .settings import BENGALURU_WEATHER_BBOX, get_settings

log = logging.getLogger(__name__)
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY = "wind_speed_10m,wind_direction_10m,temperature_2m,relative_humidity_2m,boundary_layer_height"


@dataclass
class WeatherPoint:
    lat: float
    lon: float
    wind_speed_ms: float
    wind_from_deg: float
    temperature_c: float
    rh_pct: float
    blh_m: float
    hourly: dict[str, list] = field(default_factory=dict)   # next 24 h

    @property
    def uv(self) -> tuple[float, float]:
        return wind_uv(self.wind_speed_ms, self.wind_from_deg)


def wind_uv(speed: float, from_deg: float) -> tuple[float, float]:
    """Meteorological convention: wind FROM `from_deg` → vector pointing downwind (u east, v north)."""
    rad = math.radians(from_deg)
    return -speed * math.sin(rad), -speed * math.cos(rad)


def grid_points(n: int = 3, bbox=BENGALURU_WEATHER_BBOX) -> list[tuple[float, float]]:
    s, nn, w, e = bbox
    return [(float(la), float(lo)) for la in np.linspace(s, nn, n) for lo in np.linspace(w, e, n)]


def climatology(now: datetime | None = None, points: list[tuple[float, float]] | None = None) -> list[WeatherPoint]:
    """Deterministic Bengaluru climatological fallback (NE monsoon Oct–Feb, SW monsoon Jun–Sep)."""
    now = now or datetime.now(timezone.utc)
    m = now.month
    from_deg = 80.0 if m in (10, 11, 12, 1, 2) else (255.0 if m in (5, 6, 7, 8, 9) else 200.0)
    ist_h = (now.hour + 5.5) % 24
    speed = 2.2 + 1.3 * math.sin((ist_h - 9) / 24 * 2 * math.pi) + (1.5 if from_deg == 255 else 0)
    blh = 350 + 1100 * max(0.0, math.sin((ist_h - 7) / 12 * math.pi))
    temp = 22 + 6 * math.sin((ist_h - 9) / 24 * 2 * math.pi)
    rh = 70 - 20 * math.sin((ist_h - 9) / 24 * 2 * math.pi)
    pts = points or grid_points()
    return [WeatherPoint(la, lo, round(max(0.5, speed), 2), from_deg, round(temp, 1), round(rh, 1), round(blh, 0)) for la, lo in pts]


async def fetch_weather(points: list[tuple[float, float]] | None = None, timeout: float | None = None,
                        retries: int = 2) -> tuple[list[WeatherPoint], FetchStatus]:
    pts = points or grid_points()
    params = {
        "latitude": ",".join(f"{p[0]:.4f}" for p in pts), "longitude": ",".join(f"{p[1]:.4f}" for p in pts),
        "current": "wind_speed_10m,wind_direction_10m,temperature_2m,relative_humidity_2m",
        "hourly": HOURLY, "forecast_hours": 24, "wind_speed_unit": "ms", "timezone": "UTC",
    }
    try:
        resp = await get_with_retries(OPEN_METEO_URL, params=params, timeout=timeout or get_settings().http_timeout_s, retries=retries)
        data = resp.json()
        items = data if isinstance(data, list) else [data]
        out: list[WeatherPoint] = []
        for (la, lo), it in zip(pts, items):
            cur, hr = it.get("current", {}), it.get("hourly", {})
            blh = next((b for b in (hr.get("boundary_layer_height") or []) if b is not None), 800.0)
            out.append(WeatherPoint(la, lo, float(cur.get("wind_speed_10m") or 0.0), float(cur.get("wind_direction_10m") or 0.0),
                                    float(cur.get("temperature_2m") or 25.0), float(cur.get("relative_humidity_2m") or 60.0),
                                    float(blh), hourly={k: hr.get(k, []) for k in ["time", *HOURLY.split(",")]}))
        if not out:
            raise ValueError("empty Open-Meteo response")
        return out, FetchStatus("OPEN_METEO", ok=True, n_records=len(out))
    except Exception as exc:  # noqa: BLE001
        log.warning("Open-Meteo fetch failed (%s); using climatology", exc)
        clim = climatology(points=pts)
        return clim, FetchStatus("OPEN_METEO", ok=False, n_records=len(clim), mode="fallback", error=str(exc)[:300])


def hourly_mean_series(points: list[WeatherPoint], start: datetime | None = None) -> dict[str, np.ndarray]:
    """City-mean 24 h hourly series (falls back to repeated current values)."""
    keys = ["wind_speed_10m", "wind_direction_10m", "temperature_2m", "relative_humidity_2m", "boundary_layer_height"]
    if points and points[0].hourly.get("time"):
        arr = {k: np.nanmean(np.array([[v if v is not None else np.nan for v in p.hourly.get(k, [])] for p in points], dtype=float), axis=0) for k in keys}
        return arr
    p = points[0] if points else climatology()[0]
    return {"wind_speed_10m": np.full(24, p.wind_speed_ms), "wind_direction_10m": np.full(24, p.wind_from_deg),
            "temperature_2m": np.full(24, p.temperature_c), "relative_humidity_2m": np.full(24, p.rh_pct),
            "boundary_layer_height": np.full(24, p.blh_m)}


