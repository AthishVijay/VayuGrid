"""Historical hourly Bengaluru concentrations (µg/m³) for ML training.

* Live: OpenAQ v3 (https://api.openaq.org/v3) when OPENAQ_API_KEY is set.
* Offline: `BengaluruDispersionSimulator`, a deterministic, physically motivated
  multi-station spatiotemporal generator (Gaussian-plume-like advection of PM2.5/PM10/NO2
  from real Bengaluru emission hotspots, diurnal traffic profiles, boundary-layer dilution,
  synoptic wind rotation, regional background). Calibrated to KSPCB station averages
  (docs/kspcb_discovery.md). Rows are tagged value_type="concentration", source="SYNTHETIC".
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .http_utils import get_with_retries
from .schemas import FetchStatus
from .settings import get_settings
from .stations import REGISTRY

log = logging.getLogger(__name__)
OPENAQ_URL = "https://api.openaq.org/v3"
BLR_CENTER = (12.9716, 77.5946)
KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON = 111.32 * math.cos(math.radians(12.97))

COLUMNS = ["timestamp", "station_id", "name", "source", "lat", "lon", "pm25", "pm10", "no2",
           "wind_speed", "wind_from_deg", "temperature", "rh", "blh"]


@dataclass(frozen=True)
class Source:
    name: str
    lat: float
    lon: float
    q_pm: float      # PM2.5 emission strength (relative µg/m³ at source)
    q_no2: float
    kind: str        # traffic | industrial | mixed


SOURCES = [
    Source("Peenya Industrial", 13.030, 77.515, 38, 18, "industrial"),
    Source("Silk Board Junction", 12.917, 77.623, 42, 34, "traffic"),
    Source("Majestic / KR Market", 12.975, 77.574, 34, 30, "traffic"),
    Source("ORR Marathahalli", 12.952, 77.700, 30, 26, "traffic"),
    Source("Hebbal Flyover", 13.036, 77.592, 28, 26, "traffic"),
    Source("Mysore Road", 12.952, 77.535, 30, 22, "mixed"),
    Source("Whitefield EPIP", 12.985, 77.730, 22, 12, "industrial"),
    Source("Hosur Road Electronic City", 12.860, 77.660, 26, 18, "mixed"),
    Source("KR Puram", 13.005, 77.690, 24, 20, "traffic"),
    Source("MG Road CBD", 12.975, 77.607, 22, 24, "traffic"),
]


def _traffic_profile(ist_hour: np.ndarray) -> np.ndarray:
    """Bengaluru double rush-hour peaks (08:30–11:00, 17:30–21:00 IST)."""
    am = np.exp(-0.5 * ((ist_hour - 9.6) / 1.3) ** 2)
    pm = np.exp(-0.5 * ((ist_hour - 19.2) / 1.6) ** 2)
    return 0.35 + 0.9 * am + 1.0 * pm


class BengaluruDispersionSimulator:
    """Deterministic: the field at any timestamp depends only on (seed, timestamp, location)."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.phases = rng.uniform(0, 2 * np.pi, size=16)
        self.station_noise_phase = {}
        self._rng_seed = seed

    # ---- meteorology -----------------------------------------------------------------
    def meteo(self, ts: pd.DatetimeIndex) -> dict[str, np.ndarray]:
        t_h = ((ts - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds().to_numpy() / 3600.0).astype(float)
        ist_h = ((t_h + 5.5) % 24).astype(float)
        doy = ts.dayofyear.to_numpy().astype(float)
        p = self.phases
        # seasonal mean direction: NE monsoon (Oct–Feb) ≈ 80°, SW monsoon (Jun–Sep) ≈ 255°
        seasonal = 80 + 175 * np.clip(np.sin((doy - 100) / 365 * 2 * np.pi), 0, 1)
        synoptic = 35 * np.sin(2 * np.pi * t_h / 97 + p[0]) + 20 * np.sin(2 * np.pi * t_h / 41 + p[1])
        diurnal_turn = 15 * np.sin(2 * np.pi * (ist_h - 14) / 24)
        from_deg = (seasonal + synoptic + diurnal_turn) % 360
        speed = 2.4 + 1.4 * np.sin(2 * np.pi * (ist_h - 9) / 24) + 0.8 * np.sin(2 * np.pi * t_h / 61 + p[2])
        speed = np.clip(speed, 0.4, 8.0)
        blh = 300 + 1250 * np.clip(np.sin((ist_h - 7) / 12 * np.pi), 0, 1) ** 1.2 + 60 * np.sin(2 * np.pi * t_h / 53 + p[3])
        temp = 22 + 6 * np.sin(2 * np.pi * (ist_h - 9) / 24) + 1.5 * np.sin(2 * np.pi * t_h / 133 + p[4])
        rh = np.clip(68 - 20 * np.sin(2 * np.pi * (ist_h - 9) / 24) + 8 * np.sin(2 * np.pi * t_h / 71 + p[5]), 20, 98)
        return {"wind_speed": speed, "wind_from_deg": from_deg, "blh": blh, "temperature": temp, "rh": rh, "ist_hour": ist_h, "t_h": t_h}

    # ---- concentration field -----------------------------------------------------------
    def field(self, lats: np.ndarray, lons: np.ndarray, ts: pd.DatetimeIndex) -> dict[str, np.ndarray]:
        """Returns pm25/pm10/no2 arrays of shape [T, P] for points (lats, lons)."""
        m = self.meteo(ts)
        lats, lons = np.asarray(lats, float), np.asarray(lons, float)
        rad = np.deg2rad(m["wind_from_deg"])
        wx, wy = -np.sin(rad), -np.cos(rad)                    # downwind unit vector [T]
        traffic = _traffic_profile(m["ist_hour"])               # [T]
        dilution = (650.0 / m["blh"]) ** 0.55                    # [T]
        vent = 1.0 / (1.0 + 0.18 * m["wind_speed"])               # stronger wind → dispersion
        pm = np.zeros((len(ts), len(lats)))
        no2 = np.zeros_like(pm)
        for s in SOURCES:
            dx = (lons - s.lon) * KM_PER_DEG_LON                 # [P] km
            dy = (lats - s.lat) * KM_PER_DEG_LAT
            par = dx[None, :] * wx[:, None] + dy[None, :] * wy[:, None]      # downwind km [T,P]
            perp = np.abs(-dx[None, :] * wy[:, None] + dy[None, :] * wx[:, None])
            sigma = 0.7 + 0.28 * np.clip(par, 0, None)
            plume = np.where(par > 0, np.exp(-0.5 * (perp / sigma) ** 2) * np.exp(-par / (4.0 + 1.2 * m["wind_speed"][:, None])), 0.0)
            near = np.exp(-0.5 * (dx**2 + dy**2)[None, :] / 0.9**2)
            prof = traffic if s.kind == "traffic" else (0.75 + 0.25 * traffic if s.kind == "mixed" else 0.9 + 0.1 * np.sin(2 * np.pi * (m["ist_hour"] - 13) / 24))
            k = (0.65 * plume + 0.55 * near) * (prof * dilution * vent)[:, None]
            pm += s.q_pm * k
            no2 += s.q_no2 * k * 1.15
        p = self.phases
        background = 18 + 6 * np.sin(2 * np.pi * m["t_h"] / 113 + p[6]) + 4 * np.sin(2 * np.pi * m["t_h"] / 29 + p[7])
        background = background * dilution ** 0.6
        # small-scale spatial texture (deterministic smooth noise)
        tex = 0.06 * np.sin(lats[None, :] * 310 + p[8] + m["t_h"][:, None] / 17) * np.cos(lons[None, :] * 290 + p[9])
        pm25 = (background[:, None] + pm) * (1 + tex)
        dust = 1.75 + 0.35 * np.sin(lats * 400 + p[10]) ** 2          # road-dust ratio varies by site
        pm10 = pm25 * dust[None, :] + 8 * dilution[:, None]
        no2 = 9 + no2 * (1 + tex)
        return {"pm25": pm25, "pm10": pm10, "no2": no2, **{k: m[k] for k in ("wind_speed", "wind_from_deg", "blh", "temperature", "rh")}}

    def history(self, sites: pd.DataFrame, start: datetime, hours: int, freq: str = "1h", noise: float = 0.05) -> pd.DataFrame:
        ts = pd.date_range(start=pd.Timestamp(start).tz_convert("UTC") if pd.Timestamp(start).tzinfo else pd.Timestamp(start, tz="UTC"),
                           periods=hours, freq=freq)
        f = self.field(sites["lat"].to_numpy(), sites["lon"].to_numpy(), ts)
        rng = np.random.default_rng(self.seed + 7)
        frames = []
        for j, row in enumerate(sites.itertuples(index=False)):
            # per-station AR(1) instrument/local noise
            e = np.zeros(len(ts))
            z = rng.normal(0, noise, size=len(ts))
            for i in range(1, len(ts)):
                e[i] = 0.8 * e[i - 1] + z[i]
            frames.append(pd.DataFrame({
                "timestamp": ts, "station_id": row.station_id, "name": row.name, "source": row.source,
                "lat": row.lat, "lon": row.lon,
                "pm25": np.clip(f["pm25"][:, j] * (1 + e), 2, None),
                "pm10": np.clip(f["pm10"][:, j] * (1 + 0.9 * e), 5, None),
                "no2": np.clip(f["no2"][:, j] * (1 + 1.2 * e), 1, None),
                "wind_speed": f["wind_speed"], "wind_from_deg": f["wind_from_deg"],
                "temperature": f["temperature"], "rh": f["rh"], "blh": f["blh"],
            }))
        return pd.concat(frames, ignore_index=True)[COLUMNS]


def registry_sites() -> pd.DataFrame:
    return pd.DataFrame([{"station_id": s.station_id, "name": s.name, "source": s.operator, "lat": s.lat, "lon": s.lon} for s in REGISTRY])


def sites_for_bbox(bbox: tuple[float, float, float, float], n_virtual: int = 11, seed: int = 42, margin: float = 0.0) -> pd.DataFrame:
    """Real registry stations inside bbox + deterministic virtual low-cost sensor sites (source=SYNTHETIC).

    Virtual sites stand in for the dense community sensor network OpenAQ returns live, so LOSO
    has enough folds on small graphs. They are always tagged SYNTHETIC.
    """
    s, n, w, e = bbox
    reg = registry_sites()
    inside = reg[(reg.lat >= s - margin) & (reg.lat <= n + margin) & (reg.lon >= w - margin) & (reg.lon <= e + margin)]
    rng = np.random.default_rng(seed)
    # jittered grid → well-spread, reproducible
    k = int(math.ceil(math.sqrt(max(n_virtual, 1))))
    cells = [(i, j) for i in range(k) for j in range(k)]
    rng.shuffle(cells)
    virt = []
    for idx, (i, j) in enumerate(cells[:n_virtual]):
        la = s + (i + 0.2 + 0.6 * rng.random()) / k * (n - s)
        lo = w + (j + 0.2 + 0.6 * rng.random()) / k * (e - w)
        virt.append({"station_id": f"syn_{idx:02d}", "name": f"Virtual sensor {idx:02d}", "source": "SYNTHETIC", "lat": round(la, 5), "lon": round(lo, 5)})
    return pd.concat([inside, pd.DataFrame(virt)], ignore_index=True)


def synthetic_history(bbox: tuple[float, float, float, float], hours: int = 24 * 14, end: datetime | None = None,
                      seed: int = 42, n_virtual: int = 11) -> pd.DataFrame:
    end = end or datetime(2026, 12, 1, tzinfo=timezone.utc)
    start = end - timedelta(hours=hours)
    sim = BengaluruDispersionSimulator(seed)
    return sim.history(sites_for_bbox(bbox, n_virtual=n_virtual, seed=seed), start, hours)


# ---------------------------------------------------------------------------------------
# OpenAQ v3 live backfill
# ---------------------------------------------------------------------------------------
PARAM_MAP = {"pm25": "pm25", "pm2.5": "pm25", "pm10": "pm10", "no2": "no2"}


async def fetch_openaq_history(hours: int = 24 * 7, radius_m: int = 25000, api_key: str | None = None,
                               max_sensors: int = 60) -> tuple[pd.DataFrame, FetchStatus]:
    key = api_key or get_settings().openaq_api_key
    if not key:
        return pd.DataFrame(columns=COLUMNS), FetchStatus("OPENAQ", ok=False, mode="disabled", error="OPENAQ_API_KEY not set")
    hdr = {"X-API-Key": key, "Accept": "application/json"}
    try:
        resp = await get_with_retries(f"{OPENAQ_URL}/locations", headers=hdr, params={
            "coordinates": f"{BLR_CENTER[0]},{BLR_CENTER[1]}", "radius": radius_m, "limit": 1000})
        locs = resp.json().get("results", [])
        end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        start = end - timedelta(hours=hours)
        rows = []
        n_sensors = 0
        for loc in locs:
            coords = loc.get("coordinates") or {}
            for sensor in loc.get("sensors", []):
                par = PARAM_MAP.get(str((sensor.get("parameter") or {}).get("name", "")).lower())
                if not par or n_sensors >= max_sensors:
                    continue
                units = str((sensor.get("parameter") or {}).get("units", "µg/m³")).lower()
                n_sensors += 1
                r = await get_with_retries(f"{OPENAQ_URL}/sensors/{sensor['id']}/hours", headers=hdr, params={
                    "datetime_from": start.isoformat(), "datetime_to": end.isoformat(), "limit": 1000})
                for m in r.json().get("results", []):
                    v = m.get("value")
                    if v is None or v < 0:
                        continue
                    if "ppm" in units and par == "no2":
                        v = v * 1880.0   # ppm → µg/m³ at 25 °C
                    rows.append({"timestamp": pd.Timestamp(m["period"]["datetimeFrom"]["utc"]), "station_id": f"oaq_{loc['id']}",
                                 "name": loc.get("name", ""), "source": "OPENAQ", "lat": coords.get("latitude"),
                                 "lon": coords.get("longitude"), "param": par, "value": float(v)})
        if not rows:
            raise RuntimeError("OpenAQ returned no hourly measurements")
        long = pd.DataFrame(rows)
        wide = long.pivot_table(index=["timestamp", "station_id", "name", "source", "lat", "lon"], columns="param", values="value").reset_index()
        for c in COLUMNS:
            if c not in wide:
                wide[c] = np.nan
        return wide[COLUMNS], FetchStatus("OPENAQ", ok=True, n_records=len(wide), detail={"sensors": n_sensors, "locations": len(locs)})
    except Exception as exc:  # noqa: BLE001
        log.warning("OpenAQ backfill failed: %s", exc)
        return pd.DataFrame(columns=COLUMNS), FetchStatus("OPENAQ", ok=False, mode="fallback", error=str(exc)[:300])


async def load_training_history(bbox: tuple[float, float, float, float], hours: int = 24 * 14, seed: int = 42,
                                n_virtual: int = 11, prefer_live: bool = True) -> tuple[pd.DataFrame, str]:
    """OpenAQ if configured and non-empty inside bbox, else deterministic simulator."""
    if prefer_live and get_settings().openaq_api_key:
        df, st = await fetch_openaq_history(hours=hours)
        if st.ok:
            s, n, w, e = bbox
            df = df[(df.lat >= s) & (df.lat <= n) & (df.lon >= w) & (df.lon <= e)]
            if df["station_id"].nunique() >= 4:
                return df, "openaq"
    return synthetic_history(bbox, hours=hours, seed=seed, n_virtual=n_virtual), "synthetic"
