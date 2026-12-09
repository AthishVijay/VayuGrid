"""Observation-calibrated hourly training history — no API keys required.

Sources (all free / keyless):
* KSPCB monthly CAAQMS PDFs → REAL daily 24-h mean PM2.5 / PM10 / NO2 at 11 Bengaluru stations
  (~2 years, `kspcb_fetcher.fetch_kspcb_history`).
* Open-Meteo Air-Quality API (CAMS) → hourly modelled PM2.5 / PM10 / NO2 at each station: used ONLY
  for the *intra-day shape*, and as a regional-background input feature.
* Open-Meteo ERA5 archive → hourly wind, temperature, RH, boundary-layer height.

Hourly series per station/pollutant:  C[h] = C_real_daily(d) × CAMS[h] / mean(CAMS over IST day d)
so every daily mean equals the real KSPCB measurement exactly. Honesty note: the *hourly* shape is
model-derived, so the trustworthy accuracy number is the DAILY comparison against the real KSPCB
values (`daily_truth`), which `train_loso` / `run_benchmarks` report separately.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .http_utils import get_with_retries
from .settings import BENGALURU_WEATHER_BBOX, CACHE_DIR
from .stations import BY_ID

log = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CAMS_VARS = {"pm2_5": "pm25", "pm10": "pm10", "nitrogen_dioxide": "no2"}
MET_VARS = "wind_speed_10m,wind_direction_10m,temperature_2m,relative_humidity_2m,boundary_layer_height"
POLS = ("pm25", "pm10", "no2")
CAMS_DEFAULT = {"pm25": 22.0, "pm10": 26.0, "no2": 17.0}       # Bengaluru CAMS 2-yr means (fallback)
HYBRID_CACHE = CACHE_DIR / "hybrid_history.pkl"


def _as_list(j):
    return j if isinstance(j, list) else [j]


async def fetch_cams_history(points: list[tuple[float, float]], start: date, end: date) -> list[pd.DataFrame]:
    """Hourly CAMS PM2.5/PM10/NO2 (UTC index) for each (lat, lon)."""
    r = await get_with_retries(AQ_URL, params={
        "latitude": ",".join(f"{p[0]:.4f}" for p in points), "longitude": ",".join(f"{p[1]:.4f}" for p in points),
        "hourly": ",".join(CAMS_VARS), "start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": "UTC"},
        timeout=180, retries=3)
    out = []
    for j in _as_list(r.json()):
        h = j["hourly"]
        df = pd.DataFrame({CAMS_VARS[k]: pd.to_numeric(pd.Series(h[k]), errors="coerce") for k in CAMS_VARS})
        df.index = pd.to_datetime(h["time"], utc=True)
        out.append(df.interpolate(limit=6).bfill().ffill())
    return out


async def fetch_weather_archive(start: date, end: date, n: int = 3) -> pd.DataFrame:
    """City-mean hourly ERA5 meteorology over a 3×3 grid (u/v averaged, then speed/direction)."""
    s, nn, w, e = BENGALURU_WEATHER_BBOX
    pts = [(la, lo) for la in np.linspace(s, nn, n) for lo in np.linspace(w, e, n)]
    r = await get_with_retries(ARCHIVE_URL, params={
        "latitude": ",".join(f"{p[0]:.4f}" for p in pts), "longitude": ",".join(f"{p[1]:.4f}" for p in pts),
        "hourly": MET_VARS, "start_date": start.isoformat(), "end_date": end.isoformat(), "wind_speed_unit": "ms",
        "timezone": "UTC"}, timeout=180, retries=3)
    frames = []
    for j in _as_list(r.json()):
        h = j["hourly"]
        spd = np.asarray(h["wind_speed_10m"], float)
        rad = np.radians(np.asarray(h["wind_direction_10m"], float))
        frames.append(pd.DataFrame({"u": -spd * np.sin(rad), "v": -spd * np.cos(rad), "temperature": h["temperature_2m"],
                                    "rh": h["relative_humidity_2m"], "blh": h["boundary_layer_height"]},
                                   index=pd.to_datetime(h["time"], utc=True)).astype(float))
    m = sum(frames) / len(frames)
    out = pd.DataFrame(index=m.index)
    out["wind_speed"] = np.hypot(m.u, m.v)
    out["wind_from_deg"] = (np.degrees(np.arctan2(-m.u, -m.v)) + 360) % 360
    out["temperature"], out["rh"], out["blh"] = m.temperature, m.rh, m.blh
    return out.interpolate(limit=6).bfill().ffill()


def kspcb_daily() -> pd.DataFrame:
    """Real daily KSPCB means: index (station_id, ist_date), columns pm25/pm10/no2 (NaN if not reported)."""
    from .kspcb_fetcher import load_history

    rows = [{"station_id": r.station_id, "date": r.timestamp.astimezone(IST).date(), "pol": r.pollutant, "v": r.value}
            for r in load_history() if r.station_id and r.pollutant in POLS and r.value is not None and r.value >= 0]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=list(POLS))
    wide = df.pivot_table(index=["station_id", "date"], columns="pol", values="v", aggfunc="mean")
    for p in POLS:
        if p not in wide:
            wide[p] = np.nan
    # remove physically implausible spikes (> 6× the station median) — stuck/garbled PDF cells
    med = wide.groupby(level=0).transform("median")
    return wide[list(POLS)].where(wide[list(POLS)] <= 6 * med[list(POLS)])


async def build_hybrid_history(days: int | None = None, use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(hourly history in the `openaq_backfill.COLUMNS` layout + cams_* columns, daily_truth)."""
    if use_cache and HYBRID_CACHE.exists():
        d = pd.read_pickle(HYBRID_CACHE)
        hist, daily = d["hourly"], d["daily"]
        if days:
            cut = hist.timestamp.max() - pd.Timedelta(days=days)
            hist = hist[hist.timestamp > cut]
            daily = daily[daily.index.get_level_values(1) > cut.tz_convert(IST).date()]
        return hist, daily
    daily = kspcb_daily()
    if daily.empty:
        raise RuntimeError("no KSPCB history — run kspcb_fetcher.fetch_kspcb_history() first")
    ids = sorted({sid for sid in daily.index.get_level_values(0) if sid in BY_ID})
    d0, d1 = min(daily.index.get_level_values(1)), max(daily.index.get_level_values(1))
    start, end = d0 - timedelta(days=1), d1 + timedelta(days=1)
    cams, met = await asyncio.gather(fetch_cams_history([(BY_ID[s].lat, BY_ID[s].lon) for s in ids], start, end),
                                     fetch_weather_archive(start, end))
    frames = []
    for sid, cdf in zip(ids, cams):
        meta = BY_ID[sid]
        cdf = cdf.copy()
        ist_day = cdf.index.tz_convert(IST).date
        shape = cdf / cdf.groupby(ist_day).transform("mean").clip(lower=1e-3)
        real = daily.loc[sid].reindex(pd.Index(ist_day))
        f = pd.DataFrame({"timestamp": cdf.index, "station_id": sid, "name": meta.name, "source": "KSPCB",
                          "lat": meta.lat, "lon": meta.lon})
        for p in POLS:
            f[p] = real[p].to_numpy() * shape[p].to_numpy()
            f[f"cams_{p}"] = cdf[p].to_numpy()
        frames.append(f)
    hist = pd.concat(frames, ignore_index=True)
    hist = hist.join(met, on="timestamp")
    hist = hist[(hist.timestamp >= pd.Timestamp(d0, tz=IST).tz_convert("UTC"))
                & (hist.timestamp < pd.Timestamp(d1 + timedelta(days=1), tz=IST).tz_convert("UTC"))]
    hist = hist.dropna(subset=list(POLS), how="all").reset_index(drop=True)
    daily = daily.loc[daily.index.get_level_values(0).isin(ids)]
    pd.to_pickle({"hourly": hist, "daily": daily, "built_at": datetime.now(timezone.utc).isoformat()}, HYBRID_CACHE)
    log.info("hybrid history: %d rows, %d stations, %s → %s", len(hist), len(ids), d0, d1)
    if days:
        return await build_hybrid_history(days, use_cache=True)
    return hist, daily


# ---------------------------------------------------------------------------- live helpers
async def fetch_cams_current(points: list[tuple[float, float]] | None = None, now: datetime | None = None) -> tuple[list[dict], str]:
    """CAMS background on a 3×3 grid for the current hour → ([{lat, lon, pm25, pm10, no2, ratio_pm25, ...}], mode).
    ratio_* = current hour / mean over the current IST day (the intra-day shape used to scale climatology)."""
    s, nn, w, e = BENGALURU_WEATHER_BBOX
    pts = points or [(la, lo) for la in np.linspace(s, nn, 3) for lo in np.linspace(w, e, 3)]
    now = now or datetime.now(timezone.utc)
    try:
        r = await get_with_retries(AQ_URL, params={
            "latitude": ",".join(f"{p[0]:.4f}" for p in pts), "longitude": ",".join(f"{p[1]:.4f}" for p in pts),
            "hourly": ",".join(CAMS_VARS), "past_days": 1, "forecast_days": 2, "timezone": "UTC"}, timeout=20, retries=2)
        out = []
        for (la, lo), j in zip(pts, _as_list(r.json())):
            h = j["hourly"]
            idx = pd.to_datetime(h["time"], utc=True)
            df = pd.DataFrame({CAMS_VARS[k]: pd.to_numeric(pd.Series(h[k]), errors="coerce").to_numpy() for k in CAMS_VARS},
                              index=idx).interpolate(limit=6).bfill().ffill()
            cur = df.iloc[int(np.argmin(np.abs((idx - pd.Timestamp(now)).total_seconds())))]
            day = df[df.index.tz_convert(IST).date == pd.Timestamp(now).tz_convert(IST).date()].mean()
            rec = {"lat": la, "lon": lo}
            for p in POLS:
                rec[p] = float(cur[p])
                rec[f"ratio_{p}"] = float(np.clip(cur[p] / max(day[p], 1e-3), 0.3, 3.0))
            out.append(rec)
        return out, "live"
    except Exception as exc:  # noqa: BLE001
        log.warning("CAMS fetch failed (%s); using climatological background", exc)
        return [{"lat": la, "lon": lo, **CAMS_DEFAULT, **{f"ratio_{p}": 1.0 for p in POLS}} for la, lo in pts], "fallback"


def station_climatology() -> pd.DataFrame:
    """Real-data climatology: mean daily concentration per (station, month) from 2 yr of KSPCB data."""
    d = kspcb_daily()
    if d.empty:
        return d
    d = d.reset_index()
    d["month"] = pd.to_datetime(d["date"]).dt.month
    return d.groupby(["station_id", "month"])[list(POLS)].mean()


def estimated_station_values(now: datetime, cams: list[dict] | None = None) -> list[dict]:
    """Real-data live estimate for every KSPCB station when no fresh observation exists:
    2-yr KSPCB monthly mean (REAL) × current CAMS intra-day ratio at the nearest CAMS grid point."""
    clim = station_climatology()
    if clim.empty:
        return []
    month = now.astimezone(IST).month
    out = []
    for sid in sorted(set(clim.index.get_level_values(0))):
        if sid not in BY_ID or (sid, month) not in clim.index:
            continue
        m = BY_ID[sid]
        base = clim.loc[(sid, month)]
        ratio = {p: 1.0 for p in POLS}
        if cams:
            c = min(cams, key=lambda c: (c["lat"] - m.lat) ** 2 + (c["lon"] - m.lon) ** 2)
            ratio = {p: c.get(f"ratio_{p}", 1.0) for p in POLS}
        out.append({"station_id": sid, "name": m.name, "lat": m.lat, "lon": m.lon, "zone": m.zone,
                    **{p: (float(base[p]) * ratio[p] if np.isfinite(base[p]) else float("nan")) for p in POLS}})
    return out
