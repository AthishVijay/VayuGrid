"""ETL: unit-aware normalisation, cross-source dedup, gap interpolation, stuck-sensor flags,
persistence and latest-snapshot caching."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import naqi
from .cache import get_cache
from .cpcb_fetcher import fetch_cpcb_karnataka
from .db import init_db, persist_readings, recent_values, session_factory
from .kspcb_fetcher import CACHE_FILE as KSPCB_CACHE, fetch_kspcb, load_cache as kspcb_cache
from .openaq_backfill import BengaluruDispersionSimulator, registry_sites
from .schemas import FetchStatus, RawReading, StationSnapshot
from .settings import get_settings
from .stations import BY_ID, match_station, slug_station_id
from .weather_fetcher import WeatherPoint, climatology, fetch_weather

log = logging.getLogger(__name__)
TARGET_POLLUTANTS = ("pm25", "pm10", "no2", "so2", "co", "o3", "nh3")
LIVE_MAX_AGE = timedelta(hours=3)
KSPCB_REFRESH = timedelta(hours=24)   # monthly PDF reports → no need to re-download every cycle


# ------------------------------------------------------------------ time-series cleaning
def interpolate_short_gaps(s: pd.Series, max_gap: int = 2) -> tuple[pd.Series, pd.Series]:
    """Linearly fill interior NaN runs of length <= max_gap. Returns (filled, was_interpolated)."""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    interior = s.ffill().notna() & s.bfill().notna()
    fill_mask = isna & (run_len <= max_gap) & interior
    interp = s.interpolate(method="linear", limit_area="inside")
    out = s.copy()
    out[fill_mask] = interp[fill_mask]
    return out, fill_mask


def flag_stuck(s: pd.Series, window: int = 4) -> pd.Series:
    """True for every reading inside a run of >= `window` consecutive identical (zero-variance) values."""
    v = s.to_numpy(dtype=float)
    flags = np.zeros(len(v), dtype=bool)
    i = 0
    while i < len(v):
        if np.isnan(v[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(v) and not np.isnan(v[j + 1]) and v[j + 1] == v[i]:
            j += 1
        if j - i + 1 >= window:
            flags[i:j + 1] = True
        i = j + 1
    return pd.Series(flags, index=s.index)


def clean_timeseries(df: pd.DataFrame, value_cols=("pm25", "pm10", "no2"), freq: str = "1h", max_gap: int = 2,
                     stuck_window: int = 4) -> pd.DataFrame:
    """Per-station: regularise to `freq`, flag stuck sensors (→ NaN), interpolate gaps <= max_gap."""
    out = []
    for sid, g in df.groupby("station_id", sort=False):
        g = g.set_index("timestamp").sort_index()
        static = g.iloc[0]
        g = g[~g.index.duplicated()].asfreq(freq)
        for c in value_cols:
            if c not in g:
                continue
            stuck = flag_stuck(g[c], stuck_window)
            g[f"{c}_stuck"] = stuck
            g.loc[stuck, c] = np.nan
            g[c], g[f"{c}_interp"] = interpolate_short_gaps(g[c], max_gap)
        for k in ("station_id", "name", "source", "lat", "lon"):
            if k in static.index:
                g[k] = static[k]
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True) if out else df


# ------------------------------------------------------------------ normalisation
def assign_station_ids(readings: list[RawReading]) -> list[RawReading]:
    for r in readings:
        if r.station_id is None:
            meta = match_station(r.station_name, r.lat, r.lon)
            r.station_id = meta.station_id if meta else slug_station_id(r.station_name)
        meta = BY_ID.get(r.station_id)
        if meta and (r.lat is None or r.lon is None):
            r.lat, r.lon = meta.lat, meta.lon
    return readings


def build_snapshots(readings: list[RawReading]) -> list[StationSnapshot]:
    """Latest state per canonical station (dedup across KSPCB + CPCB).

    * concentration → CPCB breakpoints → sub-indices → AQI
    * naqi_subindex → AQI = max sub-index (>=3 pollutants incl. PM); NO breakpoint conversion.
    When both sources report a station, the most recent timestamp wins (CPCB hourly vs KSPCB monthly PDFs).
    CPCB coordinates override registry/KSPCB ones.
    """
    readings = assign_station_ids(readings)
    groups: dict[tuple[str, str], list[RawReading]] = defaultdict(list)
    for r in readings:
        groups[(r.station_id, r.source)].append(r)
    per_station: dict[str, StationSnapshot] = {}
    coords: dict[str, tuple[float, float]] = {}
    for (sid, source), rs in groups.items():
        latest_ts = max(r.timestamp for r in rs)
        latest = [r for r in rs if r.timestamp == latest_ts and r.value is not None]
        if not latest:
            continue
        vtype = latest[0].value_type
        assert all(r.value_type == vtype for r in latest), "mixed value_type within one source/station"
        if source == "CPCB" and latest[0].lat is not None:
            coords[sid] = (latest[0].lat, latest[0].lon)
        if vtype == naqi.NAQI_SUBINDEX:
            subs = {r.pollutant: float(r.value) for r in latest if r.pollutant in naqi.BREAKPOINTS}
            aqi = naqi.aqi_from_subindices(subs)
            conc = {p: round(naqi.concentration_from_sub_index(p, v), 2) for p, v in subs.items()}
        else:
            conc = {r.pollutant: float(r.value) for r in latest if r.pollutant in naqi.BREAKPOINTS}
            aqi, subs = naqi.aqi_from_concentrations(conc)
            subs = {k: round(v, 1) for k, v in subs.items()}
        meta = BY_ID.get(sid)
        snap = StationSnapshot(
            station_id=sid, name=meta.name if meta else latest[0].station_name, source=source,
            lat=latest[0].lat if latest[0].lat is not None else (meta.lat if meta else 0.0),
            lon=latest[0].lon if latest[0].lon is not None else (meta.lon if meta else 0.0),
            timestamp=latest_ts, aqi=aqi, sub_indices=subs, concentrations=conc, value_type=vtype,
            zone=meta.zone if meta else "",
        )
        cur = per_station.get(sid)
        if cur is None or snap.timestamp > cur.timestamp:
            per_station[sid] = snap
    for sid, (la, lo) in coords.items():
        per_station[sid].lat, per_station[sid].lon = la, lo
    return sorted(per_station.values(), key=lambda s: s.station_id)


def synthetic_snapshots(now: datetime, seed: int = 42) -> list[StationSnapshot]:
    """Deterministic nowcast at every registry station (clearly tagged SYNTHETIC)."""
    sites = registry_sites()
    ts = pd.DatetimeIndex([pd.Timestamp(now).floor("h")])
    f = BengaluruDispersionSimulator(seed).field(sites.lat.to_numpy(), sites.lon.to_numpy(), ts)
    out = []
    for j, row in enumerate(sites.itertuples(index=False)):
        conc = {"pm25": round(float(f["pm25"][0, j]), 1), "pm10": round(float(f["pm10"][0, j]), 1), "no2": round(float(f["no2"][0, j]), 1)}
        aqi, subs = naqi.aqi_from_concentrations(conc)
        out.append(StationSnapshot(row.station_id, row.name, "SYNTHETIC", row.lat, row.lon, ts[0].to_pydatetime(), aqi,
                                   {k: round(v, 1) for k, v in subs.items()}, conc, naqi.CONCENTRATION, BY_ID[row.station_id].zone))
    return out


# ------------------------------------------------------------------ orchestration
@dataclass
class IngestionResult:
    snapshots: list[StationSnapshot]            # latest per station, any age (for /stations)
    live_snapshots: list[StationSnapshot]       # used to drive inference (fresh or synthetic nowcast)
    weather: list[WeatherPoint]
    statuses: dict[str, FetchStatus]
    freshness: str                               # live | stale | fallback
    ran_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    elapsed_s: float = 0.0


async def _kspcb_cached_or_fetch(live: bool) -> tuple[list[RawReading], FetchStatus]:
    if KSPCB_CACHE.exists() and (time.time() - KSPCB_CACHE.stat().st_mtime) < KSPCB_REFRESH.total_seconds():
        rs = kspcb_cache()
        return rs, FetchStatus("KSPCB", ok=bool(rs), n_records=len(rs), mode="cache", detail={"note": "monthly report cached < 24 h"})
    if not live:
        rs = kspcb_cache()
        return rs, FetchStatus("KSPCB", ok=False, n_records=len(rs), mode="disabled" if not rs else "cache")
    return await fetch_kspcb()


async def run_ingestion_cycle(live: bool | None = None, persist: bool = True, now: datetime | None = None) -> IngestionResult:
    t0 = time.perf_counter()
    s = get_settings()
    live = s.enable_live_fetch if live is None else live
    now = now or datetime.now(timezone.utc)
    statuses: dict[str, FetchStatus] = {}
    if live:
        (cpcb, st_c), (ksp, st_k), (wx, st_w) = await asyncio.gather(
            fetch_cpcb_karnataka(), _kspcb_cached_or_fetch(True), fetch_weather())
    else:
        from .cpcb_fetcher import load_cache as cpcb_cache
        cpcb = cpcb_cache()
        st_c = FetchStatus("CPCB", ok=False, n_records=len(cpcb), mode="disabled")
        ksp, st_k = await _kspcb_cached_or_fetch(False)
        wx, st_w = climatology(now), FetchStatus("OPEN_METEO", ok=False, mode="disabled")
    statuses.update({"CPCB": st_c, "KSPCB": st_k, "OPEN_METEO": st_w})

    readings = assign_station_ids(cpcb + ksp)
    snapshots = build_snapshots(readings)
    fresh = [sn for sn in snapshots if sn.source == "CPCB" and sn.aqi is not None and now - sn.timestamp <= LIVE_MAX_AGE]
    if len(fresh) >= 3:
        freshness, live_snaps = "live", fresh
    else:
        recent_cpcb = [sn for sn in snapshots if sn.source == "CPCB" and sn.aqi is not None and now - sn.timestamp <= timedelta(hours=24)]
        if len(recent_cpcb) >= 3:
            freshness, live_snaps = "stale", recent_cpcb
        else:
            freshness, live_snaps = "fallback", synthetic_snapshots(now)

    if persist:
        try:
            await init_db()
            async with session_factory()() as sess:
                stuck: set[tuple[str, str]] = set()
                for sn in snapshots:
                    for pol in sn.sub_indices:
                        vals = await recent_values(sess, sn.station_id, pol, 4)
                        if len(vals) == 4 and None not in vals and len(set(vals)) == 1:
                            stuck.add((sn.station_id, pol))
                            sn.stuck_pollutants.append(pol)
                await persist_readings(sess, readings, stuck)
        except Exception as exc:  # noqa: BLE001
            log.error("persisting readings failed: %s", exc)
            statuses["DB"] = FetchStatus("DB", ok=False, mode="error", error=str(exc)[:300])

    res = IngestionResult(snapshots, live_snaps, wx, statuses, freshness, ran_at=now, elapsed_s=round(time.perf_counter() - t0, 3))
    await get_cache().set("latest_snapshot", json.loads(json.dumps({
        "ran_at": now.isoformat(), "freshness": freshness, "stations": [sn.to_json() for sn in snapshots]}, default=str)), ttl=3600)
    return res
