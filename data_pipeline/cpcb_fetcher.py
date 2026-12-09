"""CPCB / KSPCB CAAQMS real-time feed via data.gov.in.

Resource 3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69 returns, per station × pollutant, the
**NAQI sub-index** min/max/avg over the last 24 h (no composite AQI, no µg/m³).
Every record is therefore tagged value_type="naqi_subindex" — never run concentration
breakpoints on it.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from .http_utils import FetchError, get_with_retries
from .naqi import NAQI_SUBINDEX, canonical_pollutant
from .schemas import FetchStatus, RawReading
from .settings import CACHE_DIR, get_settings
from .stations import match_station

log = logging.getLogger(__name__)
RESOURCE_ID = "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
API_URL = f"https://api.data.gov.in/resource/{RESOURCE_ID}"
# Public sample key published on data.gov.in (heavily rate-limited; set DATA_GOV_IN_API_KEY).
PUBLIC_SAMPLE_KEY = "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b"
CACHE_FILE = CACHE_DIR / "cpcb_latest.json"
IST = timezone(timedelta(hours=5, minutes=30))
BENGALURU_CITY_KEYS = ("bengaluru", "bangalore")


def _num(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if s in ("", "NA", "na", "None", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_ts(s: str | None) -> datetime:
    for fmt in ("%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M"):
        try:
            return datetime.strptime(str(s).strip(), fmt).replace(tzinfo=IST).astimezone(timezone.utc)
        except (ValueError, TypeError):
            continue
    return datetime.now(timezone.utc)


def parse_records(records: list[dict[str, Any]], bengaluru_only: bool = True) -> list[RawReading]:
    """Convert data.gov.in JSON records to RawReading(value_type='naqi_subindex')."""
    out: list[RawReading] = []
    for r in records:
        city = str(r.get("city", ""))
        if bengaluru_only and not any(k in city.lower() for k in BENGALURU_CITY_KEYS):
            continue
        pol = canonical_pollutant(str(r.get("pollutant_id", "")))
        if pol is None:
            continue
        # Field names changed over time: avg_value / pollutant_avg
        avg = _num(r.get("avg_value", r.get("pollutant_avg")))
        lat, lon = _num(r.get("latitude")), _num(r.get("longitude"))
        name = str(r.get("station", "")).strip()
        meta = match_station(name, lat, lon)
        out.append(RawReading(
            source="CPCB", station_name=name, station_id=meta.station_id if meta else None,
            pollutant=pol, value=avg, value_type=NAQI_SUBINDEX, unit="index",
            min_value=_num(r.get("min_value", r.get("pollutant_min"))),
            max_value=_num(r.get("max_value", r.get("pollutant_max"))),
            timestamp=_parse_ts(r.get("last_update")), lat=lat, lon=lon, period="24h-rolling",
            city=city or "Bengaluru", state=str(r.get("state", "Karnataka")),
        ))
    return out


def _save_cache(readings: list[RawReading]) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps([r.to_json() for r in readings]))


def load_cache() -> list[RawReading]:
    if not CACHE_FILE.exists():
        return []
    try:
        return [RawReading.from_json(d) for d in json.loads(CACHE_FILE.read_text())]
    except Exception:  # noqa: BLE001
        return []


# The shared public sample key returns at most 10 records per request, and its record order is not stable
# between requests, so limit/offset paging repeats some rows and skips others (live check 2026-12-05).
# One query per pollutant, filtered to the city, keeps every page within the cap: ~10 stations each.
FEED_POLLUTANTS = ("PM2.5", "PM10", "NO2", "SO2", "CO", "OZONE", "NH3")
SAMPLE_KEY_PAGE = 10


async def _get_json(params: dict[str, Any], timeout: float, retries: int) -> dict[str, Any]:
    resp = await get_with_retries(API_URL, params=params, timeout=timeout, retries=retries)
    payload = resp.json()
    if payload.get("status") == "error" or "error" in payload:
        raise FetchError(str(payload.get("message") or payload.get("error")))
    return payload


async def _fetch_paged(base: dict[str, Any], page: int, max_pages: int, timeout: float, retries: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(max_pages):
        payload = await _get_json({**base, "limit": page, "offset": i * page}, timeout, retries)
        batch = payload.get("records") or []
        out.extend(batch)
        total = int(payload.get("total") or 0)
        if len(batch) < page or (total and (i + 1) * page >= total):
            break
    return out


def _dedupe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per (station, pollutant): the most recent last_update wins."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for r in records:
        k = (str(r.get("station", "")).strip(), str(r.get("pollutant_id", "")).strip().upper())
        if k not in best or _parse_ts(r.get("last_update")) >= _parse_ts(best[k].get("last_update")):
            best[k] = r
    return list(best.values())


async def fetch_cpcb_karnataka(
    api_key: str | None = None, *, limit: int = 1000, max_pages: int = 10, timeout: float | None = None,
    retries: int = 2, bengaluru_only: bool = True,
) -> tuple[list[RawReading], FetchStatus]:
    """Latest hourly CPCB/KSPCB CAAQMS records for Bengaluru (or all Karnataka). Never raises.

    * own data.gov.in key → large pages (limit/offset).
    * public sample key   → one city-filtered query per pollutant (10-record cap per request).
    """
    s = get_settings()
    key = api_key or s.data_gov_in_api_key or PUBLIC_SAMPLE_KEY
    public = key == PUBLIC_SAMPLE_KEY
    tmo = timeout or min(s.http_timeout_s, 15.0)
    area = {"filters[city]": "Bengaluru"} if bengaluru_only else {"filters[state]": "Karnataka"}
    base = {"api-key": key, "format": "json", **area}
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        if not public:
            try:
                records = await _fetch_paged(base, limit, max_pages, tmo, retries)
            except Exception as exc:  # noqa: BLE001  (fall back to the small-query strategy)
                errors.append(f"bulk: {exc}"[:160])
        if not records:
            for pol in FEED_POLLUTANTS:
                try:
                    records += await _fetch_paged({**base, "filters[pollutant_id]": pol}, SAMPLE_KEY_PAGE, 6, tmo, retries)
                except Exception as exc:  # noqa: BLE001  (one pollutant failing must not drop the others)
                    errors.append(f"{pol}: {exc}"[:160])
        records = _dedupe(records)
        if not records:
            raise FetchError("; ".join(errors) or "no records returned")
        readings = parse_records(records, bengaluru_only=bengaluru_only)
        if readings:
            _save_cache(readings)
        n_st = len({r.station_name for r in readings})
        return readings, FetchStatus("CPCB", ok=True, n_records=len(readings), mode="live",
                                     error=("partial: " + "; ".join(errors))[:300] if errors else None,
                                     detail={"raw_records": len(records), "stations": n_st, "public_key": public})
    except Exception as exc:  # noqa: BLE001  (network / JSON / rate limit)
        log.warning("CPCB data.gov.in fetch failed: %s", exc)
        cached = load_cache()
        return cached, FetchStatus("CPCB", ok=False, n_records=len(cached), mode="cache" if cached else "fallback", error=str(exc)[:300])
