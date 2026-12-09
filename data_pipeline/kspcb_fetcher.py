"""KSPCB connector, built on the live findings in docs/kspcb_discovery.md.

The KSPCB air page (server-rendered Drupal; no XHR / iframes / JSON API) lists monthly
PDF reports. "Air Quality Index of CAAQM Stations monitored in Bengaluru city - <Month> - <YYYY>"
PDFs contain one page per CAAQMS station with daily 24-h average concentrations
(µg/m³, CO mg/m³) → value_type="concentration".
"""
from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from .http_utils import get_with_retries
from .naqi import CONCENTRATION, UNITS
from .schemas import FetchStatus, RawReading
from .settings import CACHE_DIR, get_settings
from .stations import BY_ID, match_station

log = logging.getLogger(__name__)
AIR_PAGE_URL = "https://kspcb.karnataka.gov.in/environmental-monitoring/air"
CACHE_FILE = CACHE_DIR / "kspcb_latest.json"
IST = timezone(timedelta(hours=5, minutes=30))
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
LINK_RE = re.compile(r"CAAQM.*(Bengaluru|Bangalore)", re.I)
MONTH_YEAR_RE = re.compile(r"(january|february|march|april|may|june|july|august|september|october|november|december)\s*[-–]?\s*(20\d{2})", re.I)
TITLE_RE = re.compile(r"^\s*(?P<station>.+?)\s+-\s+(?P<month>[A-Za-z]+)\s*[-]?\s*(?P<year>20\d{2})\s*$", re.M)
ROW_RE = re.compile(r"^\s*(\d{2}-\d{2}-\d{4})\s+(.+?)\s*$", re.M)
HEADER_TOKEN_RE = re.compile(r"\b(PM10|PM\s*2\.5|SO2|NO2|NOx|NO|CO|O3|NH3|Benzene|Toluene|Xylene|Temp|RH|HR|WS|WD|BP|SR|RF|AQI)\b")
HEADER_MAP = {"PM10": "pm10", "PM2.5": "pm25", "SO2": "so2", "NO2": "no2", "CO": "co", "O3": "o3", "NH3": "nh3", "AQI": "aqi"}


@dataclass
class PdfLink:
    text: str
    url: str
    month: int
    year: int


def _drive_direct(url: str) -> str:
    m = re.search(r"drive\.google\.com/file/d/([^/]+)", url)
    return f"https://drive.google.com/uc?export=download&id={m.group(1)}" if m else url


def find_caaqms_pdf_links(html: str, base_url: str = AIR_PAGE_URL) -> list[PdfLink]:
    """Bengaluru CAAQMS monthly report links, newest first (kspcb-hosted before Drive on ties)."""
    soup = BeautifulSoup(html, "html.parser")
    links: list[PdfLink] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        text = " ".join(a.get_text(" ", strip=True).split())
        if not LINK_RE.search(text):
            continue
        my = MONTH_YEAR_RE.search(text)
        if not my:
            continue
        url = urljoin(base_url, a["href"])
        if url in seen:
            continue
        seen.add(url)
        links.append(PdfLink(text, url, MONTHS[my.group(1).lower()], int(my.group(2))))
    links.sort(key=lambda l: (l.year, l.month, "kspcb.karnataka.gov.in" in l.url), reverse=True)
    return links


def _tok(v: str) -> float | None:
    v = v.strip()
    if v in ("-", "*", "NA", "", "--"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def parse_station_page_text(text: str) -> tuple[str, list[dict]] | None:
    """Parse one station page → (station title, [ {date, pm10, pm25, ..., aqi} ])."""
    m = TITLE_RE.search(text)
    if not m or m.group("month").lower() not in MONTHS:
        return None
    station = m.group("station").strip()
    first_row = ROW_RE.search(text, m.end())
    if not first_row:
        return None
    header_text = text[m.end():first_row.start()]
    header = [re.sub(r"\s+", "", h) for h in HEADER_TOKEN_RE.findall(header_text)]
    if not header or header[-1] != "AQI":
        return None
    rows = []
    for rm in ROW_RE.finditer(text, first_row.start()):
        tokens = rm.group(2).split()
        if len(tokens) != len(header):
            continue  # misaligned extraction — skip rather than guess
        rec: dict = {"date": rm.group(1)}
        for name, tok in zip(header, tokens):
            if name in HEADER_MAP:
                rec[HEADER_MAP[name]] = _tok(tok)
        rows.append(rec)
    return station, rows


def parse_kspcb_pdf(pdf_bytes: bytes) -> list[RawReading]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    out: list[RawReading] = []
    for page in reader.pages:
        parsed = parse_station_page_text(page.extract_text() or "")
        if not parsed:
            continue
        station, rows = parsed
        meta = match_station(station)
        for rec in rows:
            day = datetime.strptime(rec["date"], "%d-%m-%Y").replace(tzinfo=IST)
            ts = day.astimezone(timezone.utc)
            for pol in ("pm25", "pm10", "no2", "so2", "co", "o3", "nh3"):
                if rec.get(pol) is None:
                    continue
                out.append(RawReading(
                    source="KSPCB", station_name=station, station_id=meta.station_id if meta else None,
                    pollutant=pol, value=rec[pol], value_type=CONCENTRATION, unit=UNITS[pol],
                    timestamp=ts, lat=meta.lat if meta else None, lon=meta.lon if meta else None,
                    period="24h", reported_aqi=rec.get("aqi"),
                ))
    return out


def load_cache() -> list[RawReading]:
    if not CACHE_FILE.exists():
        return []
    try:
        return [RawReading.from_json(d) for d in json.loads(CACHE_FILE.read_text())["readings"]]
    except Exception:  # noqa: BLE001
        return []


async def fetch_kspcb(
    *, page_url: str = AIR_PAGE_URL, timeout: float | None = None, retries: int = 3,
    client: httpx.AsyncClient | None = None, max_reports: int = 1,
) -> tuple[list[RawReading], FetchStatus]:
    """Fetch & parse the newest Bengaluru CAAQMS report(s). Never raises (graceful degradation)."""
    s = get_settings()
    t = timeout or s.http_timeout_s
    try:
        page = await get_with_retries(page_url, timeout=t, retries=retries, allow_insecure_fallback=True, client=client)
        links = find_caaqms_pdf_links(page.text, str(page.url))
        if not links:
            raise RuntimeError("no CAAQMS Bengaluru PDF links found on KSPCB air page")
        readings: list[RawReading] = []
        used: list[str] = []
        for link in links[: max(1, max_reports)]:
            pdf = await get_with_retries(_drive_direct(link.url), timeout=max(t, 60.0), retries=retries,
                                         allow_insecure_fallback=True, client=client)
            parsed = parse_kspcb_pdf(pdf.content)
            readings.extend(parsed)
            used.append(link.text)
        if not readings:
            raise RuntimeError(f"parsed 0 readings from {used}")
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps({"reports": used, "readings": [r.to_json() for r in readings]}))
        stations = {r.station_id or r.station_name for r in readings}
        return readings, FetchStatus("KSPCB", ok=True, n_records=len(readings), mode="live",
                                     detail={"reports": used, "stations": len(stations)})
    except Exception as exc:  # noqa: BLE001
        log.warning("KSPCB fetch failed (%s); serving cached readings", exc)
        cached = load_cache()
        return cached, FetchStatus("KSPCB", ok=False, n_records=len(cached), mode="cache" if cached else "fallback",
                                   error=f"{type(exc).__name__}: {exc}"[:300])


def known_station_ids() -> list[str]:
    return [sid for sid, m in BY_ID.items() if m.operator == "KSPCB"]


HISTORY_FILE = CACHE_FILE.parent / "kspcb_history.json"


async def fetch_kspcb_history(*, page_url: str = AIR_PAGE_URL, max_reports: int = 60, timeout: float = 90.0,
                              retries: int = 3) -> dict:
    """Download + parse EVERY Bengaluru CAAQMS monthly report linked on the KSPCB air page (real daily
    24-h concentrations). Per-report failures are recorded, not raised. Result cached to kspcb_history.json."""
    page = await get_with_retries(page_url, timeout=timeout, retries=retries, allow_insecure_fallback=True)
    links = find_caaqms_pdf_links(page.text, str(page.url))[:max_reports]
    readings: list[RawReading] = []
    reports: list[dict] = []
    async with httpx.AsyncClient(follow_redirects=True, verify=True) as client:
        for link in links:
            try:
                pdf = await get_with_retries(_drive_direct(link.url), timeout=timeout, retries=retries,
                                             allow_insecure_fallback=True, client=client)
                parsed = parse_kspcb_pdf(pdf.content)
                readings.extend(parsed)
                reports.append({"report": link.text, "url": link.url, "readings": len(parsed)})
            except Exception as exc:  # noqa: BLE001
                reports.append({"report": link.text, "url": link.url, "readings": 0, "error": f"{type(exc).__name__}: {exc}"[:200]})
            log.info("KSPCB history %-40s → %d readings", link.text[:40], reports[-1]["readings"])
    uniq = {(r.station_id or r.station_name, r.pollutant, r.timestamp.isoformat()): r for r in readings}
    out = {"fetched_at": datetime.now(timezone.utc).isoformat(), "reports": reports,
           "readings": [r.to_json() for r in uniq.values()]}
    HISTORY_FILE.write_text(json.dumps(out))
    return out


def load_history() -> list[RawReading]:
    if not HISTORY_FILE.exists():
        return load_cache()
    return [RawReading.from_json(d) for d in json.loads(HISTORY_FILE.read_text())["readings"]]
