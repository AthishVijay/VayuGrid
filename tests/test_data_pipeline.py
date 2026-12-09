"""Gate 1 — NAQI breakpoints, no double conversion, stuck sensors, KSPCB timeout fallback, DB persistence."""
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd
import pytest

from data_pipeline import naqi
from data_pipeline.cpcb_fetcher import parse_records
from data_pipeline.etl import build_snapshots, clean_timeseries, flag_stuck, interpolate_short_gaps, run_ingestion_cycle
from data_pipeline.kspcb_fetcher import fetch_kspcb, find_caaqms_pdf_links, parse_station_page_text
from data_pipeline.schemas import RawReading

NOW = datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------- NAQI breakpoints
@pytest.mark.parametrize("pol,conc,expected", [
    ("pm25", 31, 51), ("pm25", 60, 100), ("pm25", 45, 75),          # worked example printed in the KSPCB report
    ("pm25", 0, 0), ("pm25", 30, 50), ("pm25", 90, 200), ("pm25", 250, 400),
    ("pm10", 50, 50), ("pm10", 100, 100), ("pm10", 250, 200), ("pm10", 350, 300), ("pm10", 430, 400),
    ("no2", 40, 50), ("no2", 180, 200), ("o3", 168, 200), ("co", 1.0, 50), ("co", 10, 200), ("so2", 380, 200),
    ("nh3", 400, 100),
])
def test_breakpoints(pol, conc, expected):
    assert round(naqi.sub_index(pol, conc)) == expected


def test_breakpoint_monotonic_and_capped():
    for pol in naqi.BREAKPOINTS:
        top = naqi.BREAKPOINTS[pol][-1][1]
        xs = np.linspace(0, top * 1.2, 400)
        ys = [naqi.sub_index(pol, x) for x in xs]
        assert all(b >= a - 1e-9 for a, b in zip(ys, ys[1:])), pol
        assert max(ys) == 500


def test_kspcb_report_row_matches_printed_aqi():
    # City Railway Station 01-09-2026 from the live Sept-2026 KSPCB PDF: PM10 91.7, SO2 7.1, NO2 22.9, CO 1.13 → AQI 92
    aqi, subs = naqi.aqi_from_concentrations({"pm10": 91.7, "so2": 7.1, "no2": 22.9, "co": 1.13})
    assert aqi == 92 and max(subs, key=subs.get) == "pm10"


def test_composite_requires_three_pollutants_with_pm():
    assert naqi.aqi_from_subindices({"pm25": 120, "no2": 40}) is None            # only 2
    assert naqi.aqi_from_subindices({"no2": 40, "so2": 10, "co": 60}) is None      # no PM
    assert naqi.aqi_from_subindices({"pm10": 88, "no2": 40, "co": 160}) == 160


def test_bands_and_colors():
    assert [b.color for b in naqi.BANDS] == ["#00B050", "#92D050", "#FFFF00", "#FF9900", "#FF0000", "#800000"]
    assert naqi.band_for(50).name == "Good" and naqi.band_for(51).name == "Satisfactory"
    assert naqi.band_for(201).name == "Poor" and naqi.band_for(450).name == "Severe"


# ---------------------------------------------------------------- data.gov.in: zero double conversion
DATAGOV_RECORDS = [
    {"country": "India", "state": "Karnataka", "city": "Bengaluru", "station": "Silk Board, Bengaluru - KSPCB",
     "last_update": "04-12-2026 15:00:00", "latitude": "12.917348", "longitude": "77.622813",
     "pollutant_id": p, "min_value": str(mn), "max_value": str(mx), "avg_value": str(av)}
    for p, mn, mx, av in [("PM2.5", 60, 140, 118), ("PM10", 70, 130, 98), ("NO2", 20, 60, 41), ("CO", 10, 50, 32), ("OZONE", 5, 30, 12)]
] + [{"country": "India", "state": "Karnataka", "city": "Mysuru", "station": "Hebbal Industrial Area, Mysuru - KSPCB",
      "last_update": "04-12-2026 15:00:00", "latitude": "12.35", "longitude": "76.61", "pollutant_id": "PM10",
      "min_value": "30", "max_value": "80", "avg_value": "55"}]


def test_datagov_records_tagged_subindex():
    rs = parse_records(DATAGOV_RECORDS)
    assert rs and all(r.value_type == "naqi_subindex" and r.unit == "index" and r.source == "CPCB" for r in rs)
    assert {r.station_id for r in rs} == {"blr_silk_board"}          # Mysuru filtered, name matched
    assert {r.pollutant for r in rs} == {"pm25", "pm10", "no2", "co", "o3"}


def test_no_double_conversion_on_datagov(monkeypatch):
    calls = []
    real = naqi.sub_index
    monkeypatch.setattr(naqi, "sub_index", lambda *a, **k: calls.append(a) or real(*a, **k))
    snap = build_snapshots(parse_records(DATAGOV_RECORDS))[0]
    assert calls == [], "concentration breakpoints must never run on data.gov.in sub-indices"
    assert snap.value_type == "naqi_subindex"
    assert snap.aqi == 118                     # max sub-index, NOT sub_index('pm25', 118) == 290
    assert snap.sub_indices["pm25"] == 118
    assert snap.aqi != round(real("pm25", 118))


def test_concentration_records_are_converted():
    ts = NOW
    rs = [RawReading("KSPCB", "H.S.R Layout, Near Central Silkboard", p, v, "concentration", ts, unit="ug/m3", period="24h")
          for p, v in [("pm25", 65.7), ("pm10", 164.3), ("no2", 13.6)]]
    snap = build_snapshots(rs)[0]
    assert snap.station_id == "blr_silk_board" and snap.value_type == "concentration"
    assert snap.aqi == round(naqi.sub_index("pm10", 164.3)) == 143   # matches KSPCB printed AQI (143) for 01-09-2026


def test_dedup_kspcb_and_cpcb_same_station():
    old = NOW - timedelta(days=70)
    ksp = [RawReading("KSPCB", "H.S.R Layout, Near Central Silkboard", p, v, "concentration", old) for p, v in [("pm25", 40), ("pm10", 90), ("no2", 20)]]
    snaps = build_snapshots(parse_records(DATAGOV_RECORDS) + ksp)
    assert len(snaps) == 1 and snaps[0].source == "CPCB"                 # newest wins
    assert snaps[0].lat == pytest.approx(12.917348)                      # CPCB coordinates override


# ---------------------------------------------------------------- cleaning
def test_stuck_sensor_detection():
    s = pd.Series([10.0, 11.0, 42.0, 42.0, 42.0, 42.0, 13.0, 50.0, 50.0, 50.0, 14.0])
    f = flag_stuck(s, window=4)
    assert f.tolist() == [False, False, True, True, True, True, False, False, False, False, False]


def test_interpolate_only_short_gaps():
    s = pd.Series([1.0, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, 8.0])
    filled, mask = interpolate_short_gaps(s, max_gap=2)
    assert filled[1] == pytest.approx(2.0) and filled[2] == pytest.approx(3.0)
    assert filled[4:7].isna().all() and mask.sum() == 2


def test_clean_timeseries_end_to_end():
    ts = pd.date_range("2026-12-01", periods=12, freq="1h", tz="UTC")
    pm = [30, 31, np.nan, 33, 70, 70, 70, 70, 35, 36, 37, 38]
    df = pd.DataFrame({"timestamp": ts, "station_id": "x", "name": "x", "source": "SYNTHETIC", "lat": 13.0, "lon": 77.6,
                       "pm25": pm, "pm10": np.arange(12) * 2.0 + 50, "no2": np.arange(12) + 10.0})
    out = clean_timeseries(df)
    assert out["pm25_interp"].sum() == 1 and out.loc[2, "pm25"] == pytest.approx(32.0)
    assert out["pm25_stuck"].sum() == 4 and out.loc[4:7, "pm25"].isna().all()


# ---------------------------------------------------------------- KSPCB parsing + timeout fallback
KSPCB_PAGE_TEXT = """KSPCB
H.S.R Layout, Near Central Silkboard - September 2026
Date PM10
µg/m³
PM2.5
µg/m³
NO2
µg/m³
CO
mg/m³
AQI
01-09-2026 164.3 65.7 13.6 0.98 143
02-09-2026 120.0 - 15.0 0.90 113
03-09-2026 99.0 40.0 12.0
Minimum 99.0 40.0 12.0 0.9 *
"""


def test_parse_kspcb_station_page():
    station, rows = parse_station_page_text(KSPCB_PAGE_TEXT)
    assert station == "H.S.R Layout, Near Central Silkboard"
    assert len(rows) == 2                                   # misaligned 03-09 row skipped
    assert rows[0] == {"date": "01-09-2026", "pm10": 164.3, "pm25": 65.7, "no2": 13.6, "co": 0.98, "aqi": 143.0}
    assert rows[1]["pm25"] is None


def test_find_caaqms_links_newest_first():
    html = """<a href="/sites/default/files/inline-files/July%202026%20AQI.pdf">PDF Air Quality Index of CAAQM Stations monitored in Bengaluru city - july - 2026</a>
    <a href="/sites/default/files/inline-files/1.%20September%202026%20AQI.pdf">PDF Air Quality Index of CAAQM Stations monitored in Bengaluru city - September - 2026</a>
    <a href="/x.pdf">PDF Air Quality Index (AQI) of Manual Ambient Air Quality Monitoring Stations - September 2026</a>"""
    links = find_caaqms_pdf_links(html)
    assert [(l.month, l.year) for l in links] == [(9, 2026), (7, 2026)]
    assert links[0].url.startswith("https://kspcb.karnataka.gov.in/sites/default/files/")


async def test_kspcb_timeout_falls_back_gracefully(tmp_path, monkeypatch):
    from data_pipeline import kspcb_fetcher
    monkeypatch.setattr(kspcb_fetcher, "CACHE_FILE", tmp_path / "kspcb_latest.json")

    def boom(request):
        raise httpx.ReadTimeout("simulated KSPCB timeout", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as client:
        readings, status = await fetch_kspcb(client=client, retries=2, timeout=0.5)
    assert readings == [] and status.ok is False and status.mode == "fallback"
    assert "ReadTimeout" in status.error or "timeout" in status.error.lower()


async def test_kspcb_timeout_serves_cache(tmp_path, monkeypatch):
    import json
    from data_pipeline import kspcb_fetcher
    cache = tmp_path / "kspcb_latest.json"
    r = RawReading("KSPCB", "NIMHANS", "pm10", 48.0, "concentration", NOW, station_id="blr_nimhans")
    cache.write_text(json.dumps({"reports": ["x"], "readings": [r.to_json()]}))
    monkeypatch.setattr(kspcb_fetcher, "CACHE_FILE", cache)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectTimeout("t", request=req)))) as c:
        readings, status = await fetch_kspcb(client=c, retries=1, timeout=0.2)
    assert status.mode == "cache" and len(readings) == 1 and readings[0].value_type == "concentration"


# ---------------------------------------------------------------- DB persistence
async def test_db_persistence_roundtrip(tmp_path):
    from sqlalchemy import func, select
    from data_pipeline.db import init_db, persist_readings, session_factory
    from data_pipeline.models import AQIReading, Station
    url = f"sqlite+aiosqlite:///{tmp_path / 'pipe.sqlite3'}"
    await init_db(url)
    rs = parse_records(DATAGOV_RECORDS)
    async with session_factory(url)() as s:
        n = await persist_readings(s, rs)
        await persist_readings(s, rs)                         # idempotent
        assert n == 5
        cnt = (await s.execute(select(func.count()).select_from(AQIReading))).scalar_one()
        assert cnt == 5
        vt = {v for (v,) in (await s.execute(select(AQIReading.value_type))).all()}
        assert vt == {"naqi_subindex"}
        assert (await s.execute(select(func.count()).select_from(Station))).scalar_one() >= 16


async def test_offline_ingestion_cycle_uses_flagged_fallback(tmp_path, monkeypatch):
    from data_pipeline import cpcb_fetcher, etl, kspcb_fetcher
    monkeypatch.setattr(cpcb_fetcher, "CACHE_FILE", tmp_path / "none.json")
    monkeypatch.setattr(kspcb_fetcher, "CACHE_FILE", tmp_path / "none2.json")
    monkeypatch.setattr(etl, "KSPCB_CACHE", tmp_path / "none2.json")
    res = await run_ingestion_cycle(live=False, persist=False, now=NOW)
    assert res.freshness == "fallback"
    assert len(res.live_snapshots) >= 10 and all(s.source == "SYNTHETIC" and s.aqi for s in res.live_snapshots)


# ---------------------------------------------------------------- US AQI switch + CPCB sample-key fetch
@pytest.mark.parametrize("pm25,pm10,expected", [
    (9.0, None, 50), (35.4, None, 100), (30, None, 90), (60, None, 154), (None, 154, 100), (12.0, 200, 123),
])
def test_us_aqi_epa_2024_breakpoints(pm25, pm10, expected):
    assert naqi.us_aqi(pm25, pm10) == expected


def test_us_aqi_needs_particulates():
    assert naqi.us_aqi(None, None, 40.0) is None


def test_cpcb_dedupe_keeps_latest_per_station_pollutant():
    from data_pipeline.cpcb_fetcher import _dedupe
    recs = [{"station": "BTM Layout, Bengaluru - CPCB", "pollutant_id": "PM2.5", "avg_value": "50", "last_update": "04-12-2026 22:00:00"},
            {"station": "BTM Layout, Bengaluru - CPCB", "pollutant_id": "PM2.5", "avg_value": "55", "last_update": "04-12-2026 23:00:00"},
            {"station": "BTM Layout, Bengaluru - CPCB", "pollutant_id": "PM2.5", "avg_value": "55", "last_update": "04-12-2026 23:00:00"},
            {"station": "BTM Layout, Bengaluru - CPCB", "pollutant_id": "PM10", "avg_value": "61", "last_update": "04-12-2026 23:00:00"}]
    out = _dedupe(recs)
    assert len(out) == 2 and {r["avg_value"] for r in out} == {"55", "61"}


def test_cpcb_station_names_match_registry():
    from data_pipeline.stations import match_station
    names = {"Peenya, Bengaluru - CPCB": "blr_peenya", "BTM Layout, Bengaluru - CPCB": "blr_btm",
             "BWSSB Kadabesanahalli, Bengaluru - CPCB": "blr_kadabesanahalli", "Shivapura_Peenya, Bengaluru - KSPCB": "blr_peenya_nttf"}
    for raw, sid in names.items():
        assert match_station(raw).station_id == sid


def test_user_agent_avoids_data_gov_in_block():
    from data_pipeline.http_utils import USER_AGENT
    assert "httpx" not in USER_AGENT.lower()


@pytest.mark.network
async def test_live_cpcb_sample_key():
    from data_pipeline.cpcb_fetcher import fetch_cpcb_karnataka
    rs, st = await fetch_cpcb_karnataka(timeout=15)
    assert st.ok and st.mode == "live" and st.detail["stations"] >= 3


@pytest.mark.network
async def test_live_open_meteo():
    from data_pipeline.weather_fetcher import fetch_weather
    pts, st = await fetch_weather(timeout=15)
    assert len(pts) == 9 and all(0 <= p.wind_from_deg <= 360 for p in pts)
