"""Gate 4 — FastAPI endpoints: 200 OK, schema compliance, valid GeoJSON geometry."""
import json

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.schemas import (BenchmarksResponse, ExplainResponse, HealthResponse, PointResponse, RefreshResponse, SegmentCollection, StationOut,
                             WindCollection)

DEV_POINT = (12.975, 77.595)          # inside dev graph
OUTSIDE_POINT = (12.917, 77.623)      # Silk Board — outside dev bbox


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:        # runs lifespan (graph + checkpoint load, offline first cycle)
        yield c


def _valid_lonlat(lon, lat):
    return 77.0 < lon < 78.5 and 12.0 < lat < 14.0


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    h = HealthResponse.model_validate(r.json())
    assert h.status == "ok" and h.num_nodes > 0 and h.num_segments > 0
    assert h.model_mode in ("gnn", "idw_fallback") and h.checkpoint_loaded == (h.model_mode == "gnn")
    assert h.data_freshness in ("live", "stale", "fallback") and h.active_station_count > 0
    assert h.last_rebuild is not None


def test_geojson(client):
    r = client.get("/api/v1/aqi/geojson")
    assert r.status_code == 200
    data = r.json()
    fc = SegmentCollection.model_validate(data)
    assert len(fc.features) == fc.metadata.num_segments > 0
    allowed = {"#00B050", "#92D050", "#FFFF00", "#FF9900", "#FF0000", "#800000"}
    for f in fc.features[::50]:
        assert f.geometry.type == "LineString" and len(f.geometry.coordinates) >= 2
        assert all(len(c) == 2 and _valid_lonlat(*c) for c in f.geometry.coordinates)
        p = f.properties
        assert p.aqi >= 0 and p.pm25 >= 0 and p.color in allowed and 0 <= p.confidence <= 1
        assert p.us_aqi is not None and 0 <= p.us_aqi <= 500
        assert all(getattr(p, f"us_aqi_h{h}") is not None for h in fc.metadata.horizons if h)


def test_point_inside_graph(client):
    r = client.get("/api/v1/aqi/point", params={"lat": DEV_POINT[0], "lon": DEV_POINT[1]})
    assert r.status_code == 200
    p = PointResponse.model_validate(r.json())
    assert p.within_graph and p.segment_id is not None and p.aqi >= 0
    assert p.nearest_station is not None and p.nearest_station.distance_km >= 0
    assert p.advisory and p.naqi_band in {"Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"}


def test_point_outside_graph_falls_back(client):
    r = client.get("/api/v1/aqi/point", params={"lat": OUTSIDE_POINT[0], "lon": OUTSIDE_POINT[1]})
    assert r.status_code == 200
    p = PointResponse.model_validate(r.json())
    assert not p.within_graph and p.aqi > 0 and p.confidence <= 0.6


def test_point_validation(client):
    assert client.get("/api/v1/aqi/point", params={"lat": 40.0, "lon": 77.6}).status_code == 422
    assert client.get("/api/v1/aqi/point", params={"lat": 12.9}).status_code == 422


def test_stations(client):
    r = client.get("/api/v1/stations")
    assert r.status_code == 200
    rows = [StationOut.model_validate(s) for s in r.json()]
    assert len(rows) >= 10
    assert all(_valid_lonlat(s.lon, s.lat) for s in rows)
    assert {s.source for s in rows} <= {"KSPCB", "CPCB", "ESTIMATED", "SYNTHETIC", "OFFLINE"}
    ids = {s.station_id for s in rows}
    assert {"blr_peenya", "blr_btm", "blr_kadabesanahalli"} <= ids      # all three CPCB-operated sites listed
    for s in rows:
        if s.source == "OFFLINE":
            assert s.aqi is None and s.naqi_band is None
        if s.aqi is not None and s.pm25 is not None:
            assert s.us_aqi is not None
        if s.predicted_aqi is not None:
            assert s.predicted_us_aqi is not None
        if s.source == "CPCB":
            assert s.value_type == "naqi_subindex"
        if s.source == "KSPCB":
            assert s.value_type == "concentration"
        if s.predicted_aqi is not None and s.aqi is not None:
            assert s.delta == s.predicted_aqi - s.aqi


def test_wind(client):
    r = client.get("/api/v1/wind/geojson")
    assert r.status_code == 200
    w = WindCollection.model_validate(r.json())
    assert len(w.features) >= 9
    for f in w.features:
        assert f.geometry.type == "Point" and _valid_lonlat(*f.geometry.coordinates)
        assert 0 <= f.properties.from_deg < 360 and f.properties.speed_ms >= 0


def test_benchmarks(client):
    r = client.get("/api/v1/benchmarks")
    assert r.status_code == 200
    b = BenchmarksResponse.model_validate(r.json())
    assert b.num_folds > 0 and len(b.baseline_comparison) >= 1
    assert any("ours" in row.id for row in b.baseline_comparison)


def test_refresh_rate_limited(client):
    r1 = client.post("/api/v1/refresh")
    assert r1.status_code == 200
    RefreshResponse.model_validate(r1.json())
    r2 = client.post("/api/v1/refresh")
    assert r2.status_code == 429 and int(r2.headers["Retry-After"]) > 0


def test_cors_header(client):
    r = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_openapi(client):
    spec = client.get("/openapi.json").json()
    for path in ("/api/v1/aqi/geojson", "/api/v1/aqi/point", "/api/v1/stations", "/api/v1/wind/geojson",
                 "/api/v1/benchmarks", "/api/v1/refresh", "/health"):
        assert path in spec["paths"]


def test_trajectory(client):
    sid = client.get("/api/v1/stations").json()[0]["station_id"]
    r = client.get("/api/v1/aqi/trajectory", params={"station_id": sid})
    assert r.status_code == 200
    d = r.json()
    assert d["horizons"] == [0, 1, 3, 6, 12, 24]
    assert len(d["series"]) == 6 and d["series"][0]["label"] == "Now"


def test_point_has_forecast(client):
    d = client.get("/api/v1/aqi/point", params={"lat": 12.9716, "lon": 77.5946}).json()
    assert [f["horizon_h"] for f in d["forecast"]] == [0, 1, 3, 6, 12, 24]
    assert all(f["aqi"] >= 0 for f in d["forecast"])


def test_point_has_idw_baseline_and_drivers(client):
    r = client.get("/api/v1/aqi/point", params={"lat": DEV_POINT[0], "lon": DEV_POINT[1]})
    p = PointResponse.model_validate(r.json())
    assert p.idw_baseline_aqi is not None and p.idw_baseline_aqi >= 0
    kinds = {d.kind for d in p.drivers}
    assert {"station", "confidence"} <= kinds
    assert p.road_class and p.dominant_pollutant in ("pm25", "pm10", "no2")
    assert p.summary.startswith(f"Predicted AQI {p.aqi}")
    out = PointResponse.model_validate(client.get("/api/v1/aqi/point", params={"lat": OUTSIDE_POINT[0], "lon": OUTSIDE_POINT[1]}).json())
    assert not out.within_graph and out.aqi == out.idw_baseline_aqi and out.road_class is None


def test_explain_rules_without_key(client, monkeypatch):
    from backend import main
    monkeypatch.setattr(main.get_settings(), "gemini_api_key", "")
    r = client.get("/api/v1/aqi/explain", params={"lat": DEV_POINT[0], "lon": DEV_POINT[1]})
    assert r.status_code == 200
    e = ExplainResponse.model_validate(r.json())
    assert e.provider == "rules" and e.text.startswith(f"Predicted AQI {e.aqi}") and e.drivers
    assert client.get("/health").json()["explainer"] == "rules"


def test_explain_gemini_failure_falls_back(client, monkeypatch):
    import httpx

    from backend import explain, main
    monkeypatch.setattr(main.get_settings(), "gemini_api_key", "test-key")
    explain._cache.clear()

    async def boom(*a, **k):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(httpx.AsyncClient, "post", boom)
    e = ExplainResponse.model_validate(client.get("/api/v1/aqi/explain", params={"lat": DEV_POINT[0], "lon": DEV_POINT[1]}).json())
    assert e.provider == "rules" and e.text


def test_explain_gemini_success_uses_facts(client, monkeypatch):
    import httpx

    from backend import explain, main
    monkeypatch.setattr(main.get_settings(), "gemini_api_key", "test-key")
    explain._cache.clear()
    seen = {}

    async def fake_post(self, url, json=None, headers=None):
        seen["prompt"], seen["headers"], seen["url"] = json["contents"][0]["parts"][0]["text"], headers, url
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Air is moderate here."}]}}]},
                              request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    e = ExplainResponse.model_validate(client.get("/api/v1/aqi/explain", params={"lat": DEV_POINT[0], "lon": DEV_POINT[1]}).json())
    assert e.provider == "gemini" and e.text == "Air is moderate here."
    assert "ONLY the facts" in seen["prompt"] and f"Predicted AQI: {e.aqi}" in seen["prompt"]
    assert seen["headers"]["x-goog-api-key"] == "test-key" and "test-key" not in seen["url"]   # key in header, never the URL


def test_explain_drivers_wind_direction():
    from backend.explain import build_drivers
    base = {"lat": 12.97, "lon": 77.60, "aqi": 120, "naqi_band": "Moderate", "confidence": 0.8, "within_graph": True,
            "model_mode": "gnn", "idw_baseline_aqi": 100, "dominant_pollutant": "pm25", "dominant_sub_index": 120.0,
            "nearest_station": {"name": "S", "source": "KSPCB", "aqi": 110, "distance_km": 2.0, "lat": 12.95, "lon": 77.60}}
    down = build_drivers({**base, "wind_speed_ms": 3.0, "wind_from_deg": 180.0})[0]   # from S, blowing north → point is downwind
    assert any("downwind of S" in d["detail"] for d in down)
    up = build_drivers({**base, "wind_speed_ms": 3.0, "wind_from_deg": 0.0})[0]
    assert any("upwind of S" in d["detail"] for d in up)
    calm = build_drivers({**base, "wind_speed_ms": 0.4, "wind_from_deg": 0.0})[0]
    assert any(d["label"] == "Calm wind" for d in calm)
    gnn = next(d for d in down if d["kind"] == "model")
    assert "20 AQI higher" in gnn["detail"]
