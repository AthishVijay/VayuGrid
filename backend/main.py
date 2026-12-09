"""FastAPI real-time hyperlocal AQI inference server.

Run: .venv/bin/uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

import json
import re
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from data_pipeline.settings import REPO_ROOT, get_settings

from .explain import gemini_explain

from .graph_manager import GraphManager
from .schemas import (BenchmarksResponse, ExplainResponse, HealthResponse, PointResponse, RefreshResponse, SegmentCollection, StationOut,
                      WindCollection)

log = logging.getLogger(__name__)
BENCHMARK_JSON = REPO_ROOT / "ml_core" / "benchmarks" / "benchmark_results.json"
TRAFFIC_EXPERIMENT_JSON = REPO_ROOT / "ml_core" / "benchmarks" / "traffic_experiment.json"
LOSO_JSON = REPO_ROOT / "ml_core" / "metrics_loso.json"
TRAIN_LOG = REPO_ROOT / "data" / "cache" / "train_loso.log"
_FOLD_RE = re.compile(r"fold (\d+)/(\d+) (\S+)\s+hourly AQI RMSE=(\S+) \| daily-vs-REAL AQI RMSE=(\S+) R2=(\S+) \(n=(\d+)\)")


def _num(v: str) -> float | None:
    try:
        f = float(v)
    except ValueError:
        return None
    return None if f != f else round(f, 2)


def _ours_progress(bench: dict | None) -> dict | None:
    """Per-station LOSO results of the CURRENT training run, parsed from its log as folds complete.
    Real held-out scores (daily mean vs real KSPCB), shown while the full benchmark is pending."""
    if not TRAIN_LOG.exists():
        return None
    folds = {}
    total = 0
    for line in TRAIN_LOG.read_text(errors="ignore").splitlines():
        m = _FOLD_RE.search(line)
        if m:
            total = int(m.group(2))
            folds[m.group(3)] = {"station": m.group(3), "daily_rmse": _num(m.group(5)), "daily_r2": _num(m.group(6)),
                                 "n_days": int(m.group(7)), "hourly_rmse": _num(m.group(4))}
    if not folds:
        return None
    idw = {}
    for row in (bench or {}).get("models", []):
        if row.get("id") == "idw":
            idw = {f["held_out_station"]: f.get("rmse") for f in row.get("folds", [])}
    rows = list(folds.values())
    for r in rows:
        r["idw_daily_rmse"] = idw.get(r["station"])
    scored = [r["daily_rmse"] for r in rows if r["daily_rmse"] is not None]
    return {"done": len(rows), "total": total, "complete": TRAIN_LOG.exists() and LOSO_JSON.exists()
            and LOSO_JSON.stat().st_mtime > TRAIN_LOG.stat().st_mtime - 5,
            "mean_daily_rmse": round(sum(scored) / len(scored), 2) if scored else None, "folds": rows}
manager = GraphManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    await manager.start()
    app.state.manager = manager
    yield
    await manager.stop()


app = FastAPI(title="Bengaluru Hyperlocal AQI API", version="0.1.0", lifespan=lifespan,
              description="KSPCB + CPCB (data.gov.in) + Open-Meteo → cached 250 m OSM road graph → WindAwareSTGNN.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def _state():
    if manager.state is None:
        raise HTTPException(503, "inference state not ready")
    return manager.state


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> dict:
    return manager.health()


@app.get("/api/v1/aqi/geojson", response_model=SegmentCollection, tags=["inference"],
         response_class=Response, responses={200: {"content": {"application/geo+json": {}}}})
async def aqi_geojson() -> Response:
    """Pre-serialised per cycle (swapped atomically) — served without per-request work."""
    return Response(_state().geojson_bytes, media_type="application/json", headers={"Cache-Control": "max-age=60"})


@app.get("/api/v1/aqi/point", response_model=PointResponse, tags=["inference"])
async def aqi_point(lat: float = Query(..., ge=12.0, le=14.0), lon: float = Query(..., ge=77.0, le=78.5)) -> dict:
    _state()
    return manager.point(lat, lon)


@app.get("/api/v1/aqi/explain", response_model=ExplainResponse, tags=["inference"])
async def aqi_explain(lat: float = Query(..., ge=12.0, le=14.0), lon: float = Query(..., ge=77.0, le=78.5)) -> dict:
    """'Why this AQI?' in plain language. Gemini rephrases the point's facts when GEMINI_API_KEY is set (key stays
    server-side, answers cached per segment per rebuild); otherwise, or on any Gemini error, the rule-based summary."""
    _state()
    p = manager.point(lat, lon)
    cfg = get_settings()
    text = await gemini_explain(p, p["drivers"], cfg.gemini_api_key, cfg.gemini_model)
    return {"lat": lat, "lon": lon, "aqi": p["aqi"], "naqi_band": p["naqi_band"], "provider": "gemini" if text else "rules",
            "text": text or p["summary"], "drivers": p["drivers"], "rebuilt_at": p["rebuilt_at"]}


@app.get("/api/v1/aqi/trajectory", tags=["inference"])
async def aqi_trajectory(station_id: str | None = None) -> dict:
    """24 h projection ratios (city) and, with station_id, GNN-projection vs persistence series."""
    _state()
    return manager.trajectory(station_id)


@app.get("/api/v1/stations", response_model=list[StationOut], tags=["stations"])
async def stations() -> list[dict]:
    return _state().stations


@app.get("/api/v1/wind/geojson", response_model=WindCollection, tags=["inference"])
async def wind_geojson() -> dict:
    st = _state()
    return {"type": "FeatureCollection", "features": st.wind_features,
            "metadata": {"rebuilt_at": st.rebuilt_at.isoformat(), "source": st.ingestion.statuses["OPEN_METEO"].mode}}


ROW_KEYS = ("id", "model", "rmse", "mae", "r2", "notes", "family", "mape", "bias", "pearson_r", "category_acc", "hourly_rmse", "hourly_r2")


def _load_benchmarks() -> dict:
    if BENCHMARK_JSON.exists():
        d = json.loads(BENCHMARK_JSON.read_text())
        rows = [{k: m.get(k) for k in ROW_KEYS if k in m} for m in d["models"]]
        return {"generated_at": d.get("generated_at"), "num_folds": d.get("num_folds", 0), "primary_target": d.get("primary_target", "aqi"),
                "baseline_comparison": rows, "source": "benchmark_results.json", "primary_metric": d.get("primary_metric", "hourly"),
                "protocol": d.get("protocol", ""), "data_source": d.get("data_source", ""), "eval_hours": d.get("eval_hours"),
                "forecast": d.get("forecast"), "interim": d.get("interim", False),
                "held_out_stations": d.get("held_out_stations", []),
                "traffic_experiment": json.loads(TRAFFIC_EXPERIMENT_JSON.read_text()) if TRAFFIC_EXPERIMENT_JSON.exists() else None,
                "ours_progress": _ours_progress(d) if not any(m.get("id") == "ours" and m.get("rmse") is not None for m in d["models"]) else None}
    if LOSO_JSON.exists():
        d = json.loads(LOSO_JSON.read_text())
        p = d["pooled"]
        return {"generated_at": d.get("generated_at"), "num_folds": d.get("num_folds", 0), "primary_target": "aqi",
                "baseline_comparison": [{"id": "ours", "model": "Ours (WindAwareSTGNN + Physics Loss)", "rmse": p["rmse"], "mae": p["mae"],
                                         "r2": p["r2"], "notes": "GATv2(edge_dim) + per-node Temporal Transformer + dispersion loss"}],
                "source": "metrics_loso.json", "primary_metric": "hourly"}
    return {"generated_at": None, "num_folds": 0, "baseline_comparison": [], "source": "none"}


@app.get("/api/v1/benchmarks", response_model=BenchmarksResponse, tags=["evaluation"])
async def benchmarks() -> dict:
    return _load_benchmarks()


@app.post("/api/v1/refresh", response_model=RefreshResponse, tags=["system"],
          responses={429: {"description": "rate limited (1 manual refresh per 60 s)"}})
async def refresh() -> dict | JSONResponse:
    ok, wait = manager.manual_refresh_allowed()
    if not ok:
        return JSONResponse({"detail": f"rate limited; retry in {wait:.0f}s"}, status_code=429,
                            headers={"Retry-After": str(int(wait) + 1)})
    manager.mark_manual()
    t0 = time.perf_counter()
    st = await manager.refresh()
    return {"status": "refreshed", "last_rebuild": st.rebuilt_at.isoformat(), "elapsed_s": round(time.perf_counter() - t0, 3)}
