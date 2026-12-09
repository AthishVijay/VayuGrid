"""Leakage-free LOSO benchmark: 14 nowcast models + a multi-horizon forecast comparison, all on
identical folds and evaluation hours.

Primary score (honest): held-out station's predicted DAILY means vs the REAL KSPCB daily
measurements. Also reported: hourly scores vs the observation-calibrated hourly series.

Usage: .venv/bin/python -m ml_core.benchmarks.run_benchmarks --preset bengaluru
Writes ml_core/benchmarks/benchmark_results.json (served by GET /api/v1/benchmarks).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import numpy as np
import torch

from data_pipeline.settings import REPO_ROOT
from ml_core import baselines as B
from ml_core.dataset import daily_means
from ml_core.metrics import regression_metrics, rounded
from ml_core.model import TARGETS
from ml_core.train_loso import PRED_NPZ, TrainConfig, assert_no_leakage, build_dataset, predict_station, train_model

log = logging.getLogger(__name__)
OUT = REPO_ROOT / "ml_core" / "benchmarks" / "benchmark_results.json"

MODELS = [  # id, display name, family, notes
    ("persistence", "Persistence (nearest station)", "Reference", "Value of the nearest training station right now"),
    ("idw", "IDW (Inverse Distance Weighting)", "Spatial interpolation", "Distance-only interpolation (p=2) of training stations"),
    ("kriging", "Ordinary Kriging (PyKrige)", "Spatial interpolation", "Spherical-variogram geostatistics, refit every hour"),
    ("rf", "Random Forest", "Machine learning", "200 trees · IDW prior + lags + meteorology + CAMS + road features"),
    ("xgb", "XGBoost", "Machine learning", "Gradient-boosted trees on the same tabular features"),
    ("lgbm", "LightGBM", "Machine learning", "Leaf-wise gradient boosting on the same tabular features"),
    ("lstm", "LSTM (Temporal-only)", "Deep learning", "12-h sequence of local IDW/CAMS/meteorology, no road graph"),
    ("gru", "GRU (Temporal-only)", "Deep learning", "Gated recurrent unit on the same sequences"),
    ("transformer", "Transformer (Temporal-only)", "Deep learning", "Self-attention over the 12-h sequence, no road graph"),
    ("gcn", "Static GCN", "Graph neural network", "2-layer GCNConv on one snapshot; no wind, temporal model or physics"),
    ("stgcn", "ST-GCN (GCN + GRU)", "Graph neural network", "GCNConv per hour → GRU per node; no wind edges or physics"),
    ("ours", "Ours (WindAwareSTGNN + Physics)", "Graph neural network",
     "Wind-aligned GATv2(edge_dim) + per-node Transformer + residual-over-IDW head + advection/diffusion loss"),
    ("ensemble", "Ensemble (Ours + LightGBM + Kriging)", "Ensemble", "Equal-weight average of three different model families"),
]
FORECASTERS = [
    ("climatology", "Diurnal climatology"), ("idw_persist", "IDW persistence"),
    ("lgbm_direct", "LightGBM (direct multi-horizon)"), ("ours", "Ours (WindAwareSTGNN)"),
]


def _persistence(ds, train_ids, held, eval_times):
    nearest = B._xy_km
    tx = nearest(ds, held)
    order = sorted(train_ids, key=lambda s: np.linalg.norm(nearest(ds, s) - tx))
    out = np.full((len(eval_times), 3), np.nan)
    for s in order:                                        # nearest station that reports each pollutant
        v = ds.conc[np.asarray(eval_times), ds.ids.index(s)]
        out = np.where(np.isnan(out), v, out)
    return B.with_aqi(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="bengaluru")
    ap.add_argument("--source", default="hybrid", choices=["hybrid", "synthetic"])
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--models", default=",".join(m[0] for m in MODELS))
    ap.add_argument("--retrain-ours", action="store_true", help="ignore saved LOSO predictions and retrain Ours")
    ap.add_argument("--stations", default=None, help="comma-separated station ids to hold out (default: all)")
    ap.add_argument("--interim", action="store_true", help="mark results as a provisional subset run")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(8)
    t0 = time.perf_counter()
    graph, ds, source = build_dataset(a.preset, source=a.source)
    cfg = TrainConfig()
    train_times, eval_all = ds.split_times(0.8)
    eval_times = eval_all[:: cfg.eval_stride]
    all_ids = frozenset(ds.ids)
    if a.stations:
        folds_ids = [s for s in a.stations.split(",") if s in ds.ids]
        assert folds_ids, f"none of {a.stations} are graph stations: {ds.ids}"
    else:
        folds_ids = ds.ids[: a.max_folds] if a.max_folds else ds.ids
    wanted = [m for m in MODELS if m[0] in set(a.models.split(","))]

    saved = None
    if PRED_NPZ.exists() and not a.retrain_ours:
        z = np.load(PRED_NPZ, allow_pickle=True)
        if list(z["times"]) == list(eval_times):
            saved = {s: z["preds"][i] for i, s in enumerate(z["stations"])}
            log.info("reusing saved LOSO predictions for Ours (%d folds)", len(saved))

    preds = {m[0]: {} for m in wanted}
    fpreds = {f[0]: {} for f in FORECASTERS}
    timing = {m[0]: 0.0 for m in wanted} | {f"f_{f[0]}": 0.0 for f in FORECASTERS}
    for k, held in enumerate(folds_ids, start=1):
        train_ids = all_ids - {held}
        ours_full = None
        for mid, *_ in wanted:
            if mid == "ensemble":
                continue
            ts = time.perf_counter()
            if mid == "persistence":
                p = _persistence(ds, train_ids, held, eval_times)
            elif mid == "idw":
                p = B.predict_idw(ds, train_ids, held, eval_times)
            elif mid == "kriging":
                p = B.predict_kriging(ds, train_ids, held, eval_times)
            elif mid in ("rf", "xgb", "lgbm"):
                p = B.predict_tabular(mid, ds, train_ids, held, train_times, eval_times)
            elif mid in ("lstm", "gru", "transformer"):
                p = B.predict_sequence(mid, ds, train_ids, held, train_times, eval_times)
            elif mid in ("gcn", "stgcn"):
                p = B.predict_graph_baseline(mid, ds, train_ids, held, train_times, eval_times)
            else:
                if saved is not None and held in saved:
                    ours_full = saved[held]
                else:
                    model, scaler, _ = train_model(ds, train_ids, train_times, cfg, held_out=held)
                    assert_no_leakage(ds, held, train_ids, train_ids, eval_times[0], scaler)
                    ours_full = predict_station(model, ds, scaler, train_ids, held, eval_times)
                p = ours_full[:, 0]
            timing[mid] += time.perf_counter() - ts
            preds[mid][held] = p
            dt_, dp_ = _daily_pair(ds, held, p, eval_times)
            d = regression_metrics(dt_[:, 3], dp_[:, 3])
            log.info("fold %2d/%d %-12s %-20s daily-vs-real AQI RMSE=%6.2f  hourly RMSE=%6.2f", k, len(folds_ids), mid, held,
                     d["rmse"], regression_metrics(ds.station_targets(held, eval_times)[:, 0, 3], p[:, 3])["rmse"])
        if "ensemble" in preds:
            members = [preds[m][held] for m in ("ours", "lgbm", "kriging") if m in preds and held in preds[m]]
            if members:
                c = np.nanmean(np.stack([m[:, :3] for m in members]), axis=0)
                preds["ensemble"][held] = B.with_aqi(c)
        # forecasting comparison
        for fid, _ in FORECASTERS:
            ts = time.perf_counter()
            if fid == "climatology":
                fp = B.forecast_climatology(ds, train_ids, held, train_times, eval_times)
            elif fid == "idw_persist":
                fp = B.forecast_idw_persistence(ds, train_ids, held, eval_times)
            elif fid == "lgbm_direct":
                fp = B.forecast_lgbm(ds, train_ids, held, train_times, eval_times)
            else:
                if ours_full is None:
                    continue
                fp = ours_full
            timing[f"f_{fid}"] += time.perf_counter() - ts
            fpreds[fid][held] = fp

    models = []
    for mid, name, family, notes in wanted:
        if not preds[mid]:
            continue
        held_list = list(preds[mid])
        HT = np.concatenate([ds.station_targets(s, eval_times)[:, 0] for s in held_list])
        HP = np.concatenate([preds[mid][s] for s in held_list])
        pairs = [_daily_pair(ds, s, preds[mid][s], eval_times) for s in held_list]
        DT = np.concatenate([p[0] for p in pairs])
        DP = np.concatenate([p[1] for p in pairs])
        daily = {t: rounded(regression_metrics(DT[:, i], DP[:, i], aqi=(t == "aqi"))) for i, t in enumerate(TARGETS)}
        hourly = {t: rounded(regression_metrics(HT[:, i], HP[:, i], aqi=(t == "aqi"))) for i, t in enumerate(TARGETS)}
        folds = []
        for s, (dt, dp) in zip(held_list, pairs):
            m = regression_metrics(dt[:, 3], dp[:, 3])
            folds.append({"held_out_station": s, "name": ds.site(s).name, "rmse": _r(m["rmse"]), "mae": _r(m["mae"]), "n_days": m["n"]})
        models.append({"id": mid, "model": name, "family": family, "notes": notes,
                       "rmse": daily["aqi"]["rmse"], "mae": daily["aqi"]["mae"], "r2": daily["aqi"]["r2"],
                       "mape": daily["aqi"]["mape"], "bias": daily["aqi"]["bias"], "pearson_r": daily["aqi"]["pearson_r"],
                       "category_acc": daily["aqi"]["category_acc"], "hourly_rmse": hourly["aqi"]["rmse"], "hourly_r2": hourly["aqi"]["r2"],
                       "daily_real": daily, "hourly": hourly, "seconds": round(timing.get(mid, 0.0), 1), "folds": folds})

    forecast = {"horizons": list(ds.horizons), "target": "aqi", "models": []}
    for fid, name in FORECASTERS:
        if not fpreds[fid]:
            continue
        held_list = list(fpreds[fid])
        T = np.concatenate([ds.station_targets(s, eval_times) for s in held_list])
        P = np.concatenate([fpreds[fid][s] for s in held_list])
        by_h = {}
        for kk, h in enumerate(ds.horizons):
            m = regression_metrics(T[:, kk, 3], P[:, kk, 3], aqi=True)
            pm = regression_metrics(T[:, kk, 0], P[:, kk, 0])
            by_h[str(h)] = {"rmse": _r(m["rmse"]), "mae": _r(m["mae"]), "r2": _r(m["r2"]), "category_acc": _r(m["category_acc"]),
                            "pm25_rmse": _r(pm["rmse"])}
        forecast["models"].append({"id": fid, "model": name, "by_horizon": by_h})

    res = {"generated_at": datetime.now(timezone.utc).isoformat(), "preset": a.preset, "data_source": source,
           "num_folds": len(folds_ids), "held_out_stations": folds_ids, "eval_hours": len(eval_times), "train_hours": len(train_times),
           "primary_target": "aqi", "primary_metric": "daily_real", "interim": bool(a.interim),
           "models_run": [m[0] for m in wanted],
           "protocol": ("Leave-one-station-out over the real KSPCB stations; the held-out station is excluded from model inputs and "
                        "loss. Train on the first 80% of 2 years of hours, test on the last 20%. Primary score: predicted daily means "
                        "vs REAL KSPCB daily measurements (Indian NAQI). Hourly scores compare with an observation-calibrated hourly "
                        "series (real daily level × CAMS intra-day shape), so they are indicative only."),
           "elapsed_seconds": round(time.perf_counter() - t0, 1), "models": models, "forecast": forecast}
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\n{'Model':40s} {'dRMSE':>7s} {'dMAE':>7s} {'dR2':>7s} {'Cat%':>6s} {'hRMSE':>7s}")
    f = lambda v, w=7, nd=2: f"{v:{w}.{nd}f}" if isinstance(v, (int, float)) else f"{'-':>{w}s}"  # noqa: E731
    for m in sorted(models, key=lambda m: m["rmse"] if m["rmse"] is not None else 1e9):
        print(f"{m['model']:40s} {f(m['rmse'])} {f(m['mae'])} {f(m['r2'], 7, 3)} {f(100 * (m['category_acc'] or 0), 6, 1)} {f(m['hourly_rmse'])}")
    print("\nForecast AQI RMSE by horizon:", ds.horizons)
    for f in forecast["models"]:
        print(f"{f['model']:40s}", " ".join(f"{(f['by_horizon'][str(h)]['rmse'] or float('nan')):6.2f}" for h in ds.horizons))
    print(f"→ {OUT}")
    return 0


def _r(v):
    return round(float(v), 4) if v is not None and np.isfinite(v) else None


def _daily_pair(ds, held, p, eval_times):
    days, dp = daily_means(ds, eval_times, p)
    return ds.daily_real(held, days), dp


if __name__ == "__main__":
    raise SystemExit(main())
