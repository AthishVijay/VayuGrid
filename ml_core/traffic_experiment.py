"""EXPERIMENT: do traffic-exposure proxies improve LOSO estimates at unseen stations?

Protocol: the same leave-one-station-out folds, train/test split (first 80 % of hours / last 20 %, every 3rd hour)
and primary score (predicted DAILY means vs REAL KSPCB daily measurements) as ml_core/benchmarks/run_benchmarks.py.
The learner is LightGBM, the strongest model in that benchmark and fast enough for several seeds. Each config differs
ONLY in the extra columns appended to the identical tabular features:

  base           existing features (already include OSM road-class one-hot, lanes, degree, road density, hour cyclic terms)
  road           + distance to nearest trunk/primary road, km of trunk/primary within 500 m (static)
  road_peak      + assumed weekday rush-hour indicator and rush-hour × proximity interaction

Uncertainty: predictions are averaged over seeds. A 95 % CI of ΔRMSE (config − base) comes from a paired bootstrap
that resamples whole held-out STATIONS (days at one site are correlated, so a day-level CI would be too narrow).

Caveats, written into the output JSON:
- These are proxies, not measured traffic (see graph_engine/traffic_proxy.py).
- Only 11 stations, so the power to detect small spatial effects is low.
- The hourly training series is real daily level × CAMS intra-day shape. Rush-hour features can therefore only
  learn CAMS's diurnal pattern, so hourly scores cannot validate a traffic diurnal effect. Only daily scores are used.

Usage: .venv/bin/python -m ml_core.traffic_experiment --preset bengaluru [--seeds 3]
Writes ml_core/benchmarks/traffic_experiment.json (served under /api/v1/benchmarks → traffic_experiment).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import numpy as np

from data_pipeline.settings import REPO_ROOT
from graph_engine.traffic_proxy import FEATURE_NAMES, PEAK_WINDOWS_IST, PROXIMITY_SCALE_M, MajorRoadIndex, proxy_features
from ml_core import baselines as B
from ml_core.dataset import daily_means
from ml_core.metrics import regression_metrics
from ml_core.train_loso import TrainConfig, build_dataset

log = logging.getLogger(__name__)
OUT = REPO_ROOT / "ml_core" / "benchmarks" / "traffic_experiment.json"
CONFIGS = [
    ("base", "Baseline features", []),
    ("road", "+ major-road proximity (static)", ["d_major_km", "major_km_500m"]),
    ("road_peak", "+ proximity + assumed rush-hour terms", FEATURE_NAMES),
]


def make_extra(index: MajorRoadIndex, cols: list[str]):
    if not cols:
        return None
    sel = [FEATURE_NAMES.index(c) for c in cols]

    def extra(ds, target, times):
        s = ds.site(target)
        return proxy_features(index, s.lat, s.lon, ds.times[np.asarray(times)])[:, sel]
    return extra


def station_block_ci(errs_base: dict, errs_cfg: dict, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap over stations of ΔRMSE = RMSE(cfg) − RMSE(base) on pooled daily errors."""
    ids = sorted(errs_base)
    rng = np.random.default_rng(seed)

    def rmse(errs, pick):
        e = np.concatenate([errs[ids[i]] for i in pick])
        return float(np.sqrt(np.mean(e ** 2)))
    full = np.arange(len(ids))
    point = rmse(errs_cfg, full) - rmse(errs_base, full)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        boots.append(rmse(errs_cfg, pick) - rmse(errs_base, pick))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def verdict(delta: float, lo: float, hi: float) -> str:
    if hi < 0:
        return "improves (CI excludes 0)"
    if lo > 0:
        return "worse (CI excludes 0)"
    return "no detectable effect (CI includes 0)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="bengaluru")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-folds", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.perf_counter()
    graph, ds, source = build_dataset(a.preset)
    cfg = TrainConfig()
    train_times, eval_all = ds.split_times(0.8)
    eval_times = eval_all[:: cfg.eval_stride]
    folds = ds.ids[: a.max_folds] if a.max_folds else ds.ids
    index = MajorRoadIndex(graph)
    sites = {s: dict(zip(["d_major_km", "major_km_500m"], map(lambda v: round(v, 3), index.static_features(ds.site(s).lat, ds.site(s).lon))))
             for s in folds}

    errs: dict[str, dict[str, np.ndarray]] = {c[0]: {} for c in CONFIGS}
    pooled: dict[str, tuple[list, list]] = {c[0]: ([], []) for c in CONFIGS}
    for held in folds:
        train_ids = frozenset(ds.ids) - {held}
        for cid, _, cols in CONFIGS:
            extra = make_extra(index, cols)
            p = np.mean([B.predict_tabular("lgbm", ds, train_ids, held, train_times, eval_times, seed=s, extra=extra)
                         for s in range(a.seeds)], axis=0)
            days, dp = daily_means(ds, eval_times, p)
            dt = ds.daily_real(held, days)
            ok = np.isfinite(dt[:, 3]) & np.isfinite(dp[:, 3])
            if not ok.any():                      # no real daily truth in the test window → fold not scorable
                log.info("%-22s skipped: no real daily measurements in the evaluation window", held)
                break
            errs[cid][held] = dp[ok, 3] - dt[ok, 3]
            pooled[cid][0].append(dt[ok, 3])
            pooled[cid][1].append(dp[ok, 3])
            log.info("%-22s %-10s daily AQI RMSE=%.2f (n=%d)", held, cid, float(np.sqrt(np.mean(errs[cid][held] ** 2))), ok.sum())

    scored = sorted(errs["base"])
    rows = []
    for cid, name, cols in CONFIGS:
        m = regression_metrics(np.concatenate(pooled[cid][0]), np.concatenate(pooled[cid][1]), aqi=True)
        per_fold = {s: round(float(np.sqrt(np.mean(e ** 2))), 2) for s, e in errs[cid].items()}
        row = {"id": cid, "name": name, "extra_features": cols, "rmse": round(m["rmse"], 3), "mae": round(m["mae"], 3),
               "category_acc": round(m["category_acc"], 4), "per_fold_rmse": per_fold}
        if cid != "base":
            d, lo, hi = station_block_ci(errs["base"], errs[cid])
            base_fold = {s: float(np.sqrt(np.mean(e ** 2))) for s, e in errs["base"].items()}
            row |= {"delta_rmse": round(d, 3), "ci95": [round(lo, 3), round(hi, 3)], "verdict": verdict(d, lo, hi),
                    "folds_improved": sum(per_fold[s] < base_fold[s] for s in per_fold), "folds": len(per_fold)}
        rows.append(row)

    res = {"generated_at": datetime.now(timezone.utc).isoformat(), "preset": a.preset, "data_source": source,
           "learner": "LightGBM (same hyper-parameters as the benchmark)", "seeds": a.seeds, "num_folds": len(folds),
           "scored_folds": scored, "unscored_folds": [s for s in folds if s not in scored],
           "eval_days_metric": "daily AQI vs real KSPCB (LOSO)", "configs": rows, "station_proxies": sites,
           "assumptions": {
               "traffic_measured": False,
               "peak_windows_ist": [list(w) for w in PEAK_WINDOWS_IST], "peak_days": "Mon–Fri",
               "proximity_scale_m": PROXIMITY_SCALE_M, "major_road_classes": ["trunk", "primary"],
               "notes": ["Proxies from OSM road geometry and assumed rush hours. No traffic counts or speeds are used.",
                         "11 stations, so effects of a few AQI points are hard to detect.",
                         "The hourly target shape comes from CAMS, so a rush-hour diurnal effect cannot be validated. Only daily scores are used.",
                         "The served GNN checkpoint is unchanged. Its existing `traffic` input is a separate assumed profile."]},
           "elapsed_seconds": round(time.perf_counter() - t0, 1)}
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\n{'config':12s} {'RMSE':>7s} {'MAE':>7s} {'Cat%':>6s} {'ΔRMSE':>7s}  95% CI (station bootstrap)   verdict")
    for r in rows:
        ci = f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]" if "ci95" in r else ""
        print(f"{r['id']:12s} {r['rmse']:7.2f} {r['mae']:7.2f} {100 * r['category_acc']:6.1f} {r.get('delta_rmse', 0):+7.2f}  {ci:28s} {r.get('verdict', '')}")
    print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
