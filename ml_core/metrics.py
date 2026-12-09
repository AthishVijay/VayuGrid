"""Evaluation metrics shared by LOSO training, all benchmark models and forecasting.

Error metrics: RMSE, MAE, R², MAPE (on true ≥ 5 to avoid divide-by-~0), bias (mean error), Pearson r.
Health-relevant metrics for AQI: NAQI category accuracy and within-one-category accuracy.
"""
from __future__ import annotations

import numpy as np

from data_pipeline.naqi import band_index_vec

METRIC_KEYS = ("rmse", "mae", "r2", "mape", "bias", "pearson_r")
CATEGORY_KEYS = ("category_acc", "within_one_category")


def regression_metrics(y_true, y_pred, aqi: bool = False) -> dict:
    t, p = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    ok = np.isfinite(t) & np.isfinite(p)
    t, p = t[ok], p[ok]
    n = int(len(t))
    out: dict = {"n": n}
    if n == 0:
        out.update({k: float("nan") for k in METRIC_KEYS + (CATEGORY_KEYS if aqi else ())})
        return out
    e = p - t
    ss_tot = float(((t - t.mean()) ** 2).sum())
    big = t >= 5.0
    out.update({
        "rmse": float(np.sqrt((e**2).mean())),
        "mae": float(np.abs(e).mean()),
        "r2": float(1 - (e**2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
        "mape": float(np.mean(np.abs(e[big]) / t[big]) * 100) if big.any() else float("nan"),
        "bias": float(e.mean()),
        "pearson_r": float(np.corrcoef(t, p)[0, 1]) if n > 2 and t.std() > 0 and p.std() > 0 else float("nan"),
    })
    if aqi:
        bt, bp = band_index_vec(t), band_index_vec(p)
        out["category_acc"] = float((bt == bp).mean())
        out["within_one_category"] = float((np.abs(bt - bp) <= 1).mean())
    return out


def rounded(m: dict, nd: int = 4) -> dict:
    return {k: (round(v, nd) if isinstance(v, float) and np.isfinite(v) else (None if isinstance(v, float) else v)) for k, v in m.items()}
