"""Leakage-free Leave-One-Station-Out training for WindAwareSTGNN (nowcast + multi-horizon forecast).

For each fold the held-out station is excluded from BOTH the input node features (it is never in
`input_ids`, so its observation, station flag, distance and IDW prior contributions are absent) AND
from the supervised loss mask. Scalers are fitted on the training fold only. Evaluation uses the
held-out station on a later time block (spatial + temporal hold-out), scored hourly at every horizon
and — the honest real-world number — as daily means against the REAL KSPCB measurements.

Usage: .venv/bin/python -m ml_core.train_loso --preset bengaluru --epochs 6
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch_geometric.utils import k_hop_subgraph

from data_pipeline.settings import CHECKPOINT_DIR, REPO_ROOT
from graph_engine.pyg_converter import NODE_FEATURES, FeatureScaler
from graph_engine.road_graph import StaticGraph, load_static_graph

from .dataset import GraphTimeSeries, daily_means, prior_from_dyn
from .metrics import regression_metrics, rounded
from .model import HORIZONS, TARGET_SCALE, TARGETS, ModelConfig, WindAwareSTGNN
from .physics_loss import PhysicsWeights, physics_loss

log = logging.getLogger(__name__)
BEST_CKPT = CHECKPOINT_DIR / "best_model.pt"
METRICS_JSON = REPO_ROOT / "ml_core" / "metrics_loso.json"
PRED_NPZ = REPO_ROOT / "ml_core" / "loso_predictions.npz"


@dataclass
class TrainConfig:
    epochs: int = 6
    steps_per_epoch: int = 400
    lr: float = 2e-3
    weight_decay: float = 1e-4
    inner_mask_frac: float = 0.3
    grad_clip: float = 1.0
    seed: int = 7
    random_seed_nodes: int = 48       # extra random seeds so physics terms see non-station regions
    val_frac: float = 0.1             # last 10 % of training hours → early-stopping validation
    val_steps: int = 60
    eval_stride: int = 3              # evaluate every 3rd hour of the test block
    physics: PhysicsWeights = field(default_factory=PhysicsWeights)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def assert_no_leakage(ds: GraphTimeSeries, held_out: str, input_ids: frozenset[str], sup_ids: frozenset[str], t: int,
                      scaler: FeatureScaler | None) -> bool:
    """Programmatic leakage check for one window: held-out absent from inputs + loss, and inputs are
    invariant to arbitrary changes of the held-out station's observations."""
    assert held_out not in input_ids, "held-out station in input features"
    assert held_out not in sup_ids, "held-out station in supervised loss"
    node = ds.site(held_out).node
    sub = sample_subgraph(ds, torch.tensor([node]), 2)
    local = int((sub[0] == node).nonzero()[0, 0])
    _, mask = ds.node_targets(t, sup_ids, sub[0])
    assert not bool(mask[local].any()), "held-out node supervised"
    x1, ea1, dyn = ds.window(t, input_ids, scaler, sub)
    assert not bool(dyn.station_mask[local]), "held-out node flagged as observed"
    j = ds.ids.index(held_out)
    saved = ds.conc[:, j].copy()
    ds.conc[:, j] = saved * 10 + 123.0          # perturb held-out observations
    ds._dyn_cache.clear()
    try:
        x2, ea2, _ = ds.window(t, input_ids, scaler, sub)
    finally:
        ds.conc[:, j] = saved
        ds._dyn_cache.clear()
    assert torch.equal(x1, x2) and torch.equal(ea1, ea2), "inputs depend on held-out station"
    return True


def sample_subgraph(ds: GraphTimeSeries, seeds: torch.Tensor, hops: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact k-hop computational subgraph: with `hops` GATv2 layers, predictions at `seeds` equal the full-graph ones."""
    subset, sub_ei, _, edge_mask = k_hop_subgraph(seeds, hops, ds.g.edge_index, relabel_nodes=True, num_nodes=ds.g.num_nodes)
    return subset, sub_ei, edge_mask


def _step_tensors(model, ds, t, input_ids, sup_ids, scaler, seeds):
    sub = sample_subgraph(ds, seeds.unique(), model.cfg.gat_layers)
    x_seq, ea_seq, last = ds.window(t, input_ids, scaler, sub)
    y, m = ds.node_targets(t, sup_ids, sub[0])
    return sub, x_seq, ea_seq, prior_from_dyn(last), y, m


def train_model(ds: GraphTimeSeries, train_ids: frozenset[str], train_times: list[int], cfg: TrainConfig,
                val_times: list[int] | None = None, held_out: str | None = None) -> tuple[WindAwareSTGNN, FeatureScaler, dict]:
    set_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    if val_times is None:                       # chronological early-stopping block at the end of training time
        k = max(1, int(len(train_times) * cfg.val_frac)) if len(train_times) > 20 else 0
        fit_times, val_times = (train_times[:-k], train_times[-k:]) if k else (train_times, [])
    else:
        fit_times = train_times
    scaler = ds.fit_scaler(train_ids, rng.sample(fit_times, min(len(fit_times), 48)))
    model = WindAwareSTGNN(ModelConfig(in_dim=len(NODE_FEATURES), seq_len=ds.seq_len, horizons=ds.horizons))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * cfg.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(total, 2), pct_start=0.1)
    gen = torch.Generator().manual_seed(cfg.seed)
    hist: dict = {"epoch_loss": [], "epoch_parts": [], "val_loss": [], "grads_finite": True}
    best_state, best_val = None, math.inf
    ids = sorted(train_ids)
    station_nodes = torch.tensor([ds.site(s).node for s in ids])
    for epoch in range(cfg.epochs):
        model.train()
        losses, parts_acc = [], []
        for _ in range(cfg.steps_per_epoch):
            t = rng.choice(fit_times)
            k = max(1, int(round(cfg.inner_mask_frac * len(ids)))) if len(ids) >= 3 else 0
            input_ids = train_ids - frozenset(rng.sample(ids, k))     # inner masking (held-out never in train_ids)
            if held_out is not None:
                assert held_out not in input_ids and held_out not in train_ids
            seeds = torch.cat([station_nodes, torch.randint(0, ds.g.num_nodes, (cfg.random_seed_nodes,), generator=gen)])
            sub, x_seq, ea_seq, prior, y, m = _step_tensors(model, ds, t, input_ids, train_ids, scaler, seeds)
            pred = model(x_seq, sub[1], ea_seq, prior)
            loss, parts = physics_loss(pred, y, m, sub[1], ea_seq[-1], cfg.physics)
            opt.zero_grad()
            loss.backward()
            finite = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            hist["grads_finite"] &= bool(finite)
            if finite:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                losses.append(loss.item())
                parts_acc.append(parts)
            if sched.last_epoch < total - 1:
                sched.step()
        hist["epoch_loss"].append(float(np.mean(losses)) if losses else float("nan"))
        hist["epoch_parts"].append({k: float(np.mean([p[k] for p in parts_acc])) for k in parts_acc[0]} if parts_acc else {})
        if val_times:
            v = validate(model, ds, scaler, train_ids, val_times, cfg)
            hist["val_loss"].append(v)
            if v < best_val:
                best_val, best_state = v, copy.deepcopy(model.state_dict())
        log.info("epoch %d loss=%.5f val=%s %s", epoch + 1, hist["epoch_loss"][-1],
                 f"{hist['val_loss'][-1]:.5f}" if hist["val_loss"] else "-", {k: round(v, 5) for k, v in hist["epoch_parts"][-1].items()})
    if best_state is not None:
        model.load_state_dict(best_state)
        hist["best_val_loss"] = best_val
        hist["best_epoch"] = int(np.argmin(hist["val_loss"])) + 1
    return model, scaler, hist


@torch.no_grad()
def validate(model, ds, scaler, train_ids, times, cfg: TrainConfig) -> float:
    """Inner validation on a later time block: rotate hidden training stations, score loss on hidden ones."""
    model.eval()
    ids = sorted(train_ids)
    rng = random.Random(cfg.seed + 1)
    out = []
    for t in rng.sample(times, min(len(times), cfg.val_steps)):
        hidden = frozenset(rng.sample(ids, max(1, len(ids) // 4)))
        seeds = torch.tensor([ds.site(s).node for s in hidden])
        sub, x_seq, ea_seq, prior, y, m = _step_tensors(model, ds, t, train_ids - hidden, hidden, scaler, seeds)
        pred = model(x_seq, sub[1], ea_seq, prior)
        loss, _ = physics_loss(pred, y, m, sub[1], ea_seq[-1], cfg.physics)
        out.append(float(loss))
    return float(np.mean(out)) if out else math.inf


@torch.no_grad()
def predict_station(model, ds: GraphTimeSeries, scaler, input_ids: frozenset[str], station: str, times: list[int]) -> np.ndarray:
    """Predictions [len(times), H, 4] (physical units) at `station`'s node using only `input_ids` as inputs."""
    model.eval()
    node = ds.site(station).node
    sub = sample_subgraph(ds, torch.tensor([node]), model.cfg.gat_layers)
    local = int((sub[0] == node).nonzero()[0, 0])
    preds = []
    for t in times:
        x_seq, ea_seq, last = ds.window(t, input_ids, scaler, sub)
        preds.append((model(x_seq, sub[1], ea_seq, prior_from_dyn(last))[local] * TARGET_SCALE).numpy())
    return np.array(preds)


def evaluate_predictions(ds: GraphTimeSeries, station: str, times: list[int], pred: np.ndarray) -> dict:
    """Hourly metrics per horizon (vs calibrated hourly series) + daily metrics vs REAL KSPCB daily means."""
    true = ds.station_targets(station, times)
    out = {"hourly": {}, "daily_real": {}}
    for k, h in enumerate(ds.horizons):
        out["hourly"][f"h{h}"] = {name: regression_metrics(true[:, k, i], pred[:, k, i], aqi=(name == "aqi"))
                                  for i, name in enumerate(TARGETS)}
    days, dp = daily_means(ds, times, pred[:, 0])
    dt = ds.daily_real(station, days)
    out["daily_real"] = {name: regression_metrics(dt[:, i], dp[:, i], aqi=(name == "aqi")) for i, name in enumerate(TARGETS)}
    return out


def pool_metrics(ds: GraphTimeSeries, per_fold: list[tuple[str, list[int], np.ndarray]]) -> dict:
    """Pool raw errors over all folds (not an average of fold scores)."""
    H = len(ds.horizons)
    T = np.concatenate([ds.station_targets(s, tm) for s, tm, _ in per_fold])
    P = np.concatenate([p for _, _, p in per_fold])
    hourly = {f"h{h}": {name: rounded(regression_metrics(T[:, k, i], P[:, k, i], aqi=(name == "aqi"))) for i, name in enumerate(TARGETS)}
              for k, h in enumerate(ds.horizons)}
    DT, DP = [], []
    for s, tm, p in per_fold:
        days, dp = daily_means(ds, tm, p[:, 0])
        DT.append(ds.daily_real(s, days))
        DP.append(dp)
    DT, DP = np.concatenate(DT), np.concatenate(DP)
    daily = {name: rounded(regression_metrics(DT[:, i], DP[:, i], aqi=(name == "aqi"))) for i, name in enumerate(TARGETS)}
    assert H == P.shape[1]
    return {"hourly": hourly, "daily_real": daily}


def save_checkpoint(path: Path, model: WindAwareSTGNN, scaler: FeatureScaler, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model_config": model.cfg.to_dict(), "scaler": scaler.state_dict(),
                "node_features": NODE_FEATURES, "targets": list(TARGETS), "target_scale": TARGET_SCALE.tolist(), **meta}, path)


def load_checkpoint(path: Path = BEST_CKPT) -> tuple[WindAwareSTGNN, FeatureScaler, dict]:
    ck = torch.load(path, weights_only=False, map_location="cpu")
    cfg = dict(ck["model_config"])
    cfg["horizons"] = tuple(cfg.get("horizons", (0,)))
    model = WindAwareSTGNN(ModelConfig(**cfg))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, FeatureScaler.from_state(ck["scaler"]), ck


def run_loso(graph: StaticGraph, ds: GraphTimeSeries, cfg: TrainConfig, max_folds: int | None = None,
             data_source: str = "synthetic", ckpt_path: Path = BEST_CKPT, metrics_path: Path | None = METRICS_JSON,
             pred_path: Path | None = None) -> dict:
    t0 = time.perf_counter()
    train_times, eval_all = ds.split_times(0.8)
    eval_times = eval_all[:: cfg.eval_stride]
    all_ids = frozenset(ds.ids)
    folds, per_fold = [], []
    eval_ids = ds.ids[: max_folds] if max_folds else ds.ids
    for k, held in enumerate(eval_ids, start=1):
        train_ids = all_ids - {held}
        model, scaler, hist = train_model(ds, train_ids, train_times, cfg, held_out=held)
        leak_ok = assert_no_leakage(ds, held, train_ids, train_ids, eval_times[0], scaler)
        pred = predict_station(model, ds, scaler, train_ids, held, eval_times)
        ev = evaluate_predictions(ds, held, eval_times, pred)
        site = ds.site(held)
        h0 = ev["hourly"]["h0"]["aqi"]
        dr = ev["daily_real"]["aqi"]
        folds.append({"fold": k, "held_out_station": held, "name": site.name, "source": site.source, "snap_m": round(site.snap_m, 1),
                      "rmse": round(h0["rmse"], 4) if np.isfinite(h0["rmse"]) else None,
                      "mae": round(h0["mae"], 4) if np.isfinite(h0["mae"]) else None,
                      "r2": round(h0["r2"], 4) if np.isfinite(h0["r2"]) else None,
                      "daily_real_aqi": rounded(dr), "daily_real_pm25": rounded(ev["daily_real"]["pm25"]),
                      "hourly_rmse_by_horizon": {hk: (round(v["aqi"]["rmse"], 3) if np.isfinite(v["aqi"]["rmse"]) else None) for hk, v in ev["hourly"].items()},
                      "leakage_check": "passed" if leak_ok else "FAILED", "best_epoch": hist.get("best_epoch"),
                      "train_loss_history": [round(x, 6) for x in hist["epoch_loss"]], "grads_finite": hist["grads_finite"]})
        per_fold.append((held, eval_times, pred))
        log.info("fold %d/%d %-20s hourly AQI RMSE=%.2f | daily-vs-REAL AQI RMSE=%.2f R2=%.3f (n=%d)", k, len(eval_ids), held,
                 h0["rmse"], dr["rmse"], dr["r2"], dr["n"])
    pooled = pool_metrics(ds, per_fold)
    if pred_path is not None:
        np.savez_compressed(pred_path, stations=np.array([s for s, _, _ in per_fold]), times=np.array(eval_times),
                            preds=np.stack([p for _, _, p in per_fold]))

    # Final production model: all stations, early-stopped on the later time block
    final, scaler, hist = train_model(ds, all_ids, train_times, cfg, val_times=eval_all[::6])
    meta = {"preset": graph.raw["preset"], "trained_at": datetime.now(timezone.utc).isoformat(), "data_source": data_source,
            "stations": ds.ids, "epochs": cfg.epochs, "horizons": list(ds.horizons), "loso_pooled": pooled, "final_history": hist}
    save_checkpoint(ckpt_path, final, scaler, meta)
    h0 = pooled["hourly"]["h0"]["aqi"]
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "preset": graph.raw["preset"], "data_source": data_source,
        "num_nodes": graph.num_nodes, "num_edges": int(graph.edge_index.shape[1]), "num_folds": len(folds),
        "epochs_per_fold": cfg.epochs, "steps_per_epoch": cfg.steps_per_epoch, "seq_len": ds.seq_len, "horizons": list(ds.horizons),
        "train_times": len(train_times), "eval_times": len(eval_times), "primary_target": "aqi",
        "pooled": {"rmse": h0["rmse"], "mae": h0["mae"], "r2": h0["r2"], "n": h0["n"],
                   "per_target_rmse": {t: pooled["hourly"]["h0"][t]["rmse"] for t in TARGETS}},
        "pooled_full": pooled, "folds": folds,
        "final_model": {"checkpoint": str(ckpt_path.relative_to(REPO_ROOT)) if ckpt_path.is_relative_to(REPO_ROOT) else str(ckpt_path),
                        "epoch_loss": hist["epoch_loss"], "val_loss": hist["val_loss"], "best_epoch": hist.get("best_epoch")},
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    if metrics_path:
        metrics_path.write_text(json.dumps(result, indent=2))
    return result


def build_dataset(preset: str, hours: int | None = None, seed: int = 42, n_virtual: int = 11,
                  source: str = "hybrid", days: int | None = None) -> tuple[StaticGraph, GraphTimeSeries, str]:
    """source='hybrid' → real KSPCB daily × CAMS hourly shape (+ ERA5 met); 'synthetic' → dispersion simulator."""
    graph = load_static_graph(preset)
    if source == "hybrid":
        from data_pipeline.history_builder import build_hybrid_history
        try:
            hist, daily = asyncio.run(build_hybrid_history(days=days))
            return graph, GraphTimeSeries(graph, hist, daily_truth=daily), "kspcb_real_daily+cams_hourly_shape"
        except Exception as exc:  # noqa: BLE001
            log.warning("hybrid history unavailable (%s) → synthetic", exc)
    from data_pipeline.openaq_backfill import load_training_history
    hist, src = asyncio.run(load_training_history(graph.raw["bbox"], hours=hours or 24 * 7, seed=seed, n_virtual=n_virtual))
    return graph, GraphTimeSeries(graph, hist), src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="bengaluru")
    ap.add_argument("--source", default="hybrid", choices=["hybrid", "synthetic"])
    ap.add_argument("--days", type=int, default=None, help="limit history to the most recent N days")
    ap.add_argument("--hours", type=int, default=24 * 7, help="synthetic source only")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--max-folds", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    graph, ds, source = build_dataset(a.preset, a.hours, source=a.source, days=a.days)
    log.info("dataset: %d graph stations, %d hourly steps, source=%s", len(ds.ids), ds.num_times, source)
    res = run_loso(graph, ds, TrainConfig(epochs=a.epochs, steps_per_epoch=a.steps), max_folds=a.max_folds, data_source=source,
                   pred_path=PRED_NPZ)
    print(json.dumps({"pooled": res["pooled"], "daily_real": res["pooled_full"]["daily_real"]["aqi"], "num_folds": res["num_folds"],
                      "elapsed_s": res["elapsed_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
