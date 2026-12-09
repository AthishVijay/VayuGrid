"""LOSO baselines evaluated on exactly the same folds / evaluation hours as WindAwareSTGNN.

Every baseline receives only the training-fold stations (`train_ids`) as inputs; the held-out
station contributes neither features nor targets during fitting. Tabular / sequence models are
trained "leave-self-out" (each training station predicted from the OTHER training stations) so
that training mimics inference at an unseen site.

Nowcast `predict_*` functions return [len(eval_times), 4] (pm25, pm10, no2, aqi) at the held-out site.
"""
from __future__ import annotations

import logging
import random
import warnings

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GCNConv

from data_pipeline import naqi
from graph_engine.pyg_converter import NODE_FEATURES

from .dataset import IST, GraphTimeSeries
from .model import TARGET_SCALE
from .physics_loss import PhysicsWeights, huber_station_loss

log = logging.getLogger(__name__)
SCALE = TARGET_SCALE.numpy()


def with_aqi(conc: np.ndarray) -> np.ndarray:
    conc = np.clip(conc, 0, None)
    return np.column_stack([conc, naqi.aqi_vec(conc[:, 0], conc[:, 1], conc[:, 2])])


def _xy_km(ds: GraphTimeSeries, sid: str) -> np.ndarray:
    s = ds.site(sid)
    return ds.g.proj.to_xy(np.array([s.lon]), np.array([s.lat]))[0] / 1000.0


def idw_series(ds: GraphTimeSeries, target: str, inputs: list[str], times, power: float = 2.0) -> np.ndarray:
    """Vectorised IDW at `target` from `inputs` for all `times` → [len(times), 3]; per-pollutant NaN-aware."""
    js = [ds.ids.index(s) for s in inputs]
    d = np.array([np.linalg.norm(_xy_km(ds, s) - _xy_km(ds, target)) for s in inputs])
    w = 1.0 / np.maximum(d, 0.05) ** power
    c = ds.conc[np.asarray(times)][:, js]                       # [T, S, 3]
    ok = np.isfinite(c)
    num = np.where(ok, c, 0.0) * w[None, :, None]
    den = ok * w[None, :, None]
    with np.errstate(all="ignore"):
        out = num.sum(1) / den.sum(1)
    return out


# ------------------------------------------------------------------ 1. IDW
def predict_idw(ds, train_ids, held, eval_times, power: float = 2.0) -> np.ndarray:
    return with_aqi(idw_series(ds, held, sorted(train_ids), eval_times, power))


# ------------------------------------------------------------------ 2. Ordinary Kriging
def predict_kriging(ds, train_ids, held, eval_times) -> np.ndarray:
    from pykrige.ok import OrdinaryKriging

    ids = sorted(train_ids)
    xy = np.array([_xy_km(ds, s) for s in ids])
    tx = _xy_km(ds, held)
    fallback = idw_series(ds, held, ids, eval_times)
    out = fallback.copy()
    js = [ds.ids.index(s) for s in ids]
    for i, t in enumerate(eval_times):
        for k in range(3):
            v = ds.conc[t, js, k]
            ok = np.isfinite(v)
            if ok.sum() < 4 or np.std(v[ok]) < 1e-6:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    okm = OrdinaryKriging(xy[ok, 0], xy[ok, 1], v[ok], variogram_model="spherical", verbose=False, enable_plotting=False)
                    z, _ = okm.execute("points", np.array([tx[0]]), np.array([tx[1]]))
                z = float(np.asarray(z)[0])
                if np.isfinite(z):
                    out[i, k] = z
            except Exception:  # noqa: BLE001 (degenerate variogram → IDW)
                pass
    return with_aqi(out)


# ------------------------------------------------------------------ tabular features (RF / XGBoost / LightGBM)
def tab_features(ds: GraphTimeSeries, target: str, inputs: list[str], times, extra=None) -> np.ndarray:
    """`extra(ds, target, times) -> [n, k]` optionally appends experimental columns (default None = unchanged features)."""
    times = np.asarray(times)
    xy = _xy_km(ds, target)
    prior = idw_series(ds, target, inputs, times)
    lag3 = idw_series(ds, target, inputs, np.maximum(times - 3, 0))
    lag24 = idw_series(ds, target, inputs, np.maximum(times - 24, 0))
    dmin = min(np.linalg.norm(_xy_km(ds, s) - xy) for s in inputs)
    ist = ds.times[times].tz_convert(IST)
    hour = ist.hour.to_numpy() + ist.minute.to_numpy() / 60
    doy = ist.dayofyear.to_numpy()
    met = ds._met_np[times]                                       # wind_speed, wind_from, temp, rh, blh
    cams = ds.cams[times, ds.ids.index(target)]
    static = ds.g.raw["static_x"][ds.site(target).node].numpy()[2:]
    n = len(times)
    return np.column_stack([np.tile(xy, (n, 1)), prior, lag3, lag24, np.full(n, dmin),
                            np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25), (ist.weekday >= 5).astype(float),
                            met[:, 0], np.sin(np.radians(met[:, 1])), np.cos(np.radians(met[:, 1])), met[:, 2], met[:, 3], met[:, 4] / 1000,
                            cams, np.tile(static, (n, 1))] + ([extra(ds, target, times)] if extra is not None else []))


def _tab_train(ds, train_ids, train_times, n_times: int = 2500, seed: int = 0, horizon: int = 0, extra=None):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.choice(train_times, size=min(n_times, len(train_times)), replace=False))
    ids = sorted(train_ids)
    X, Y = [], []
    for sid in ids:
        others = [s for s in ids if s != sid]
        x = tab_features(ds, sid, others, times, extra=extra)
        tt = np.minimum(times + horizon, ds.num_times - 1)
        y = ds.targets[tt, ds.ids.index(sid), :3]
        X.append(x)
        Y.append(y)
    return np.concatenate(X), np.concatenate(Y)


def _fit_predict_multi(make, X, Y, Xq) -> np.ndarray:
    """One regressor per pollutant (rows with that target missing are dropped)."""
    out = np.zeros((len(Xq), 3))
    for k in range(3):
        ok = np.isfinite(Y[:, k])
        m = make()
        m.fit(X[ok], Y[ok, k])
        out[:, k] = m.predict(Xq)
    return out


def predict_tabular(kind: str, ds, train_ids, held, train_times, eval_times, seed: int = 0, extra=None) -> np.ndarray:
    X, Y = _tab_train(ds, train_ids, train_times, seed=seed, extra=extra)
    Xq = tab_features(ds, held, sorted(train_ids), eval_times, extra=extra)
    return with_aqi(_fit_predict_multi(_tab_factory(kind, seed), X, Y, Xq))


def _tab_factory(kind: str, seed: int):
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5, random_state=seed, n_jobs=-1)
    if kind == "xgb":
        from xgboost import XGBRegressor
        return lambda: XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                    random_state=seed, n_jobs=8, verbosity=0)
    if kind == "lgbm":
        from lightgbm import LGBMRegressor
        return lambda: LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.04, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, random_state=seed, n_jobs=8, verbose=-1)
    raise ValueError(kind)


# ------------------------------------------------------------------ 4–6. Temporal-only sequence models (no graph)
def _seq_feats(ds, target, inputs, times) -> np.ndarray:
    """[len(times), seq_len, 13] sequences of IDW prior + CAMS + met + hour at the target site."""
    L = ds.seq_len
    allt = np.asarray(times)[:, None] - np.arange(L - 1, -1, -1)[None, :]
    flat = np.maximum(allt.ravel(), 0)
    prior = idw_series(ds, target, inputs, flat) / SCALE[:3]
    cams = ds.cams[flat, ds.ids.index(target)] / SCALE[:3]
    met = ds._met_np[flat]
    ist = ds.times[flat].tz_convert(IST)
    hour = ist.hour.to_numpy()
    f = np.column_stack([prior, cams, met[:, 0] / 10, np.sin(np.radians(met[:, 1])), np.cos(np.radians(met[:, 1])),
                         met[:, 4] / 1000, met[:, 3] / 100, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)])
    return np.nan_to_num(f.reshape(len(times), L, -1)).astype(np.float32)


class SeqModel(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden: int = 48):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.rnn = nn.LSTM(in_dim, hidden, batch_first=True)
        elif kind == "gru":
            self.rnn = nn.GRU(in_dim, hidden, batch_first=True)
        else:
            self.proj = nn.Linear(in_dim, hidden)
            from .model import SinusoidalPE
            self.pe = SinusoidalPE(hidden)
            layer = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, 0.1, activation="gelu", batch_first=True, norm_first=True)
            self.rnn = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3), nn.Softplus())

    def forward(self, x):
        h = self.rnn(self.pe(self.proj(x)))[:, -1] if self.kind == "transformer" else self.rnn(x)[0][:, -1]
        return self.head(h)


def predict_sequence(kind: str, ds, train_ids, held, train_times, eval_times, epochs: int = 8, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = sorted(train_ids)
    times = np.sort(rng.choice(train_times, size=min(2000, len(train_times)), replace=False))
    X, Y = [], []
    for sid in ids:
        X.append(_seq_feats(ds, sid, [s for s in ids if s != sid], times))
        Y.append(ds.targets[times, ds.ids.index(sid), :3] / SCALE[:3])
    X, Y = torch.tensor(np.concatenate(X)), torch.tensor(np.concatenate(Y), dtype=torch.float32)
    M = torch.isfinite(Y)
    Y = torch.nan_to_num(Y)
    model = SeqModel(kind, X.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 256):
            b = perm[i:i + 256]
            l = nn.functional.huber_loss(model(X[b]), Y[b], delta=0.1, reduction="none")
            loss = (l * M[b]).sum() / M[b].sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        p = model(torch.tensor(_seq_feats(ds, held, ids, eval_times))).numpy() * SCALE[:3]
    return with_aqi(p)


# ------------------------------------------------------------------ 7–8. Graph baselines: Static GCN and ST-GCN
class StaticGCN(nn.Module):
    """Snapshot GCNConv on the last time step (no wind edge features, no temporal model, no physics/prior)."""

    def __init__(self, in_dim: int, hidden: int = 48):
        super().__init__()
        self.c1, self.c2 = GCNConv(in_dim, hidden), GCNConv(hidden, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 4), nn.Softplus())

    def forward(self, x_seq, ei):
        h = torch.relu(self.c1(x_seq[-1], ei))
        return self.head(torch.relu(self.c2(h, ei)))


class STGCN(nn.Module):
    """ST-GCN style: GCNConv per time step (undirected, no edge features) → GRU over time per node."""

    def __init__(self, in_dim: int, hidden: int = 48):
        super().__init__()
        self.c1, self.c2 = GCNConv(in_dim, hidden), GCNConv(hidden, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 4), nn.Softplus())

    def forward(self, x_seq, ei):
        T, N, F = x_seq.shape
        off = (torch.arange(T) * N).repeat_interleave(ei.shape[1])
        bei = ei.repeat(1, T) + off
        h = torch.relu(self.c1(x_seq.reshape(T * N, F), bei))
        h = torch.relu(self.c2(h, bei)).reshape(T, N, -1).transpose(0, 1)
        return self.head(self.gru(h)[0][:, -1])


def predict_graph_baseline(kind: str, ds, train_ids, held, train_times, eval_times, steps: int = 600, seed: int = 7,
                           inner_mask_frac: float = 0.3) -> np.ndarray:
    from .train_loso import sample_subgraph

    torch.manual_seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    scaler = ds.fit_scaler(train_ids, rng.sample(train_times, min(len(train_times), 48)))
    model = (StaticGCN if kind == "gcn" else STGCN)(len(NODE_FEATURES))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    ids = sorted(train_ids)
    nodes = torch.tensor([ds.site(s).node for s in ids])
    w = PhysicsWeights()
    for _ in range(steps):
        t = rng.choice(train_times)
        hidden = frozenset(rng.sample(ids, max(1, round(inner_mask_frac * len(ids)))))
        sub = sample_subgraph(ds, torch.cat([nodes, torch.randint(0, ds.g.num_nodes, (16,), generator=gen)]).unique(), 2)
        x, _, _ = ds.window(t, train_ids - hidden, scaler, sub)
        y, m = ds.node_targets(t, train_ids, sub[0])
        loss = huber_station_loss(model(x, sub[1]), y[:, 0], m[:, 0], w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    node = ds.site(held).node
    sub = sample_subgraph(ds, torch.tensor([node]), 2)
    local = int((sub[0] == node).nonzero()[0, 0])
    out = []
    model.eval()
    with torch.no_grad():
        for t in eval_times:
            x, _, _ = ds.window(t, train_ids, scaler, sub)
            out.append((model(x, sub[1])[local] * TARGET_SCALE).numpy())
    p = np.array(out)
    return with_aqi(p[:, :3])


# ------------------------------------------------------------------ forecasting baselines (multi-horizon)
def forecast_idw_persistence(ds, train_ids, held, eval_times) -> np.ndarray:
    """[len, H, 4]: the current IDW estimate held constant for every horizon."""
    p = predict_idw(ds, train_ids, held, eval_times)
    return np.repeat(p[:, None, :], len(ds.horizons), axis=1)


def forecast_climatology(ds, train_ids, held, train_times, eval_times) -> np.ndarray:
    """[len, H, 4]: training-station mean concentration by IST hour-of-day, at the target hour."""
    js = [ds.ids.index(s) for s in sorted(train_ids)]
    tt = np.asarray(train_times)
    hours = ds.times[tt].tz_convert(IST).hour.to_numpy()
    with np.errstate(all="ignore"):
        prof = np.stack([np.nanmean(ds.conc[tt[hours == h]][:, js], axis=(0, 1)) for h in range(24)])   # [24, 3]
    out = np.zeros((len(eval_times), len(ds.horizons), 4))
    for k, h in enumerate(ds.horizons):
        idx = np.minimum(np.asarray(eval_times) + h, ds.num_times - 1)
        out[:, k] = with_aqi(prof[ds.times[idx].tz_convert(IST).hour.to_numpy()])
    return out


def forecast_lgbm(ds, train_ids, held, train_times, eval_times, seed: int = 0) -> np.ndarray:
    """[len, H, 4]: direct multi-horizon LightGBM (one model per horizon × pollutant)."""
    Xq = tab_features(ds, held, sorted(train_ids), eval_times)
    out = np.zeros((len(eval_times), len(ds.horizons), 4))
    for k, h in enumerate(ds.horizons):
        X, Y = _tab_train(ds, train_ids, train_times, n_times=1500, seed=seed, horizon=h)
        out[:, k] = with_aqi(_fit_predict_multi(_tab_factory("lgbm", seed), X, Y, Xq))
    return out
