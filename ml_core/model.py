"""WindAwareSTGNN — wind-aligned edge-conditioned GATv2 spatial encoder + per-node Temporal
Transformer + non-negative multi-target head with MC-dropout / distance-calibrated confidence.

Shapes: x_seq [T, N, F], edge_index [2, E], edge_attr_seq [T, E, A], prior [N, 4] → y [N, H, 4] (scaled).
Targets (in order): PM2.5, PM10, NO2 (µg/m³) and AQI, each divided by TARGET_SCALE, at each forecast
horizon in HORIZONS (hours ahead; 0 = nowcast).

Residual-over-prior head: y = Softplus(softplus⁻¹(prior) + Δ). The last layer is zero-initialised, so an
untrained model reproduces the IDW prior exactly and training only has to learn the correction
(wind/road/temporal effects and future evolution) — a large accuracy and stability gain.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

TARGETS = ("pm25", "pm10", "no2", "aqi")
TARGET_SCALE = torch.tensor([100.0, 200.0, 100.0, 200.0])
HORIZONS = (0, 1, 3, 6, 12, 24)


@dataclass
class ModelConfig:
    in_dim: int
    edge_dim: int = 4
    hidden: int = 48
    heads: int = 2
    gat_layers: int = 2
    tf_layers: int = 2
    tf_heads: int = 4
    seq_len: int = 12
    dropout: float = 0.1
    out_dim: int = 4
    horizons: tuple = HORIZONS

    def to_dict(self) -> dict:
        return asdict(self)


class SinusoidalPE(nn.Module):
    def __init__(self, d: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x [B, T, D]
        return x + self.pe[: x.size(1)].unsqueeze(0)


class SpatialBlock(nn.Module):
    """GATv2Conv(edge_dim) → LayerNorm → GELU → dropout, with residual skip."""

    def __init__(self, d: int, heads: int, edge_dim: int, dropout: float):
        super().__init__()
        assert d % heads == 0
        self.conv = GATv2Conv(d, d // heads, heads=heads, edge_dim=edge_dim, concat=True, dropout=0.0, add_self_loops=True)
        self.norm = nn.LayerNorm(d)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr):
        return h + self.drop(self.act(self.norm(self.conv(h, edge_index, edge_attr))))


class WindAwareSTGNN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden
        self.inp = nn.Sequential(nn.Linear(cfg.in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.edge_proj = nn.Linear(cfg.edge_dim, cfg.edge_dim)
        self.spatial = nn.ModuleList([SpatialBlock(d, cfg.heads, cfg.edge_dim, cfg.dropout) for _ in range(cfg.gat_layers)])
        self.pe = SinusoidalPE(d)
        layer = nn.TransformerEncoderLayer(d, cfg.tf_heads, dim_feedforward=2 * d, dropout=cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, cfg.tf_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, cfg.out_dim * len(cfg.horizons)))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.out_act = nn.Softplus()
        self._ei_cache: dict[tuple, torch.Tensor] = {}

    def _batched_edges(self, edge_index: torch.Tensor, T: int, N: int) -> torch.Tensor:
        key = (T, N, edge_index.shape[1], edge_index.data_ptr())
        if key not in self._ei_cache:
            E = edge_index.shape[1]
            off = (torch.arange(T, device=edge_index.device) * N).repeat_interleave(E)
            self._ei_cache = {key: edge_index.repeat(1, T) + off.unsqueeze(0)}
        return self._ei_cache[key]

    def encode(self, x_seq: torch.Tensor, edge_index: torch.Tensor, edge_attr_seq: torch.Tensor) -> torch.Tensor:
        T, N, F = x_seq.shape
        h = self.inp(x_seq.reshape(T * N, F))
        ei = self._batched_edges(edge_index, T, N)
        ea = self.edge_proj(edge_attr_seq.reshape(-1, edge_attr_seq.shape[-1]))
        for blk in self.spatial:                     # same GATv2 weights for every time step (disjoint batch)
            h = blk(h, ei, ea)
        h = h.reshape(T, N, -1).transpose(0, 1)      # [N, T, D] — sequences are per node
        h = self.temporal(self.pe(h))                # attention only across time, never across nodes
        return h[:, -1]                              # nowcast at the last step [N, D]

    def forward(self, x_seq, edge_index, edge_attr_seq, prior: torch.Tensor | None = None):
        """→ [N, H, out_dim] non-negative (Softplus). `prior` [N, out_dim] scaled; None → zero prior."""
        h = self.encode(x_seq, edge_index, edge_attr_seq)
        delta = self.head(h).view(h.shape[0], len(self.cfg.horizons), self.cfg.out_dim)
        if prior is None:
            prior = torch.full((h.shape[0], self.cfg.out_dim), 0.3, device=h.device)
        base = inverse_softplus(prior.clamp_min(1e-3)).unsqueeze(1)
        return self.out_act(base + delta)


def inverse_softplus(y: torch.Tensor) -> torch.Tensor:
    return y + torch.log(-torch.expm1(-y))


@torch.no_grad()
def mc_dropout_predict(model: WindAwareSTGNN, x_seq, edge_index, edge_attr_seq, prior=None, n_samples: int = 8):
    """Returns (mean [N,H,4], std [N,H,4]) in physical units using MC dropout."""
    was_training = model.training
    model.train()
    preds = torch.stack([model(x_seq, edge_index, edge_attr_seq, prior) for _ in range(n_samples)]) * TARGET_SCALE
    model.train(was_training)
    return preds.mean(0), preds.std(0)


def confidence_score(dist_km: torch.Tensor, mean_aqi: torch.Tensor, std_aqi: torch.Tensor, length_km: float = 3.0) -> torch.Tensor:
    """Distance-calibrated × MC-variance confidence in [0.05, 0.99]."""
    dist_term = torch.exp(-dist_km / length_km)
    cv = std_aqi / mean_aqi.clamp_min(1.0)
    return ((0.35 + 0.65 * dist_term) / (1.0 + 4.0 * cv)).clamp(0.05, 0.99)
