"""Physics-aware dispersion loss.

L_total = L_Huber(stations) + λ1·L_advection + λ2·L_diffusion + λ3·L_non-neg

* Advection: downwind edges (cos θ_ij > 0.5), weighted by cos θ_ij × wind speed / (1 + d_ij),
  penalise implausible jumps between upwind node i and downwind node j.
* Diffusion: inverse-distance-weighted graph-Laplacian smoothness over adjacent road segments.
* Non-negativity: squared penalty on negative predictions (the Softplus head makes it ~0,
  the term guards against head changes and is part of the published objective).
Edge attribute layout: [dist_norm, road_flag, wind_speed_norm, wind_cos] (graph_engine.edge_builder).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

DIST, ROAD, WSPD, WCOS = 0, 1, 2, 3


@dataclass
class PhysicsWeights:
    lambda_adv: float = 0.05
    lambda_diff: float = 0.05
    lambda_nonneg: float = 1.0
    huber_delta: float = 0.1
    target_weights: tuple[float, ...] = (1.0, 1.0, 0.5, 1.5)    # pm25, pm10, no2, aqi


def huber_station_loss(pred: torch.Tensor, target: torch.Tensor, sup_mask: torch.Tensor, w: PhysicsWeights) -> torch.Tensor:
    """pred/target [N, K] or [N, H, K] (scaled). sup_mask: [N] bool node mask (ONLY supervised training
    stations) or an element mask with the same shape as pred (missing pollutants / horizons excluded)."""
    if sup_mask.sum() == 0:
        return pred.sum() * 0.0
    K = pred.shape[-1]
    tw = torch.tensor(w.target_weights[:K], dtype=pred.dtype, device=pred.device)
    m = sup_mask if sup_mask.shape == pred.shape else sup_mask.view(-1, *([1] * (pred.dim() - 1))).expand_as(pred)
    l = F.huber_loss(pred, target, delta=w.huber_delta, reduction="none") * tw
    return (l * m).sum() / (m.float() * tw).sum().clamp_min(1e-6)


def advection_loss(pred: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
    cos = edge_attr[:, WCOS]
    down = cos > 0.5
    if down.sum() == 0:
        return pred.sum() * 0.0
    i, j = edge_index[0, down], edge_index[1, down]
    wgt = cos[down] * edge_attr[down, WSPD] / (1.0 + edge_attr[down, DIST])
    jump = (pred[j] - pred[i]).pow(2).mean(dim=1)
    return (wgt * jump).sum() / wgt.sum().clamp_min(1e-6)


def diffusion_loss(pred: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
    road = edge_attr[:, ROAD] > 0.5
    if road.sum() == 0:
        return pred.sum() * 0.0
    i, j = edge_index[0, road], edge_index[1, road]
    wgt = 1.0 / edge_attr[road, DIST].clamp_min(0.05)
    diff = (pred[i] - pred[j]).pow(2).mean(dim=1)
    return (wgt * diff).sum() / wgt.sum()


def nonneg_loss(pred: torch.Tensor) -> torch.Tensor:
    return F.relu(-pred).pow(2).mean()


def physics_loss(pred, target, sup_mask, edge_index, edge_attr, w: PhysicsWeights | None = None) -> tuple[torch.Tensor, dict]:
    """Multi-horizon pred [N, H, K]: Huber over all supervised horizons; physics terms on the nowcast (H=0)."""
    w = w or PhysicsWeights()
    now = pred[:, 0] if pred.dim() == 3 else pred
    parts = {
        "huber": huber_station_loss(pred, target, sup_mask, w),
        "advection": advection_loss(now, edge_index, edge_attr),
        "diffusion": diffusion_loss(now, edge_index, edge_attr),
        "nonneg": nonneg_loss(pred),
    }
    total = parts["huber"] + w.lambda_adv * parts["advection"] + w.lambda_diff * parts["diffusion"] + w.lambda_nonneg * parts["nonneg"]
    return total, {k: float(v.detach()) for k, v in parts.items()}
