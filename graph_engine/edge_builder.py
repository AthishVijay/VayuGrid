"""Vectorised directed edge attributes (i → j):
  [d_ij (distance / 250 m), road_flag, wind_speed_i / 10, cos θ_ij]
with cos θ_ij = (e_ij · w_i) / (‖e_ij‖ ‖w_i‖ + ε)  — positive when j is downwind of i."""
from __future__ import annotations

import numpy as np
import torch

EDGE_FEATURES = ["dist_norm", "road_flag", "wind_speed_norm", "wind_cos"]
EPS = 1e-6


def edge_attributes(edge_index: torch.Tensor, node_xy: np.ndarray | torch.Tensor, road_flag: torch.Tensor,
                    wind_uv: np.ndarray | torch.Tensor, seg_m: float = 250.0) -> torch.Tensor:
    xy = torch.as_tensor(node_xy, dtype=torch.float32)
    w = torch.as_tensor(wind_uv, dtype=torch.float32)
    src, dst = edge_index[0], edge_index[1]
    e = xy[dst] - xy[src]                                    # [E, 2] metres
    e_norm = e.norm(dim=1)
    w_i = w[src]
    w_norm = w_i.norm(dim=1)
    cos = (e * w_i).sum(dim=1) / (e_norm * w_norm + EPS)
    cos = cos.clamp(-1.0, 1.0)
    return torch.stack([e_norm / seg_m, road_flag.to(torch.float32), w_norm / 10.0, cos], dim=1)
