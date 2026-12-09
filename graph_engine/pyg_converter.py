"""PyTorch Geometric export: Data(x, edge_index, edge_attr, station_mask, node_coords).

`FeatureScaler` must be fitted on TRAINING-fold data only (see ml_core/train_loso.py)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

from .edge_builder import edge_attributes
from .layer_injector import DYNAMIC_FEATURES, DynamicLayers
from .road_graph import STATIC_FEATURES, StaticGraph

NODE_FEATURES = STATIC_FEATURES + DYNAMIC_FEATURES
# features that should NOT be standardised (binary / already bounded)
NO_SCALE = {"station_mask", "hour_sin", "hour_cos", "doy_sin", "doy_cos", "weekend", *[f for f in STATIC_FEATURES if f.startswith("class_")]}


@dataclass
class FeatureScaler:
    mean: torch.Tensor | None = None
    std: torch.Tensor | None = None

    def fit(self, x: torch.Tensor | np.ndarray, obs_mask: torch.Tensor | np.ndarray | None = None) -> "FeatureScaler":
        """Fit per-feature mean/std. For *_obs columns statistics come only from observed rows."""
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1, len(NODE_FEATURES))
        mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
        if obs_mask is not None:
            m = torch.as_tensor(obs_mask).reshape(-1).bool()
            if m.any():
                for c in ("pm25_obs", "pm10_obs", "no2_obs"):
                    j = NODE_FEATURES.index(c)
                    mean[j], std[j] = x[m, j].mean(), x[m, j].std().clamp_min(1e-6)
        for name in NO_SCALE:
            j = NODE_FEATURES.index(name)
            mean[j], std[j] = 0.0, 1.0
        self.mean, self.std = mean, std
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean is None:
            return x
        out = (x - self.mean) / self.std
        # unobserved nodes keep 0 in *_obs columns (masked), not -mean/std
        mask_col = NODE_FEATURES.index("station_mask")
        obs = x[..., mask_col] > 0.5
        for c in ("pm25_obs", "pm10_obs", "no2_obs"):
            j = NODE_FEATURES.index(c)
            out[..., j] = torch.where(obs, out[..., j], torch.zeros_like(out[..., j]))
        return out

    def state_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, d: dict) -> "FeatureScaler":
        return cls(d.get("mean"), d.get("std"))


def node_features(graph: StaticGraph, dyn: DynamicLayers, nodes=None) -> torch.Tensor:
    static = graph.raw["static_x"] if nodes is None else graph.raw["static_x"][torch.as_tensor(nodes)]
    return torch.cat([static, torch.from_numpy(dyn.features)], dim=1)


def to_pyg(graph: StaticGraph, dyn: DynamicLayers, scaler: FeatureScaler | None = None) -> Data:
    x = node_features(graph, dyn)
    if scaler is not None:
        x = scaler.transform(x)
    ea = edge_attributes(graph.edge_index, graph.node_xy, graph.raw["edge_road_flag"], dyn.wind_uv)
    ll = graph.raw["node_lonlat"].to(torch.float32)
    return Data(x=x, edge_index=graph.edge_index, edge_attr=ea, station_mask=torch.from_numpy(dyn.station_mask),
                node_coords=torch.stack([ll[:, 1], ll[:, 0]], dim=1), num_nodes=graph.num_nodes)
