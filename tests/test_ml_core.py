"""Gate 3 — WindAwareSTGNN architecture, physics loss, leakage-free LOSO, finite grads,
decreasing loss, checkpoint reload parity."""
import asyncio

import numpy as np
import pytest
import torch
from torch_geometric.nn import GATv2Conv

from data_pipeline.openaq_backfill import load_training_history
from graph_engine.pyg_converter import NODE_FEATURES
from graph_engine.road_graph import load_static_graph
from ml_core.dataset import GraphTimeSeries, prior_from_dyn
from ml_core.model import HORIZONS, ModelConfig, WindAwareSTGNN, confidence_score, mc_dropout_predict
from ml_core.physics_loss import PhysicsWeights, advection_loss, diffusion_loss, nonneg_loss, physics_loss
from ml_core.train_loso import (TrainConfig, assert_no_leakage, load_checkpoint, predict_station, run_loso,
                                sample_subgraph, save_checkpoint, train_model)

FAST = TrainConfig(epochs=3, steps_per_epoch=40, random_seed_nodes=32, seed=3, val_steps=6, eval_stride=6)
H = len(HORIZONS)


@pytest.fixture(scope="module")
def ds():
    g = load_static_graph("dev")
    hist, _ = asyncio.run(load_training_history(g.raw["bbox"], hours=72, n_virtual=7, prefer_live=False))
    return GraphTimeSeries(g, hist)


def live_head(m):
    """The residual head is zero-initialised (starts exactly at the IDW prior); randomise it so
    architecture tests can observe how inputs propagate to the output."""
    torch.manual_seed(1)
    torch.nn.init.normal_(m.head[-1].weight, std=0.5)
    return m


def tiny_graph(n=6):
    ei = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 4, 4, 5], [1, 0, 2, 1, 3, 2, 4, 3, 5, 4]])
    return ei


# ------------------------------------------------------------------ architecture
def test_spatial_layers_are_edge_conditioned_gatv2():
    m = WindAwareSTGNN(ModelConfig(in_dim=len(NODE_FEATURES)))
    convs = [blk.conv for blk in m.spatial]
    assert 2 <= len(convs) <= 3 and all(isinstance(c, GATv2Conv) for c in convs)
    assert all(c.lin_edge is not None for c in convs)          # edge_dim set → edge_attr used
    assert not any(type(mod).__name__ == "SAGEConv" for mod in m.modules())


def test_edge_attr_changes_output():
    torch.manual_seed(0)
    m = live_head(WindAwareSTGNN(ModelConfig(in_dim=5))).eval()
    x = torch.randn(4, 6, 5)
    ea = torch.randn(4, 10, 4)
    ei = tiny_graph()
    with torch.no_grad():
        a = m(x, ei, ea)
        ea2 = ea.clone()
        ea2[..., 3] = -ea2[..., 3]                                # flip wind alignment
        b = m(x, ei, ea2)
    assert not torch.allclose(a, b)


def test_temporal_transformer_is_per_node():
    """Changing node 5's history must not affect node 0 when they are > gat_layers hops apart."""
    torch.manual_seed(0)
    m = live_head(WindAwareSTGNN(ModelConfig(in_dim=5, gat_layers=2))).eval()
    x = torch.randn(6, 6, 5)
    ea = torch.randn(6, 10, 4)
    ei = tiny_graph()
    with torch.no_grad():
        a = m(x, ei, ea)
        x2 = x.clone()
        x2[:, 5] += 10.0
        b = m(x2, ei, ea)
    assert torch.allclose(a[0], b[0], atol=1e-6)          # 5 hops away → untouched (no cross-node attention)
    assert not torch.allclose(a[5], b[5])


def test_output_nonnegative_shape():
    m = WindAwareSTGNN(ModelConfig(in_dim=5)).eval()
    out = m(torch.randn(12, 6, 5) * 50, tiny_graph(), torch.randn(12, 10, 4))
    assert out.shape == (6, H, 4) and (out >= 0).all()


def test_zero_init_head_returns_prior():
    """Untrained model == IDW prior at every horizon (residual learning starts from a sane baseline)."""
    m = WindAwareSTGNN(ModelConfig(in_dim=5)).eval()
    prior = torch.rand(6, 4) + 0.1
    with torch.no_grad():
        out = m(torch.randn(4, 6, 5), tiny_graph(), torch.randn(4, 10, 4), prior)
    assert torch.allclose(out, prior[:, None, :].expand(-1, H, -1), atol=1e-5)


def test_mc_dropout_confidence():
    m = WindAwareSTGNN(ModelConfig(in_dim=5, dropout=0.2))
    mean, std = mc_dropout_predict(m, torch.randn(4, 6, 5), tiny_graph(), torch.randn(4, 10, 4), n_samples=6)
    assert mean.shape == std.shape == (6, H, 4) and (std >= 0).all()
    c_near = confidence_score(torch.tensor([0.1]), torch.tensor([100.0]), torch.tensor([2.0]))
    c_far = confidence_score(torch.tensor([8.0]), torch.tensor([100.0]), torch.tensor([2.0]))
    c_noisy = confidence_score(torch.tensor([0.1]), torch.tensor([100.0]), torch.tensor([40.0]))
    assert 0.05 <= c_far < c_near <= 0.99 and c_noisy < c_near


# ------------------------------------------------------------------ physics loss
def test_physics_terms():
    ei = torch.tensor([[0, 1], [1, 0]])
    ea = torch.tensor([[1.0, 1.0, 0.5, 0.9], [1.0, 1.0, 0.5, -0.9]])   # 0→1 downwind, 1→0 upwind
    smooth = torch.ones(2, 4)
    jump = torch.tensor([[1.0] * 4, [3.0] * 4])
    assert advection_loss(smooth, ei, ea) == 0 and advection_loss(jump, ei, ea) > 0
    assert diffusion_loss(smooth, ei, ea) == 0 and diffusion_loss(jump, ei, ea) > 0
    assert nonneg_loss(torch.tensor([[-1.0, 2.0]])) > 0 and nonneg_loss(smooth) == 0
    total, parts = physics_loss(jump, smooth, torch.tensor([True, False]), ei, ea, PhysicsWeights())
    assert torch.isfinite(total) and set(parts) == {"huber", "advection", "diffusion", "nonneg"}


# ------------------------------------------------------------------ LOSO leakage + training
def test_zero_masking_leakage(ds):
    held = ds.ids[1]
    train_ids = frozenset(ds.ids) - {held}
    tr, ev = ds.split_times()
    sc = ds.fit_scaler(train_ids, tr[::6])
    for t in (tr[0], ev[0], ev[-1]):
        assert assert_no_leakage(ds, held, train_ids, train_ids, t, sc)
    with pytest.raises(AssertionError):
        assert_no_leakage(ds, held, frozenset(ds.ids), train_ids, tr[0], sc)     # leaking inputs is detected
    with pytest.raises(AssertionError):
        assert_no_leakage(ds, held, train_ids, frozenset(ds.ids), tr[0], sc)     # leaking loss is detected


def test_scaler_fitted_without_held_out(ds):
    held = ds.ids[2]
    tr, _ = ds.split_times()
    a = ds.fit_scaler(frozenset(ds.ids) - {held}, tr[::6])
    b = ds.fit_scaler(frozenset(ds.ids), tr[::6])
    j = NODE_FEATURES.index("pm25_obs")
    assert not torch.isclose(a.mean[j], b.mean[j])


def test_subgraph_prediction_parity(ds):
    m = live_head(WindAwareSTGNN(ModelConfig(in_dim=len(NODE_FEATURES)))).eval()
    tr, _ = ds.split_times()
    t = tr[ds.seq_len + 2]
    x, ea, last = ds.window(t, frozenset(ds.ids), None)
    node = ds.sites[0].node
    with torch.no_grad():
        full = m(x, ds.g.edge_index, ea, prior_from_dyn(last))[node]
        sub = sample_subgraph(ds, torch.tensor([node]), m.cfg.gat_layers)
        xs, eas, lasts = ds.window(t, frozenset(ds.ids), None, sub)
        part = m(xs, sub[1], eas, prior_from_dyn(lasts))[int((sub[0] == node).nonzero()[0, 0])]
    assert torch.allclose(full, part, atol=1e-5)


def test_training_finite_grads_decreasing_loss(ds):
    held = ds.ids[0]
    tr, _ = ds.split_times()
    model, scaler, hist = train_model(ds, frozenset(ds.ids) - {held}, tr, FAST, held_out=held)
    assert hist["grads_finite"]
    assert len(hist["epoch_loss"]) == 3 and all(np.isfinite(hist["epoch_loss"]))
    assert hist["epoch_loss"][-1] < hist["epoch_loss"][0]


def test_loso_run_and_checkpoint_reload_parity(ds, tmp_path):
    ck = tmp_path / "best_model.pt"
    res = run_loso(ds.g, ds, FAST, max_folds=2, ckpt_path=ck, metrics_path=tmp_path / "m.json")
    assert res["num_folds"] == 2 and all(f["leakage_check"] == "passed" for f in res["folds"])
    assert np.isfinite(res["pooled"]["rmse"]) and np.isfinite(res["pooled"]["mae"])
    model, scaler, meta = load_checkpoint(ck)
    assert meta["preset"] == "dev" and meta["node_features"] == NODE_FEATURES
    tr, ev = ds.split_times()
    ids = frozenset(ds.ids)
    a = predict_station(model, ds, scaler, ids, ds.ids[0], ev[:3])
    save_checkpoint(tmp_path / "copy.pt", model, scaler, {"preset": "dev"})
    m2, s2, _ = load_checkpoint(tmp_path / "copy.pt")
    b = predict_station(m2, ds, s2, ids, ds.ids[0], ev[:3])
    assert a.shape == (3, H, 4) and np.allclose(a, b, atol=1e-6) and (a >= 0).all()
    assert set(res["pooled_full"]["hourly"]) == {f"h{h}" for h in HORIZONS}
