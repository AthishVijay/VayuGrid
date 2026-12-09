import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_python_version():
    assert sys.version_info[:2] in {(3, 11), (3, 12)}


def test_verify_imports_script():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_imports.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_no_compiled_pyg_extensions():
    for mod in ("torch_scatter", "torch_sparse", "pyg_lib"):
        assert importlib.util.find_spec(mod) is None, f"{mod} must not be installed"


def test_packages_and_layout():
    for pkg in ("data_pipeline", "graph_engine", "ml_core", "backend"):
        importlib.import_module(pkg)
    for d in ("data/cache", "docs", "scripts", "frontend", "ml_core/checkpoints", "ml_core/benchmarks"):
        assert (ROOT / d).is_dir()
    assert (ROOT / "docs" / "kspcb_discovery.md").stat().st_size > 1000


def test_settings_default_local_db():
    from data_pipeline.settings import Settings
    s = Settings()
    assert s.use_local_dev_db is True
    assert s.database_url.startswith("sqlite+aiosqlite:///")


def test_gatv2_forward_with_edge_attr():
    import torch
    from torch_geometric.nn import GATv2Conv
    conv = GATv2Conv(4, 8, heads=2, edge_dim=3)
    x = torch.randn(5, 4)
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    out = conv(x, ei, torch.randn(4, 3))
    assert out.shape == (5, 16) and torch.isfinite(out).all()
