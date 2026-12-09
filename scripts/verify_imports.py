"""Verify every required runtime package imports cleanly inside .venv."""
from __future__ import annotations

import importlib
import sys

PACKAGES = [
    ("torch", "torch"), ("torch-geometric", "torch_geometric"), ("osmnx", "osmnx"),
    ("networkx", "networkx"), ("fastapi", "fastapi"), ("uvicorn", "uvicorn"),
    ("apscheduler", "apscheduler"), ("httpx", "httpx"), ("beautifulsoup4", "bs4"), ("pypdf", "pypdf"),
    ("playwright", "playwright"), ("pandas", "pandas"), ("geopandas", "geopandas"),
    ("pyogrio", "pyogrio"), ("scipy", "scipy"), ("scikit-learn", "sklearn"),
    ("pykrige", "pykrige"), ("sqlalchemy", "sqlalchemy"), ("aiosqlite", "aiosqlite"),
    ("psycopg", "psycopg"), ("redis", "redis"), ("pydantic", "pydantic"),
    ("pydantic-settings", "pydantic_settings"), ("pytest", "pytest"),
    ("pytest-asyncio", "pytest_asyncio"),
]


def main() -> int:
    failed = []
    for pkg, mod in PACKAGES:
        try:
            m = importlib.import_module(mod)
            print(f"OK   {pkg:20s} {getattr(m, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            failed.append(pkg)
            print(f"FAIL {pkg:20s} {exc!r}")
    from torch_geometric.nn import GATv2Conv  # noqa: F401  (pure-PyTorch path)
    print(f"\nPython {sys.version.split()[0]} — {len(PACKAGES) - len(failed)}/{len(PACKAGES)} imported")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
