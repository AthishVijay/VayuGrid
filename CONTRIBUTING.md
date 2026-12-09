# Contributing to VayuGrid

Thanks for your interest in improving VayuGrid! Bug reports, ideas and pull requests are all welcome.

## Getting started

```bash
git clone https://github.com/AthishVijay/VayuGrid.git
cd VayuGrid
mise install                                   # Python 3.12 (mise.toml)
mise exec -- python -m venv .venv
.venv/bin/pip install -r requirements.txt      # CPU torch + pure-PyTorch torch-geometric
cp .env.example .env
./scripts/dev.sh                               # FastAPI :8000 + Vite :5173
```

No API keys or Docker are needed for development: the default `USE_LOCAL_DEV_DB=true` uses SQLite and
an in-memory cache.

## Ground rules

- **NAQI unit discipline.** data.gov.in values are NAQI **sub-indices** (`value_type="naqi_subindex"`);
  never run concentration breakpoints on them. Only raw `concentration` readings (KSPCB PDFs, OpenAQ)
  go through `data_pipeline/naqi.py`.
- **No guessed endpoints.** The KSPCB scraper follows what was observed live in `docs/kspcb_discovery.md`.
- **The static graph is built once.** The 15-minute loop only updates dynamic tensors (AQI, wind,
  traffic). Never re-download or re-subdivide OSM inside the loop.
- **No leakage in evaluation.** In LOSO, the held-out station is masked from both input features and
  the loss, and scalers are fitted on training folds only.
- **Pure-PyTorch PyG.** Do not add `torch-scatter`, `torch-sparse` or `pyg-lib`.
- **Report results honestly.** Benchmark changes must use the same folds and evaluation hours for
  every model.

## Tests

```bash
.venv/bin/pytest -q                    # full suite (includes live network tests)
.venv/bin/pytest -q -m "not network"   # offline suite, as run in CI
cd frontend && npm run build
```

CI runs the offline suite and the frontend build on every push and pull request. Please add tests
for new behaviour.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Make focused commits with clear messages.
3. Make sure the tests and build pass, and update the README / CHANGELOG for user-facing changes.
4. Open a pull request describing what changed and why.
