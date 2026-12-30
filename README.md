<div align="center">

<img src="docs/vayugrid-icon.svg" alt="VayuGrid logo" width="88" height="88">

# VayuGrid

**Bengaluru's air, street by street.**

Real-time hyperlocal air quality for Bengaluru: a wind-aware graph neural network predicts Indian NAQI
for every 250 m of the city's roads, now and up to 24 hours ahead, from live CPCB/KSPCB stations and
open meteorology. No API keys required.

[![CI](https://github.com/AthishVijay/VayuGrid/actions/workflows/ci.yml/badge.svg)](https://github.com/AthishVijay/VayuGrid/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-368bff.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12-3776ab.svg?logo=python&logoColor=white)
![PyTorch Geometric](https://img.shields.io/badge/PyG-GATv2%20%2B%20Transformer-ee4c2c.svg?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61dafb.svg?logo=react&logoColor=white)
![MapLibre](https://img.shields.io/badge/maps-MapLibre%20GL-396cb2.svg)

**[▶ Live demo (read-only snapshot)](https://claude.ai/artifact/JfrDx6eHk8XYuwvLSjXrKv)**

<img src="docs/screenshots/dashboard.png" alt="VayuGrid dashboard: live city AQI, pollutants, wind and mini map" width="860">

</div>

---

## Contents

- [Highlights](#highlights)
- [Results](#results)
- [Screenshots](#screenshots)
- [Quick start](#quick-start-arch-linux--omarchy)
- [Data sources and unit discipline](#data-sources-and-unit-discipline)
- [Why this AQI?](#why-this-aqi)
- [Maps](#maps) · [Health tips](#health-tips) · [Traffic experiment](#traffic-experiment)
- [API](#api) · [Model](#model) · [Frontend](#frontend)
- [Tests](#tests) · [Project structure](#project-structure)
- [Contributing](#contributing) · [License](#license)

## Overview

Live KSPCB + CPCB station data and Open-Meteo meteorology feed a road graph cached once from OSMnx and subdivided to ≤250 m. On that graph a wind-aware GATv2 + per-node Temporal Transformer predicts Indian NAQI AQI for every road segment every 15 minutes. Results are served by FastAPI and drawn with React + MapLibre.

```
KSPCB monthly CAAQMS PDFs ─┐
CPCB data.gov.in (NAQI)  ──┼─► ETL (dedup, stuck, gaps) ─► dynamic tensors ─► WindAwareSTGNN ─► GeoJSON + KD-tree (atomic swap)
Open-Meteo wind / BLH    ──┘                 ▲ cached static OSM graph (.pt)                       │
                                                                                                    ▼
                                                                            FastAPI :8000  ◄──  React/MapLibre :5173
```

## Highlights

- **Hyperlocal:** 22,618 road segments across the city (17,525 graph nodes), each with AQI,
  PM2.5, PM10, NO₂, a confidence score and a 24 h forecast.
- **Real data with no API keys:** the live CPCB feed, 2 years of KSPCB station reports, and Open-Meteo
  weather / CAMS. Every source degrades gracefully, and `/health` reports its mode.
- **Physics-aware graph model:** messages pass along the wind direction (GATv2 with edge features),
  a Transformer runs over each node's history, and the loss adds advection and diffusion terms.
- **Rigorous evaluation:** leave-one-station-out across 11 real stations with programmatic leakage
  checks, against 12 baselines on identical folds.
- **Fast:** the static graph is cached once; each 15-min refresh updates dynamic tensors in about 34 ms.
- **Explainable:** click any point and "Why this AQI?" lists the facts behind the prediction (nearest monitor,
  wind, road class, assumed traffic, dominant pollutant, confidence) next to a plain IDW baseline.
- **Honest provenance:** every station, layer and input says whether it is observed, estimated, assumed or modelled.

## Results

Daily AQI at stations **never seen in training** (LOSO, last 20 % of 2 years, scored against real KSPCB
measurements):

| Model | RMSE ↓ | MAE ↓ | NAQI category accuracy | R² ↑ |
|---|---|---|---|---|
| LightGBM | **25.45** | 20.71 | 46.8 % | 0.06 |
| XGBoost | 25.60 | **20.58** | 51.4 % | 0.05 |
| Ensemble (Ours + LightGBM + Kriging) | 25.91 | 20.75 | 49.8 % | 0.03 |
| Ordinary Kriging | 26.93 | 21.43 | **53.5 %** | -0.05 |
| **Ours (WindAwareSTGNN)** | 28.12 | 22.17 | 48.1 % | -0.14 |
| IDW | 28.26 | 22.23 | 49.5 % | -0.16 |
| LSTM / GRU / Transformer | 28.58 / 28.98 / 30.62 | — | — | -0.18 / -0.22 / -0.36 |
| Static GCN / ST-GCN | 30.03 / 30.90 | — | — | -0.30 / -0.38 |
| Persistence | 36.99 | 29.11 | 41.5 % | -0.98 |

R² near or below zero means a model does no better than predicting the average of the test values. Treat the street-level estimates and the forecasts as experimental.

With only 11 monitoring stations, gradient-boosted trees lead. The graph model beats IDW and every deep
sequence and graph baseline. Most of the remaining error comes from per-site level offsets that no
neighbour-based model can observe. The full 13-model table (8 metrics plus forecast-by-horizon) is in the
dashboard's **Models & Accuracy** view.

## Screenshots

| Live map: every 250 m road segment coloured by predicted NAQI | Point probe with "Why this AQI?" |
|---|---|
| ![Live map with AQI-coloured roads, station rail and inspector](docs/screenshots/live-map.jpg) | ![Point probe: forecast, health advisory and the drivers behind the prediction](docs/screenshots/why-this-aqi.jpg) |

| Monitoring stations | Models & accuracy |
|---|---|
| ![Station table: live CPCB/KSPCB readings vs the model](docs/screenshots/stations.png) | ![13-model leave-one-station-out comparison](docs/screenshots/benchmarks.png) |

## Quick start (Arch Linux / Omarchy)

```bash
git clone https://github.com/AthishVijay/VayuGrid.git && cd VayuGrid
mise install                                   # Python 3.12 (mise.toml)
mise exec -- python -m venv .venv
.venv/bin/pip install -r requirements.txt      # CPU torch + pure-PyTorch torch-geometric
cp .env.example .env
.venv/bin/python scripts/build_graph.py        # one-time OSM graph cache (full-city "bengaluru" preset, main roads)
.venv/bin/python -m ml_core.train_loso --preset bengaluru --epochs 6 --steps 350   # optional: a trained checkpoint ships in ml_core/checkpoints (~1 h CPU to retrain)
.venv/bin/python -m ml_core.benchmarks.run_benchmarks --preset bengaluru           # 13 models + forecast table
./scripts/dev.sh                               # FastAPI :8000 + Vite :5173, Ctrl+C stops both
```

Open http://127.0.0.1:5173 for the dashboard; the API docs are at http://127.0.0.1:8000/docs.

The default `USE_LOCAL_DEV_DB=true` uses SQLite and an in-memory TTL cache, so Docker is not needed. For production storage, run `docker compose up -d` (TimescaleDB/PostGIS + Redis) and set `USE_LOCAL_DEV_DB=false`.

## Data sources and unit discipline

| Source | What it really is | `value_type` | AQI computation |
|---|---|---|---|
| KSPCB (`kspcb.karnataka.gov.in/environmental-monitoring/air`) | Server-rendered Drupal page that links to monthly CAAQMS **PDFs** of 24-h concentrations (no JSON/XHR API; see `docs/kspcb_discovery.md`) | `concentration` | CPCB NAQI breakpoints |
| CPCB via data.gov.in `3b01bcb8-…` | **NAQI sub-indices** (min/avg/max), not µg/m³ | `naqi_subindex` | max sub-index, needing ≥3 pollutants incl. PM2.5 or PM10. Breakpoints are never applied |
| Open-Meteo | wind, BLH, temperature, RH (current + 24 h) | — | — |
| Open-Meteo ERA5 archive | 2 years of hourly historical meteorology (training) | — | — |
| Open-Meteo CAMS air quality | modelled hourly PM2.5/PM10/NO₂ (2 yr history + 48 h forecast), used as model **features** and for the intra-day shape | `concentration` (model) | never shown as a station reading |

**No API keys are needed.** Training data is fully keyless:

- **Real ground truth:** 2 years of KSPCB monthly PDFs, giving 48,711 daily readings at 11 stations.
- **Hourly series:** each real daily mean × the CAMS intra-day shape for that day.
- **Meteorology:** ERA5.

Only the **daily** scores against real KSPCB values are a true accuracy measure. Hourly scores are indicative only, because the hourly shape comes from CAMS and CAMS is also a model input.

If no live station feed is reachable, stations are shown as `ESTIMATED`: the station's real 2-yr monthly climatology × the current CAMS intra-day ratio. This replaces the old `SYNTHETIC` fallback.

Every fetcher degrades gracefully: live → cache → clearly tagged `SYNTHETIC` deterministic dispersion nowcast. `/health` reports the mode of each source.

## Why this AQI?

Clicking anywhere on the live map opens a point probe with the predicted AQI, pollutants, the +1 … +24 h
forecast and the official CPCB health statement. Its **Why this AQI?** block lists the facts behind the number:

- the nearest monitor, its reading (live or estimated) and distance;
- the wind, and whether the point is downwind of that monitor;
- the nearest road segment's class;
- the traffic profile at that hour, labelled as **assumed, not measured**;
- the dominant pollutant and the model's confidence;
- the GNN prediction beside plain inverse-distance weighting (`idw_baseline_aqi`), so you can see where wind and the
  road network change the answer.

**Explain in plain words** calls `GET /api/v1/aqi/explain`. With `GEMINI_API_KEY` set on the server, Gemini rewrites
those facts in everyday language (the key stays server-side and answers are cached per segment per rebuild). Without
a key, or on any error, the rule-based summary is returned. `/health → explainer` reports which one is active. The
Dashboard's **Sources** section shows the live status, record counts and fetch times of every input.

## Maps

Every map runs on MapLibre GL. The AQI layers (GNN roads, station markers, wind, dispersion) draw on top.

| Button | Basemap | Fallback |
|---|---|---|
| **Dark** | Ola Maps `default-dark-standard` when `VITE_OLA_MAPS_API_KEY` is set | OpenFreeMap `dark` (or Mapbox `dark-v11` with `VITE_MAPBOX_TOKEN`) → Carto Dark Matter |
| **Road** | Ola Maps `default-light-standard` when `VITE_OLA_MAPS_API_KEY` is set | OpenFreeMap `liberty` → Carto Positron |
| **Satellite** | Esri World Imagery + Esri road and place-name overlays (hybrid) | none |

- The **Labels** toggle hides vector labels and the Esri satellite overlays.
- **Ola Maps (Krutrim):** create a key in Krutrim Cloud → Ola Maps → Maps Credentials, whitelist your domains there, and put it in `.env` as `VITE_OLA_MAPS_API_KEY` (restart `./scripts/dev.sh`). The key reaches the browser and is appended to `api.olamaps.io` requests by MapLibre's `transformRequest`. The app trims Ola's style before use: it removes a layer that references missing data, and Ola's own branded pins, shop POIs, traffic-signal icons and 3D buildings, so the AQI roads stay readable. If Ola fails (bad key, quota HTTP 429, unlisted domain), the map shows a notice and uses the open basemap.
- The dashboard mini map uses the same Ola style (Carto without a key).
- The legend's **Sources** block says what each visible layer is: *observed* (CPCB live feed or KSPCB report; `EST` marks a climatology estimate), *modelled* by the VayuGrid GNN (nowcast or +N h, with rebuild time), and which basemap is showing. Basemaps carry no AQI values.
- The read-only snapshot uses no remote tiles, except a bundled Sentinel-2 satellite pack.

## Health tips

The **Tips** button in the map's status bar opens practical, non-alarmist guidance for the selected area's AQI
category. It uses the clicked point (GNN prediction) or the selected station (observed reading or estimate), and
the panel says which. On the NAQI scale it also quotes the official CPCB health statement. If the model forecasts a
lower category later, it says so. Tips are general guidance, not medical advice, and the panel says this.

## Traffic experiment

The GNN's existing `traffic` input is an **assumed** profile, not measured traffic: fixed IST rush-hour windows
multiplied by an OSM road-class weight. `/health → traffic_input` says so. To test whether peak-hour traffic near major roads
helps local estimates, `ml_core/traffic_experiment.py` runs a LOSO ablation. It uses LightGBM, the same folds and
the same daily-vs-real-KSPCB score, averaged over 3 seeds, with a 95 % CI from bootstrapping over held-out stations:

| Extra features | Daily AQI RMSE | ΔRMSE [95 % CI] | Stations improved |
|---|---|---|---|
| none (baseline) | 25.90 | — | — |
| distance to trunk/primary road, major-road km within 500 m | 27.65 | +1.75 [−1.07, +4.69] | 4 / 9 |
| + assumed weekday rush-hour indicator and rush-hour × proximity | 26.86 | +0.96 [−1.08, +3.19] | 3 / 9 |

**There is no evidence that these proxies improve accuracy.** Both point estimates are slightly worse, and both CIs
include 0. With 9 scorable stations, the test has little power. The hourly series shape comes from CAMS, so a
rush-hour diurnal effect cannot be validated at all. The served GNN therefore stays unchanged.
A reliable live source would be needed to go further. `graph_engine/layer_injector.py` has an unwired TomTom flow
hook, but the model would have to be retrained on matching historical traffic before using it. Re-run with
`.venv/bin/python -m ml_core.traffic_experiment --preset bengaluru`. Results appear in the **Models & Accuracy** view.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/aqi/geojson` | 250 m road segments (LineString) with AQI, PM2.5/PM10/NO2, NAQI colour, confidence and forecast `aqi_h1 … aqi_h24` |
| `GET /api/v1/aqi/point?lat=&lon=` | point AQI, pollutants, nearest station + distance, health advisory, `forecast[]` for +0/1/3/6/12/24 h, `drivers`, `summary`, `idw_baseline_aqi` |
| `GET /api/v1/aqi/explain?lat=&lon=` | plain-language explanation of a point's prediction (Gemini when configured, rule-based otherwise) |
| `GET /api/v1/aqi/trajectory?station_id=` | the model's direct multi-horizon forecast at the station vs persistence |
| `GET /api/v1/stations` | stations with source tag (KSPCB/CPCB/ESTIMATED/SYNTHETIC), timestamp, model-vs-actual Δ |
| `GET /api/v1/wind/geojson` | wind vector grid |
| `GET /api/v1/benchmarks` | 13-model LOSO comparison (RMSE, MAE, R², MAPE, bias, Pearson r, NAQI category accuracy) + forecast-by-horizon |
| `POST /api/v1/refresh` | manual cycle (one per 60 s; 429 + `Retry-After`) |
| `GET /health` | model mode (gnn / idw_fallback), KSPCB/CPCB counts, per-source status, last rebuild, freshness, `traffic_input`, `explainer` |

## Model

- **Spatial:** 2× `GATv2Conv(edge_dim=4)` with LayerNorm, GELU and residuals over directed road + proximity edges. Edge features are `[dist/250 m, road flag, wind speed, cos θ(edge, wind)]`.
- **Temporal:** a Transformer encoder run per node over `[N, T=12, D]` with sinusoidal positional encoding. It never attends across nodes.
- **Head:** a multi-horizon residual over the IDW prior, `Softplus(softplus⁻¹(prior) + Δ)` → `[N, H=6, 4]`, covering horizons now, +1, +3, +6, +12 and +24 h for [PM2.5, PM10, NO2, AQI].
  - The last layer is zero-initialised, so an untrained model equals IDW exactly.
  - Uncertainty comes from MC dropout, and confidence is calibrated by distance to the nearest station.
- **Features (34):** station IDW, wind, BLH, T and RH, traffic proxy, CAMS PM2.5/PM10/NO₂, hour/day-of-year/weekend cyclic terms, and static road and land-use attributes.
- **Loss:** `Huber + λ₁·advection + λ₂·diffusion + λ₃·non-negativity`.
- **LOSO protocol:**
  - The held-out station is masked from both the inputs and the loss, and each fold asserts this programmatically.
  - Scalers are fitted on training stations only.
  - Evaluation uses the last 20 % of hours, after a 24 h gap, scored every 3rd hour.
  - Early stopping uses a chronological validation block.
- **Benchmarked models (13):**
  - Reference: persistence.
  - Spatial interpolation: IDW, Ordinary Kriging.
  - Machine learning: Random Forest, XGBoost, LightGBM.
  - Deep learning: LSTM, GRU, Transformer.
  - Graph neural networks: Static GCN, ST-GCN, **Ours**.
  - Ensemble.
  - Forecast baselines: climatology, IDW persistence, LightGBM direct multi-horizon.

## Frontend

- **Views:** Dashboard (city AQI, pollutants, wind, forecast, locations, health and data sources, with a mini map),
  Live Map, Stations, Models & Accuracy and Repository, plus a Benchmarks modal and a station search in the top bar.
- **Live Map:** a full-screen MapLibre map with floating panels: status bar and KPIs, station rail, inspector
  (station diagnostics or point probe), forecast-horizon pills, basemap and layer toggles, and a legend. On narrow
  screens the side panels start collapsed.
- **Scales:** Indian NAQI (default) or US EPA AQI, switchable in the top bar and saved in localStorage.
- **Themes:** a light theme by default; **Lights Off** switches to Tokyo Night (Catppuccin Mocha and One Dark Pro are
  also available). The choice is saved in localStorage.
- **Colours:** road and marker colours always use the **official CPCB NAQI hexes**. Severe is maroon `#800000`, not purple.
- **Forecast pills:** these recolour every road by the model's forecast for that horizon.

## Tests

```bash
.venv/bin/pytest -q                 # smoke, data pipeline, graph engine, ML core, API
cd frontend && npm run build
```

## Project structure

```
data_pipeline/   ingestion (KSPCB, CPCB, Open-Meteo, OpenAQ), NAQI / US AQI, ETL, storage, scheduler
graph_engine/    OSMnx road graph (≤250 m), station snapping, wind/traffic layers, PyG conversion
ml_core/         WindAwareSTGNN, physics loss, LOSO training, 12 baselines, benchmarks
backend/         FastAPI app, graph manager (15-min refresh, atomic swaps), schemas
frontend/        React 19 + Vite + Tailwind v4 + MapLibre dashboard
scripts/         graph build, dev launcher, snapshot export, KSPCB discovery
docs/            KSPCB live-discovery notes, screenshots/
tests/           smoke, data pipeline, graph engine, ML core, API
```

## Acknowledgements

- Station data: [KSPCB](https://kspcb.karnataka.gov.in/) and [CPCB](https://cpcb.nic.in/) via
  [data.gov.in](https://data.gov.in/).
- Meteorology and CAMS air quality: [Open-Meteo](https://open-meteo.com/) (ERA5, CAMS; CC BY 4.0).
- Esri World Imagery and reference overlays (satellite basemap).
- Road network: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL), via OSMnx.
- Satellite imagery in the static snapshot: Sentinel-2 cloudless by EOX (CC BY 4.0).

AQI values are model estimates for research and awareness, not an official advisory.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and conventions, and
[SECURITY.md](SECURITY.md) for reporting vulnerabilities. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE) © 2026 Athish Vijay
