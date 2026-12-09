# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-09

### Added

- **"Why this AQI?" on the map probe:** every clicked point now lists the facts behind its prediction: nearest
  monitor, wind (incl. whether the point is downwind of that monitor), road class, the assumed traffic profile (labelled
  as not measured), dominant pollutant and confidence. `/api/v1/aqi/point` gains `drivers`, `summary` and these fields.
- **GNN vs IDW comparison:** the probe shows the GNN prediction beside plain inverse-distance weighting of the
  stations (`idw_baseline_aqi`), so you can see where wind and the road network change the answer.
- **Plain-language explanations:** `GET /api/v1/aqi/explain` rewrites those facts in plain words with Gemini when
  `GEMINI_API_KEY` is set (server-side only, key sent in a header, answers cached per segment per rebuild) and falls
  back to the rule-based summary otherwise or on any error. `/health → explainer` reports which is active.
- **Data sources panel:** a Dashboard section with the live status of every input (KSPCB, CPCB, Open-Meteo, CAMS),
  record counts and fetch times, and explicit cards for the assumed traffic profile and the explainer.
- **Ola Maps (Krutrim) basemaps:** Dark and Road use Ola's vector styles (Indian map data) when
  `VITE_OLA_MAPS_API_KEY` is set, including the dashboard mini map. OpenFreeMap / Carto remain the fallback.
- **Health tips panel:** general guidance per AQI category for the clicked point or selected station. Quotes the
  CPCB statement and carries a not-medical-advice disclaimer.
- **Layer provenance:** a legend "Sources" block that labels each layer as observed, estimated or GNN-modelled,
  plus the basemap in use, with timestamps. The legend now shows category names.
- **Traffic experiment:** `ml_core/traffic_experiment.py` with proxy features in `graph_engine/traffic_proxy.py`.
  It is a LOSO ablation of road-proximity and assumed rush-hour features. Result: no detectable improvement (CIs
  include 0), so the served GNN is unchanged. `/health → traffic_input` now says the existing GNN traffic input is
  an assumed profile.

### Changed

- Renamed the dashboard to **VayuGrid · Bengaluru's Air, Live** (header, footer, tab title).
- Dashboard mini map no longer renders blank (its container collapsed to zero height).
- Header nav no longer clips its first and last tabs at laptop widths.
- Satellite basemap is now a hybrid: Esri imagery plus Esri road and place-name overlays, which the "Labels" toggle
  hides. Every basemap works without a key; Ola Maps is an optional upgrade.
- Faint label colour lightened in all three themes to meet WCAG AA contrast.
- Responsive layout: side panels start collapsed under 1024 px, the map-layer controls collapse on phones, and the
  header nav no longer clips.
- Map markers no longer draw over the glass panels.
- README restyled to match the author's other projects, with new screenshots of the v2 interface and a logo.

### Removed

- The experimental Google Maps basemap and Google Air Quality proxy (`backend/google_air_quality.py`). Basemaps
  are now open (OpenFreeMap, Carto, Esri) with optional Ola Maps.

## [1.0.0] - 2026-12-06

### Added

- **Ingestion:** KSPCB monthly CAAQMS PDF parser (2 years, 48,711 daily readings, 11 stations), live
  CPCB feed from data.gov.in without an API key (NAQI sub-indices), and Open-Meteo weather, ERA5 and
  CAMS. Every source degrades gracefully: live → cache → clearly tagged estimate.
- **Road graph:** full-city Bengaluru OSMnx graph subdivided to ≤250 m (17,525 nodes, 22,618
  segments), built once and cached; the dynamic update takes about 34 ms.
- **Model:** WindAwareSTGNN, with wind-aligned GATv2 message passing, a per-node Temporal
  Transformer, a physics-informed loss (advection, diffusion, non-negativity), MC-dropout
  uncertainty, and a multi-horizon forecast (now, +1, +3, +6, +12 and +24 h).
- **Evaluation:** leakage-checked leave-one-station-out protocol and 13 benchmarked models scored
  against real daily KSPCB AQI.
- **API:** FastAPI server with GeoJSON road AQI, point probe, station, wind, trajectory, benchmark
  and health endpoints, refreshed every 15 minutes.
- **Dashboard:** React 19 + MapLibre dashboard with a full-screen map, liquid-glass panels, three
  themes, a NAQI / US EPA AQI switch, forecast horizons and a benchmark explorer.
- **Snapshot export:** a static read-only snapshot with bundled Sentinel-2 satellite tiles.

[2.0.0]: https://github.com/AthishVijay/VayuGrid/releases/tag/v2.0.0
