"""Pydantic v2 response schemas."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LineStringGeometry(BaseModel):
    type: Literal["LineString"] = "LineString"
    coordinates: list[list[float]] = Field(min_length=2)


class PointGeometry(BaseModel):
    type: Literal["Point"] = "Point"
    coordinates: list[float] = Field(min_length=2, max_length=2)


class SegmentProperties(BaseModel):
    segment_id: int
    aqi: int
    pm25: float
    pm10: float
    no2: float
    naqi_band: str
    color: str
    confidence: float = Field(ge=0, le=1)
    road_class: str
    name: str = ""
    aqi_h1: int | None = None
    aqi_h3: int | None = None
    aqi_h6: int | None = None
    aqi_h12: int | None = None
    aqi_h24: int | None = None
    us_aqi: int | None = None          # US EPA AQI (display switch); NAQI stays the primary value
    us_aqi_h1: int | None = None
    us_aqi_h3: int | None = None
    us_aqi_h6: int | None = None
    us_aqi_h12: int | None = None
    us_aqi_h24: int | None = None


class SegmentFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    geometry: LineStringGeometry
    properties: SegmentProperties


class GeoJSONMetadata(BaseModel):
    rebuilt_at: str
    model_mode: str
    preset: str
    wind_speed_ms: float
    wind_from_deg: float
    data_freshness: str
    num_segments: int
    horizons: list[int] = [0]
    cams: str = "disabled"


class SegmentCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[SegmentFeature]
    metadata: GeoJSONMetadata


class Pollutants(BaseModel):
    pm25: float
    pm10: float
    no2: float


class NearestStation(BaseModel):
    station_id: str
    name: str
    source: str
    distance_km: float
    aqi: int | None
    us_aqi: int | None = None
    timestamp: str
    lat: float | None = None
    lon: float | None = None


class Driver(BaseModel):
    kind: str
    label: str
    detail: str


class PointResponse(BaseModel):
    lat: float
    lon: float
    aqi: int
    us_aqi: int | None = None
    naqi_band: str
    color: str
    pollutants: Pollutants
    confidence: float = Field(ge=0, le=1)
    advisory: str
    nearest_station: NearestStation | None
    segment_id: int | None
    node_distance_m: float | None
    within_graph: bool
    model_mode: str
    rebuilt_at: str
    forecast: list[dict] = []
    idw_baseline_aqi: int | None = None
    wind_speed_ms: float | None = None
    wind_from_deg: float | None = None
    road_class: str | None = None
    road_name: str | None = None
    traffic_proxy: float | None = None
    dominant_pollutant: str | None = None
    dominant_sub_index: float | None = None
    drivers: list[Driver] = []
    summary: str = ""


class ExplainResponse(BaseModel):
    lat: float
    lon: float
    aqi: int
    naqi_band: str
    provider: Literal["gemini", "rules"]
    text: str
    drivers: list[Driver]
    rebuilt_at: str


class StationOut(BaseModel):
    station_id: str
    name: str
    source: Literal["KSPCB", "CPCB", "ESTIMATED", "SYNTHETIC", "OFFLINE"]
    operator: str | None = None        # agency running the station (CPCB / KSPCB), independent of data source
    lat: float
    lon: float
    zone: str
    timestamp: str
    value_type: Literal["naqi_subindex", "concentration"]
    aqi: int | None
    us_aqi: int | None = None
    naqi_band: str | None
    color: str
    pm25: float | None
    pm10: float | None
    no2: float | None
    sub_indices: dict[str, float]
    predicted_aqi: int | None
    predicted_us_aqi: int | None = None
    delta: int | None
    is_live: bool
    stuck_pollutants: list[str] = []


class WindProperties(BaseModel):
    speed_ms: float
    from_deg: float
    to_deg: float
    u: float
    v: float


class WindFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    geometry: PointGeometry
    properties: WindProperties


class WindCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[WindFeature]
    metadata: dict


class BenchmarkRow(BaseModel):
    id: str
    model: str
    rmse: float | None
    mae: float | None
    r2: float | None
    notes: str = ""
    family: str = ""
    mape: float | None = None
    bias: float | None = None
    pearson_r: float | None = None
    category_acc: float | None = None
    hourly_rmse: float | None = None
    hourly_r2: float | None = None


class BenchmarksResponse(BaseModel):
    generated_at: str | None
    num_folds: int
    primary_target: str = "aqi"
    baseline_comparison: list[BenchmarkRow]
    source: str
    primary_metric: str = "daily_real"
    protocol: str = ""
    data_source: str = ""
    eval_hours: int | None = None
    forecast: dict | None = None
    interim: bool = False
    held_out_stations: list[str] = []
    ours_progress: dict | None = None
    traffic_experiment: dict | None = None


class RefreshResponse(BaseModel):
    status: str
    last_rebuild: str
    elapsed_s: float


class HealthResponse(BaseModel):
    status: str
    model_mode: Literal["gnn", "idw_fallback"]
    checkpoint_loaded: bool
    checkpoint_note: str
    graph_preset: str
    num_nodes: int
    num_segments: int
    kspcb_station_count: int
    cpcb_station_count: int
    active_station_count: int
    last_rebuild: str | None
    last_inference_s: float | None
    data_freshness: str
    sources: dict[str, dict]
    horizons: list[int] = [0]
    cams_mode: str = "disabled"
    estimated_station_count: int = 0
    traffic_input: dict = {}
    explainer: Literal["gemini", "rules"] = "rules"
