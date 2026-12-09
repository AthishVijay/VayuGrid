"""Plain dataclasses passed between connectors, ETL and the graph engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

ValueType = Literal["naqi_subindex", "concentration"]


@dataclass
class RawReading:
    source: str                      # KSPCB | CPCB | OPENAQ | SYNTHETIC
    station_name: str
    pollutant: str                   # canonical: pm25, pm10, no2, so2, co, o3, nh3
    value: float | None              # avg (sub-index or concentration, see value_type)
    value_type: ValueType
    timestamp: datetime              # tz-aware UTC
    lat: float | None = None
    lon: float | None = None
    station_id: str | None = None    # canonical id once matched
    unit: str = "index"
    min_value: float | None = None
    max_value: float | None = None
    period: str = "1h"               # averaging window of the value
    city: str = "Bengaluru"
    state: str = "Karnataka"
    reported_aqi: float | None = None  # AQI printed by the source (cross-check only)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "RawReading":
        d = dict(d)
        d["timestamp"] = datetime.fromisoformat(d["timestamp"])
        return cls(**d)


@dataclass
class FetchStatus:
    source: str
    ok: bool
    n_records: int = 0
    mode: str = "live"               # live | cache | fallback | disabled
    error: str | None = None
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class StationSnapshot:
    """One station's latest normalised state (output of ETL)."""
    station_id: str
    name: str
    source: str                      # KSPCB | CPCB | SYNTHETIC
    lat: float
    lon: float
    timestamp: datetime
    aqi: int | None
    sub_indices: dict[str, float]
    concentrations: dict[str, float]  # µg/m³ (CO mg/m³); estimated from sub-index for CPCB
    value_type: ValueType
    zone: str = ""
    stuck_pollutants: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d
