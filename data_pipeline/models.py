"""SQLAlchemy 2.0 ORM: stations + aqi_readings (TimescaleDB hypertable in Postgres mode)."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Index, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Station(Base):
    __tablename__ = "stations"
    station_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160))
    operator: Mapped[str] = mapped_column(String(16), default="")
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    zone: Mapped[str] = mapped_column(String(32), default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class AQIReading(Base):
    """Long-format readings. Composite PK includes `timestamp` (required for hypertables)."""
    __tablename__ = "aqi_readings"
    station_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(String(16), primary_key=True)        # KSPCB | CPCB | OPENAQ | SYNTHETIC
    pollutant: Mapped[str] = mapped_column(String(8), primary_key=True)
    value_type: Mapped[str] = mapped_column(String(16), primary_key=True)    # naqi_subindex | concentration
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit: Mapped[str] = mapped_column(String(8), default="")
    min_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    period: Mapped[str] = mapped_column(String(16), default="1h")
    stuck: Mapped[bool] = mapped_column(Boolean, default=False)
    interpolated: Mapped[bool] = mapped_column(Boolean, default=False)

    __table_args__ = (Index("ix_aqi_readings_station_ts", "station_id", "timestamp"),)
