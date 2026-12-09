"""Async engine/session factory. SQLite (aiosqlite) when USE_LOCAL_DEV_DB=true, else TimescaleDB."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Iterable

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from .models import AQIReading, Base, Station
from .schemas import RawReading
from .settings import get_settings
from .stations import REGISTRY

log = logging.getLogger(__name__)
_engines: dict[str, AsyncEngine] = {}


def get_engine(url: str | None = None) -> AsyncEngine:
    url = url or get_settings().database_url
    if url not in _engines:
        _engines[url] = create_async_engine(url, future=True, pool_pre_ping=True)
    return _engines[url]


def session_factory(url: str | None = None) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(url), expire_on_commit=False)


async def init_db(url: str | None = None) -> None:
    eng = get_engine(url)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if eng.dialect.name == "postgresql":
            try:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb"))
                await conn.execute(text("SELECT create_hypertable('aqi_readings', 'timestamp', if_not_exists => TRUE, migrate_data => TRUE)"))
            except Exception as exc:  # noqa: BLE001
                log.warning("TimescaleDB hypertable setup skipped: %s", exc)
    async with session_factory(url)() as s:
        await upsert_stations(s)


def _insert(dialect: str):
    return pg_insert if dialect == "postgresql" else sqlite_insert


async def upsert_stations(session: AsyncSession, extra: Iterable[dict] = ()) -> None:
    now = datetime.now(timezone.utc)
    rows = [{"station_id": s.station_id, "name": s.name, "operator": s.operator, "lat": s.lat, "lon": s.lon,
             "zone": s.zone, "updated_at": now} for s in REGISTRY] + [dict(r, updated_at=now) for r in extra]
    if not rows:
        return
    ins = _insert(session.bind.dialect.name)(Station).values(rows)
    stmt = ins.on_conflict_do_update(index_elements=["station_id"], set_={"lat": ins.excluded.lat, "lon": ins.excluded.lon, "updated_at": ins.excluded.updated_at})
    await session.execute(stmt)
    await session.commit()


async def persist_readings(session: AsyncSession, readings: Iterable[RawReading], stuck: set[tuple[str, str]] | None = None) -> int:
    """Idempotent insert (duplicates on the composite PK are ignored). Returns rows attempted."""
    stuck = stuck or set()
    rows = []
    for r in readings:
        if r.station_id is None:
            continue
        rows.append({
            "station_id": r.station_id, "source": r.source, "pollutant": r.pollutant, "value_type": r.value_type,
            "timestamp": r.timestamp, "value": r.value, "unit": r.unit, "min_value": r.min_value,
            "max_value": r.max_value, "period": r.period, "stuck": (r.station_id, r.pollutant) in stuck, "interpolated": False,
        })
    if not rows:
        return 0
    ins = _insert(session.bind.dialect.name)
    for i in range(0, len(rows), 500):
        await session.execute(ins(AQIReading).values(rows[i:i + 500]).on_conflict_do_nothing())
    await session.commit()
    return len(rows)


async def recent_values(session: AsyncSession, station_id: str, pollutant: str, n: int = 4) -> list[float | None]:
    q = (select(AQIReading.value).where(AQIReading.station_id == station_id, AQIReading.pollutant == pollutant)
         .order_by(AQIReading.timestamp.desc()).limit(n))
    return [v for (v,) in (await session.execute(q)).all()]
