"""APScheduler 15-minute ingestion loop (standalone). The FastAPI server runs its own
scheduler (backend/graph_manager.py) that calls the same `run_ingestion_cycle`."""
from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from .etl import IngestionResult, run_ingestion_cycle
from .settings import get_settings

log = logging.getLogger(__name__)
JOB_ID = "aqi_ingestion_15min"


def create_scheduler(job: Callable[[], Awaitable[object]] | None = None, minutes: int | None = None) -> AsyncIOScheduler:
    sched = AsyncIOScheduler(timezone="Asia/Kolkata")
    sched.add_job(job or run_ingestion_cycle, "interval", minutes=minutes or get_settings().refresh_interval_minutes,
                  id=JOB_ID, max_instances=1, coalesce=True, replace_existing=True)
    return sched


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    async def job() -> IngestionResult:
        res = await run_ingestion_cycle()
        log.info("cycle: freshness=%s stations=%d live=%d in %.2fs | %s", res.freshness, len(res.snapshots),
                 len(res.live_snapshots), res.elapsed_s, {k: (v.mode, v.n_records) for k, v in res.statuses.items()})
        return res

    await job()
    sched = create_scheduler(job)
    sched.start()
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(_main())
