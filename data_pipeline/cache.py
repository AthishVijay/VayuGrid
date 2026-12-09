"""Latest-snapshot cache: in-memory TTL (local dev) or Redis (USE_LOCAL_DEV_DB=false)."""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from .settings import get_settings

log = logging.getLogger(__name__)


class TTLCache:
    def __init__(self) -> None:
        self._d: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    async def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._d.get(key)
            if not item:
                return None
            exp, val = item
            if exp and exp < time.monotonic():
                self._d.pop(key, None)
                return None
            return val

    async def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        with self._lock:
            self._d[key] = ((time.monotonic() + ttl) if ttl else 0.0, value)


class RedisCache:
    def __init__(self, url: str) -> None:
        import redis.asyncio as aioredis
        self._r = aioredis.from_url(url, decode_responses=True)

    async def get(self, key: str) -> Any | None:
        try:
            v = await self._r.get(key)
            return json.loads(v) if v else None
        except Exception as exc:  # noqa: BLE001
            log.warning("redis get failed: %s", exc)
            return None

    async def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        try:
            await self._r.set(key, json.dumps(value, default=str), ex=int(ttl) if ttl else None)
        except Exception as exc:  # noqa: BLE001
            log.warning("redis set failed: %s", exc)


_cache: TTLCache | RedisCache | None = None


def get_cache() -> TTLCache | RedisCache:
    global _cache
    if _cache is None:
        s = get_settings()
        _cache = TTLCache() if s.use_local_dev_db else RedisCache(s.redis_url)
    return _cache
