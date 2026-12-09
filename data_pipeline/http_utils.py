"""Shared async HTTP helper: retries with exponential backoff, TLS fallback, timeouts."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)
# data.gov.in stalls (ReadTimeout) any User-Agent containing "httpx" (verified 2026-12-05) — keep it out.
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) bengaluru-aqi/0.2 (+research)"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    pass


async def get_with_retries(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    retries: int = 3,
    backoff: float = 1.0,
    allow_insecure_fallback: bool = False,
    client: httpx.AsyncClient | None = None,
) -> httpx.Response:
    """GET with exponential backoff (backoff * 2**attempt). Raises FetchError when exhausted."""
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    last_exc: Exception | None = None
    verify = True
    for attempt in range(retries):
        own = client is None
        c = client or httpx.AsyncClient(timeout=timeout, follow_redirects=True, verify=verify)
        try:
            resp = await c.get(url, params=params, headers=hdrs, timeout=timeout)
            if resp.status_code in RETRYABLE_STATUS:
                last_exc = FetchError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                retry_after = resp.headers.get("retry-after")
                if resp.status_code == 429 and attempt == retries - 1:
                    break
                delay = float(retry_after) if retry_after and retry_after.isdigit() else backoff * 2**attempt
                await asyncio.sleep(min(delay, 10.0))
                continue
            resp.raise_for_status()
            return resp
        except httpx.ConnectError as exc:
            last_exc = exc
            if allow_insecure_fallback and verify and "SSL" in str(exc).upper():
                log.warning("TLS verification failed for %s; retrying without verification", url)
                verify = False
                continue
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
        finally:
            if own:
                await c.aclose()
        if attempt < retries - 1:
            await asyncio.sleep(backoff * 2**attempt)
    raise FetchError(f"GET {url} failed after {retries} attempts: {type(last_exc).__name__}: {last_exc}")
