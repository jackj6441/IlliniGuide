"""Gateway admission control for LLM-backed chat requests.

vLLM never rejects work: when it is saturated, new requests wait in its
queue and *everyone's* TTFT grows (the engine benchmark shows TTFT p99 of
~3 s at 64 concurrent streams on the 16 GB slice). Admission control bounds
the number of chat requests in flight at the gateway. A request that cannot
get a slot within ``queue_timeout_s`` is rejected with HTTP 503 and a
``Retry-After`` hint, so a load balancer or client can back off or go to
another replica while admitted requests keep meeting their latency SLO.

Disabled by default (``CHAT_MAX_INFLIGHT`` unset): the limit should be set
from a measured saturation point, not guessed.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from app.observability.metrics import ADMISSION_INFLIGHT, ADMISSION_REJECTIONS


class OverloadedError(Exception):
    """Raised when a request cannot be admitted before its queue timeout."""

    def __init__(self, retry_after_s: int) -> None:
        super().__init__("chat capacity exhausted; retry later")
        self.retry_after_s = retry_after_s


@dataclass
class AdmissionController:
    max_inflight: int | None
    queue_timeout_s: float = 2.0
    retry_after_s: int = 1
    _semaphore: asyncio.Semaphore | None = field(default=None, init=False, repr=False)
    _inflight: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.max_inflight is not None and self.max_inflight < 1:
            raise ValueError("max_inflight must be >= 1 or None")
        if self.queue_timeout_s < 0:
            raise ValueError("queue_timeout_s must be >= 0")

    @property
    def inflight(self) -> int:
        return self._inflight

    async def acquire(self) -> None:
        if self.max_inflight is None:
            self._enter()
            return
        if self._semaphore is None:
            # Created lazily so the semaphore binds to the serving event loop.
            self._semaphore = asyncio.Semaphore(self.max_inflight)
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self.queue_timeout_s)
        except TimeoutError:
            ADMISSION_REJECTIONS.inc()
            raise OverloadedError(self.retry_after_s) from None
        self._enter()

    def release(self) -> None:
        self._inflight -= 1
        ADMISSION_INFLIGHT.set(self._inflight)
        if self._semaphore is not None:
            self._semaphore.release()

    def _enter(self) -> None:
        self._inflight += 1
        ADMISSION_INFLIGHT.set(self._inflight)

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        await self.acquire()
        try:
            yield
        finally:
            self.release()


def admission_from_env() -> AdmissionController:
    raw = os.getenv("CHAT_MAX_INFLIGHT")
    return AdmissionController(
        max_inflight=int(raw) if raw else None,
        queue_timeout_s=float(os.getenv("CHAT_QUEUE_TIMEOUT_S", "2.0")),
        retry_after_s=int(os.getenv("CHAT_RETRY_AFTER_S", "1")),
    )
