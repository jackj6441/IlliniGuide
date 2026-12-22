"""Per-client request limits for deployments without nginx in front.

A token bucket per client: ``burst`` requests at once, then ``per_minute``.
State is in process memory, so with N server instances a client can get up to
N times the limit. A shared store (Redis) would make it exact; here the limit
only has to stop one client from using the whole free quota.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable


class RateLimiter:
    def __init__(
        self,
        *,
        per_minute: float,
        burst: int,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if per_minute <= 0 or burst < 1:
            raise ValueError("per_minute must be > 0 and burst >= 1")
        self._refill_per_s = per_minute / 60
        self._burst = burst
        self._max_clients = max_clients
        self._clock = clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def retry_after(self, client: str) -> float:
        """Take one token. 0 means allowed, otherwise seconds until the next."""
        now = self._clock()
        tokens, updated = self._buckets.pop(client, (float(self._burst), now))
        tokens = min(self._burst, tokens + (now - updated) * self._refill_per_s)
        allowed = tokens >= 1
        self._buckets[client] = (tokens - 1 if allowed else tokens, now)
        if len(self._buckets) > self._max_clients:
            self._buckets.popitem(last=False)  # least recently seen
        return 0.0 if allowed else (1 - tokens) / self._refill_per_s
