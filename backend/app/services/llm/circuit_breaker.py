"""Stop calling an LLM server that is down.

Without it, every request during an outage waits for connect timeouts and
retries before the user sees the evidence-only answer. After
``failure_threshold`` consecutive failures the breaker opens and calls fail
immediately; one probe per ``cooldown_s`` tests whether the server is back.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    cooldown_s: float = 15.0
    clock: Callable[[], float] = time.monotonic
    _failures: int = field(default=0, init=False)
    _next_probe_at: float = field(default=0.0, init=False)

    @property
    def is_open(self) -> bool:
        return self._failures >= self.failure_threshold

    def allow(self) -> bool:
        if not self.is_open:
            return True
        now = self.clock()
        if now < self._next_probe_at:
            return False
        # Claim this probe slot. A probe that is cancelled and never reports
        # back only delays the next one by a cooldown; it cannot wedge us.
        self._next_probe_at = now + self.cooldown_s
        return True

    def record_success(self) -> None:
        self._failures = 0

    def record_failure(self) -> None:
        self._failures += 1
        if self.is_open:
            self._next_probe_at = self.clock() + self.cooldown_s
