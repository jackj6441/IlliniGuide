"""Send a small share of the requests to a new version, and stop by itself.

Pure code, like ``policy``. The router asks ``group`` where a request belongs and
reports every attempt with ``record``. The new version is compared with the old one
over the same minutes, not with a fixed limit: a slow afternoon or a client that
sends broken requests hits both.

What this can see: failures, refused requests, hangs, a much slower first byte.
What it can't: an answer that is fast and wrong. That is the job of
``scripts.upgrade_gate``, before the rollout.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from math import comb
from statistics import median
from typing import Any

STABLE, CANARY = "stable", "canary"
WINDOWS = {STABLE: 500, CANARY: 100}  # latest attempts that count
MIN_FAILURES = 3
# Stop when this many failures would be this unlikely for the old version. A fixed
# margin ("5 points worse") stopped 95% of equally good versions within 500 attempts
# at 3% failures: the check runs after every attempt, so chance gets many tries.
MAX_CHANCE = 0.0003
MIN_FAILURE_RATE = 0.01  # assumed for the old version when it shows fewer
MIN_TIMES = 20
MAX_SLOWDOWN = 2.0  # of the median time to the first byte


def _results() -> dict[str, deque[tuple[bool, float | None]]]:
    return {group: deque(maxlen=size) for group, size in WINDOWS.items()}


def chance(failed: int, attempts: int, rate: float) -> float:
    """Probability of at least this many failures (binomial tail)."""
    return 1 - sum(comb(attempts, k) * rate**k * (1 - rate) ** (attempts - k) for k in range(failed))


@dataclass
class Canary:
    share: float
    stopped: str = ""  # the reason, once rolled back
    results: dict[str, deque[tuple[bool, float | None]]] = field(default_factory=_results)

    def __post_init__(self) -> None:
        if not 0 <= self.share <= 1:
            raise ValueError("the canary share must be between 0 and 1")

    def group(self, body: dict[str, Any]) -> str:
        """Decided by the first user message, so all calls of one agent turn go to one
        version, where their KV cache is. Our app writes the first question of a
        conversation differently from its second turn on, so there it may switch once."""
        if self.stopped or not self.share:
            return STABLE
        start: list[Any] = []
        for message in body.get("messages") or []:
            start.append(message)
            if message.get("role") == "user":
                break
        digest = hashlib.blake2b(json.dumps(start, sort_keys=True).encode(), digest_size=8).digest()
        return CANARY if int.from_bytes(digest) < self.share * 2**64 else STABLE

    def record(self, group: str, ok: bool, first_byte_s: float | None = None) -> str:
        """Returns the reason when this attempt ends the canary, else ""."""
        if self.stopped:
            return ""
        self.results[group].append((ok, first_byte_s))
        self.stopped = self._problem() if group == CANARY else ""
        return self.stopped

    def _problem(self) -> str:
        new, old = self.results[CANARY], self.results[STABLE]
        failed = sum(not ok for ok, _ in new)
        old_rate = sum(not ok for ok, _ in old) / len(old) if old else 0.0
        if failed >= MIN_FAILURES and chance(failed, len(new), max(old_rate, MIN_FAILURE_RATE)) < MAX_CHANCE:
            return f"{failed} of the last {len(new)} attempts failed, {100 * old_rate:.0f}% on the old version"
        new_times, old_times = ([t for ok, t in rows if ok and t is not None] for rows in (new, old))
        if min(len(new_times), len(old_times)) >= MIN_TIMES and median(new_times) > MAX_SLOWDOWN * median(old_times):
            return f"median first byte after {median(new_times):.2f} s, {median(old_times):.2f} s on the old version"
        return ""
