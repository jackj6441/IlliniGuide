"""Send a small share of the requests to a new version, and stop by itself.

Pure code, like ``policy``. The router asks ``group`` where a request belongs and
reports every attempt with ``record``. The new version is compared with the old one
over the same minutes, not with a fixed limit: a slow afternoon or a client that
sends broken requests hits both. "The same minutes" means every attempt of the old
version since the oldest one of the new version that still counts. With a window of
500 for the old version, it forgot a load peak that the new one, with its 5% share,
still remembered: equally good versions were stopped after every peak.

"Stop" and "pass" need different evidence. Failures of 1% rarely stand out among the last
100 attempts, and a real vLLM with a known bug was called passed twice that way, with
all ten failures on the new version. So ``passed`` looks at the whole rollout, and a
version that fails more often than the old one there is ``doubtful``: it keeps its
share and a person decides.

What this can see: failures, refused requests, hangs, a much slower first byte.
What it can't: an answer that is fast and wrong. That is the job of
``scripts.upgrade_gate``, before the rollout.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from math import comb, exp, lgamma
from statistics import median
from typing import Any

STABLE, CANARY = "stable", "canary"
WINDOW = 100  # latest attempts of the new version that count
MIN_OLD = 100  # of the old version, even if they are older than that
MAX_OLD = 20_000  # memory limit; at a share of 0.5% this is still the same time span
ENOUGH = 300  # attempts after which a version that was not stopped has passed
MIN_FAILURES = 3
# Stop when this many failures would be this unlikely for an equally good version. A fixed
# margin ("5 points worse") stopped 96% of equally good versions within 500 attempts
# at 3% failures: the check runs after every attempt, so chance gets many tries.
MAX_CHANCE = 0.0003
# Below this chance, over the whole rollout, it has not passed either. Far less strict
# than MAX_CHANCE: a wrong doubt costs a look at the logs, a wrong stop costs the rollout.
# 5% is for a single look. An equally good version is in doubt at some moment within
# 1,000 attempts in about 13% of the rollouts.
DOUBT_CHANCE = 0.05
MIN_DOUBT_FAILURES = 2  # with 5% of the traffic, a single failure is already below it
MIN_FAILURE_RATE = 0.01  # so many are never a reason to stop
MIN_TIMES = 20
MAX_SLOWDOWN = 2.0  # of the median time to the first byte
MIN_EXTRA_S = 0.2  # and at least this much: 10 ms instead of 4 ms stopped a good version in kind


# worked, seconds to the first byte, conversation, number (over both versions)
Attempt = tuple[bool, float | None, bytes, int]


def _results() -> dict[str, deque[Attempt]]:
    return {STABLE: deque(maxlen=MAX_OLD), CANARY: deque(maxlen=WINDOW)}


def _much_slower(new_s: float, old_s: float) -> bool:
    return new_s > MAX_SLOWDOWN * old_s and new_s - old_s > MIN_EXTRA_S


def chance(failed: int, attempts: int, rate: float) -> float:
    """Probability of at least this many failures (binomial tail)."""
    return 1 - sum(comb(attempts, k) * rate**k * (1 - rate) ** (attempts - k) for k in range(failed))


def chance_if_equal(failed: int, attempts: int, old_failed: int, old_attempts: int) -> float:
    """Probability that at least this many of all the failures fall on the new version
    when both are equally good (Fisher's exact test, one-sided).

    Unlike ``chance`` it knows that the rate of the old version is measured too. With
    half of the traffic on each version that rate comes from about 100 attempts, and
    taking it as exact stopped 29% of equally good versions at 7% failures."""
    def ln_comb(n: int, k: int) -> float:
        return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

    failures = failed + old_failed
    ways = ln_comb(attempts + old_attempts, failures)
    expected = failures * attempts / max(1, attempts + old_attempts)
    total = 0.0
    for k in range(max(failed, failures - old_attempts), min(attempts, failures) + 1):
        term = exp(ln_comb(attempts, k) + ln_comb(old_attempts, failures - k) - ways)
        total += term
        # Past the expected number the terms only shrink. After weeks there are
        # thousands of them, and this runs between the requests of the router.
        if k > expected and term < 1e-9:
            break
    return total


@dataclass
class Canary:
    share: float
    stopped: str = ""  # the reason, once rolled back
    judged: int = 0  # attempts of the new version so far
    # False while the new version has no healthy server. What the old one does then has
    # no counterpart: a peak before such a gap would look like the new version's fault.
    up: bool = True
    results: dict[str, deque[Attempt]] = field(default_factory=_results)
    # The whole rollout, for ``passed``: attempts, and the conversations that failed.
    attempts: dict[str, int] = field(default_factory=lambda: {STABLE: 0, CANARY: 0})
    failures: dict[str, set[bytes | int]] = field(default_factory=lambda: {STABLE: set(), CANARY: set()})
    doubtful: bool = False  # more failures over the whole rollout than an equally good version would have
    _number: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.share <= 1:
            raise ValueError("the canary share must be between 0 and 1")

    @property
    def passed(self) -> bool:
        """Seen often enough, not stopped, and not failing more often than the old one.
        A failure after this can take it back. Failures of the old version never expire
        here: an outage of it can hide a bug of the new one."""
        return bool(self.share) and not self.stopped and self.judged >= ENOUGH and not self.doubtful

    def _in_doubt(self) -> bool:
        new, old = len(self.failures[CANARY]), len(self.failures[STABLE])
        tried, old_tried = self.attempts[CANARY], self.attempts[STABLE]
        if self.stopped or self.judged < ENOUGH or new < MIN_DOUBT_FAILURES or new * old_tried <= old * tried:
            return False
        return chance_if_equal(new, tried, old, old_tried) < DOUBT_CHANCE

    @staticmethod
    def conversation(body: dict[str, Any]) -> bytes:
        """The same up to the first user message: all calls of one agent turn. Our app
        writes the first question differently from the second turn on, so a longer
        conversation counts as two."""
        start: list[Any] = []
        for message in body.get("messages") or []:
            start.append(message)
            if message.get("role") == "user":
                break
        return hashlib.blake2b(json.dumps(start, sort_keys=True).encode(), digest_size=8).digest()

    def group(self, conversation: bytes) -> str:
        """One version for all its calls: that is where their KV cache is."""
        if self.stopped or not self.share:
            return STABLE
        return CANARY if int.from_bytes(conversation) < self.share * 2**64 else STABLE

    def record(self, group: str, ok: bool, first_byte_s: float | None = None, conversation: bytes = b"") -> str:
        """Returns the reason when this attempt ends the canary, else ""."""
        if not self.share or self.stopped or (group == STABLE and not self.up):
            return ""
        # A client that repeats one bad request meets the same version each time.
        # The binomial test needs independent attempts, so it counts once.
        if not ok and conversation and any(not worked and conversation == other for worked, _, other, _ in self.results[group]):
            return ""
        self._number += 1
        if ok or not conversation or conversation not in self.failures[group]:
            self.attempts[group] += 1
        if not ok:
            self.failures[group].add(conversation or self._number)
        self.results[group].append((ok, first_byte_s, conversation, self._number))
        new, old = self.results[CANARY], self.results[STABLE]
        since = new[0][3] if new else self._number
        while len(old) > MIN_OLD and old[0][3] < since:
            old.popleft()
        if group == CANARY:
            self.judged += 1
            self.stopped = self._problem()
            self.doubtful = self._in_doubt()
        return self.stopped

    def record_left(self, group: str, waited_s: float, conversation: bytes = b"") -> str:
        """The client gave up before the first byte. That proves slowness only when it
        waited much longer than normal: people also close pages."""
        times = self._times(STABLE)
        if len(times) < MIN_TIMES or not _much_slower(waited_s, median(times)):
            return ""
        return self.record(group, True, waited_s, conversation)  # it would have taken at least this long

    def _times(self, group: str) -> list[float]:
        return [t for ok, t, *_ in self.results[group] if ok and t is not None]

    def _problem(self) -> str:
        new, old = self.results[CANARY], self.results[STABLE]
        failed = sum(not ok for ok, *_ in new)
        if failed >= MIN_FAILURES and chance(failed, len(new), MIN_FAILURE_RATE) < MAX_CHANCE:
            old_failed = sum(not ok for ok, *_ in old)
            # Right after the start the old version has shown little. Until then assume the
            # normal rate for the rest: three failures out of three must stop a rollout.
            unseen = max(0, MIN_OLD - len(old))
            if chance_if_equal(failed, len(new), old_failed + round(unseen * MIN_FAILURE_RATE), len(old) + unseen) < MAX_CHANCE:
                return f"{failed} of the last {len(new)} attempts failed, {100 * old_failed / max(1, len(old)):.0f}% on the old version"
        new_times, old_times = self._times(CANARY), self._times(STABLE)
        if min(len(new_times), len(old_times)) >= MIN_TIMES and _much_slower(median(new_times), median(old_times)):
            return f"median first byte after {median(new_times):.2f} s, {median(old_times):.2f} s on the old version"
        return ""
