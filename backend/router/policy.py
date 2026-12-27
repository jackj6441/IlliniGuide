"""Which replica gets a request. Pure code: no HTTP, no clock except in tests.

A replica that already holds the KV cache of a prompt's beginning can skip that
part of the prefill. The router can't see the caches, so it remembers which
prompts it sent where, as a chain of block hashes, like vLLM's own prefix cache.
The memory is a bounded LRU: a guess about the replica's cache, not the truth.
A wrong guess costs time, never correctness.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

BLOCK_CHARS = 512
POLICIES = ("round_robin", "least_loaded", "prefix", "work")


def prompt_text(body: dict[str, Any]) -> str:
    parts = [json.dumps(body.get("tools") or [], sort_keys=True)]
    parts += [json.dumps(m, sort_keys=True, ensure_ascii=False) for m in body.get("messages") or []]
    return "\n".join(parts)


def prefix_hashes(body: dict[str, Any], block_chars: int = BLOCK_CHARS) -> list[bytes]:
    """Hash chain over the prompt; equal hash i means equal text up to block i.

    Tools come first because chat templates render them before the messages.
    Only full blocks count: a half-filled block changes with the next message.
    """
    text = prompt_text(body)
    chain, last = [], str(body.get("model", "")).encode()
    for start in range(0, len(text) - block_chars + 1, block_chars):
        last = hashlib.blake2b(last + text[start : start + block_chars].encode(), digest_size=16).digest()
        chain.append(last)
    return chain


@dataclass
class Replica:
    url: str
    capacity_blocks: int = 4096
    inflight: int = 0
    pending: int = 0  # prompt blocks to compute for requests without a first byte
    healthy: bool = True
    canary: bool = False  # runs the version that is being tried out
    failures: int = 0  # health checks, in a row
    request_failures: int = 0  # in a row
    out_until: float = 0.0  # stalled or failing: no traffic before this time
    must_answer: bool = False  # stalled or failing: /health is not enough to come back
    tokens: float | None = None  # the engine's own token counters, when last read
    _waiting: int = 0  # requests that wait for the replica, not for a slow client
    _silent: float = 0.0  # seconds with work but no output, before _since
    _since: float = 0.0
    seen: OrderedDict[bytes, None] = field(default_factory=OrderedDict, repr=False)

    def began(self, now: float) -> None:
        self.inflight += 1
        self.wait(now)

    def ended(self, now: float) -> None:
        self.inflight -= 1
        self.pause(now)

    def wait(self, now: float) -> None:
        if not self._waiting:
            self._since = now
        self._waiting += 1

    def pause(self, now: float) -> None:
        """The client reads slowly. The replica may have finished long ago."""
        self._waiting -= 1
        if not self._waiting:  # idle time is not silence, but keep what added up
            self._silent += now - self._since

    def made_progress(self, now: float) -> None:
        self._silent, self._since, self.tokens = 0.0, now, None

    def silent_s(self, now: float) -> float:
        """How long it has had work without showing progress."""
        return self._silent + now - self._since if self._waiting else 0.0

    def matched(self, chain: Sequence[bytes]) -> int:
        """How many leading blocks this replica has probably cached."""
        for number, item in enumerate(chain):
            if item not in self.seen:
                return number
        return len(chain)

    def remember(self, chain: Sequence[bytes]) -> None:
        # Last block first: the shared beginning ends up newest and is evicted
        # last. vLLM frees blocks in the same order.
        for item in reversed(chain):
            self.seen[item] = None
            self.seen.move_to_end(item)
        while len(self.seen) > self.capacity_blocks:
            self.seen.popitem(last=False)

    def forget(self) -> None:
        """A restarted replica has an empty cache."""
        self.seen.clear()


@dataclass
class Picker:
    replicas: list[Replica]
    policy: str = "prefix"
    # A replica may hold this times its fair share of the requests in flight.
    # Tight on purpose: in simulation 1.25 loaded the busiest of 8 replicas 16%
    # above the mean, and under overload that cost more than the hits saved.
    load_factor: float = 1.05
    # "work" counts the blocks a replica lacks this many times: a miss costs this
    # request its prefill, and it also fills the cache with a second copy.
    miss_weight: float = 8
    request_weight: float = 21  # and a request in flight for this many (3,000 tokens): it needs decoding and memory too
    capacity_blocks: int = 4096  # of replicas found later
    # Left the service with requests still running. One that comes back (a slow
    # readiness probe) must not look idle, and must keep its memory.
    leaving: list[Replica] = field(default_factory=list)
    _turn: int = 0

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {', '.join(POLICIES)}")
        if self.load_factor < 1:
            raise ValueError("load_factor must be >= 1")

    def update(self, urls: Sequence[str], canary: Sequence[str] = ()) -> None:
        """Follow the set of running servers. A known replica keeps its memory;
        a new one takes no traffic before its first health check."""
        known = {r.url: r for r in (*self.leaving, *self.replicas)}
        # The old address of a canary that is gone may belong to a stable pod now.
        canary = [url for url in canary if url not in urls]
        both = [*urls, *canary]
        self.leaving = [r for url, r in known.items() if r.inflight and url not in both]
        self.replicas = [known.get(url) or Replica(url, self.capacity_blocks, healthy=False) for url in both]
        for replica in self.replicas:  # an address can be used again by another pod
            replica.canary = replica.url in canary

    def full(self, max_inflight: int, canary: bool = False) -> bool:
        """Every replica that would take this request has this many. 0 means no limit."""
        stable = [r for r in self.replicas if not r.canary]
        ready = [r for r in stable if r.healthy]
        if not max_inflight:
            return False
        if canary:  # as in pick(): the new version if it is up, else the old one
            ready = [r for r in self.replicas if r.canary and r.healthy] or ready
        if ready:
            return all(r.inflight >= max_inflight for r in ready)
        # With none healthy, pick() uses them all. Without the limit the queue would
        # then grow until no replica can pass a check: a short fault would never end.
        # "Any", because a dead one stays at zero requests for ever.
        return any(r.inflight >= max_inflight for r in stable)

    def pick(self, chain: Sequence[bytes], exclude: Sequence[Replica] = (), canary: bool = False) -> Replica | None:
        """The replica to use, or None when all were tried. A canary request may
        fall back to the old version, never the other way round: a new version
        must not get more than its share because the old one has trouble."""
        left = [r for r in self.replicas if r not in exclude]
        ready = [r for r in left if r.canary and r.healthy] if canary else []
        left = ready or [r for r in left if not r.canary]
        # When every check fails, the checks are more likely wrong than all
        # replicas dead (an overloaded node, for example): try them anyway.
        usable = [r for r in left if r.healthy] or left
        if not usable:
            return None
        self._turn += 1
        # Rotating the order makes ties fair.
        start = self._turn % len(usable)
        usable = usable[start:] + usable[:start]
        if self.policy == "round_robin":
            return usable[0]
        if self.policy == "least_loaded":
            return min(usable, key=lambda r: r.inflight)
        if self.policy == "work":
            # The prefill in front of this request, its own, and the requests it shares
            # the steps with. For prompts of very different lengths, where a request
            # alone is no fair unit of load.
            return min(usable, key=lambda r: r.pending + self.miss_weight * (len(chain) - r.matched(chain)) + self.request_weight * r.inflight)
        # Affinity alone sends every popular prompt to one replica. The bound
        # makes it spill over ("consistent hashing with bounded loads").
        limit = math.ceil(self.load_factor * (sum(r.inflight for r in usable) + 1) / len(usable))
        # Never empty: the least loaded replica is always below the limit.
        allowed = [r for r in usable if r.inflight < limit]
        return max(allowed, key=lambda r: (r.matched(chain), -r.inflight))
