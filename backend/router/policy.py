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
POLICIES = ("round_robin", "least_loaded", "prefix", "cost")


def prefix_hashes(body: dict[str, Any]) -> list[bytes]:
    """Hash chain over the prompt; equal hash i means equal text up to block i.

    Tools come first because chat templates render them before the messages.
    Only full blocks count: a half-filled block changes with the next message.
    """
    parts = [json.dumps(body.get("tools") or [], sort_keys=True)]
    parts += [json.dumps(m, sort_keys=True, ensure_ascii=False) for m in body.get("messages") or []]
    text = "\n".join(parts)
    chain, last = [], str(body.get("model", "")).encode()
    for start in range(0, len(text) - BLOCK_CHARS + 1, BLOCK_CHARS):
        last = hashlib.blake2b(last + text[start : start + BLOCK_CHARS].encode(), digest_size=16).digest()
        chain.append(last)
    return chain


@dataclass
class Replica:
    url: str
    capacity_blocks: int = 4096
    inflight: int = 0
    healthy: bool = True
    failures: int = 0  # in a row
    seen: OrderedDict[bytes, None] = field(default_factory=OrderedDict, repr=False)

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
    load_factor: float = 1.25
    # "cost" policy: this many blocks to compute weigh as much as one request
    # already in flight.
    blocks_per_request: float = 8.0
    capacity_blocks: int = 4096  # of replicas found later
    _turn: int = 0

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {', '.join(POLICIES)}")
        if self.load_factor < 1:
            raise ValueError("load_factor must be >= 1")

    def update(self, urls: Sequence[str]) -> None:
        """Follow the set of running servers. A known replica keeps its memory;
        a new one takes no traffic before its first health check."""
        known = {r.url: r for r in self.replicas}
        self.replicas = [known.get(url) or Replica(url, self.capacity_blocks, healthy=False) for url in urls]

    def pick(self, chain: Sequence[bytes], exclude: Sequence[Replica] = ()) -> Replica | None:
        """The replica to use, or None when no healthy one is left."""
        usable = [r for r in self.replicas if r.healthy and r not in exclude]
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
        if self.policy == "cost":
            # A hit is worth a limited detour. Under overload the queue
            # dominates, and this turns into least_loaded.
            return min(usable, key=lambda r: r.inflight + (len(chain) - r.matched(chain)) / self.blocks_per_request)
        # Affinity alone sends every popular prompt to one replica. The bound
        # makes it spill over ("consistent hashing with bounded loads").
        limit = math.ceil(self.load_factor * (sum(r.inflight for r in usable) + 1) / len(usable))
        # Never empty: the least loaded replica is always below the limit.
        allowed = [r for r in usable if r.inflight < limit]
        return max(allowed, key=lambda r: (r.matched(chain), -r.inflight))
