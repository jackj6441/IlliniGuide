"""The scoring rules of two open-source vLLM routers, for scripts/router_sim.py.

Written again from their source, only the choice of a replica:

- llmd: the default profile of llm-d-router v1.1.0 (pkg/epp/config/loader/defaults.go):
  2 x queue + 2 x free KV cache + 3 x matched share of the prompt, highest score wins.
- stack_loadaware, stack_prefix, stack_session: vLLM production-stack 0.1.14
  (src/vllm_router/routers/routing_logic.py).

Kinder than the real thing: queue and KV usage are read from the simulated engine
at once, while a real router reads them from metrics that are a moment old.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Sequence

from router.policy import Replica
from scripts.vllm_sim import Engine

LOADAWARE_BETA = 1.0  # the default


def _share(replica: Replica, chain: Sequence[bytes]) -> float:
    return replica.matched(chain) / len(chain) if chain else 0.0


def _best(scores: list[float], turn: int) -> int:
    """Equal scores take turns."""
    top = [n for n, score in enumerate(scores) if score == max(scores)]
    return top[turn % len(top)]


def llmd(replicas: Sequence[Replica], engines: Sequence[Engine], chain: Sequence[bytes], session: str, turn: int) -> int:
    waiting = [len(e.waiting) for e in engines]
    low, high = min(waiting), max(waiting)
    queue = [1.0 if low == high else (high - w) / (high - low) for w in waiting]
    return _best([2 * q + 2 * (1 - e.used / e.total) + 3 * _share(r, chain) for q, e, r in zip(queue, engines, replicas, strict=True)], turn)


def stack_loadaware(replicas: Sequence[Replica], engines: Sequence[Engine], chain: Sequence[bytes], session: str, turn: int) -> int:
    mean = sum(r.inflight for r in replicas) / len(replicas)
    scores = [_share(r, chain) - LOADAWARE_BETA * (r.inflight - mean) / max(1.0, mean) for r in replicas]
    return scores.index(max(scores))  # equal scores: the first url


def stack_prefix(replicas: Sequence[Replica], engines: Sequence[Engine], chain: Sequence[bytes], session: str, turn: int) -> int:
    """Longest match, whatever the load (--prefix-min-match-length 0, the default)."""
    matched = [r.matched(chain) for r in replicas]
    return random.Random(f"{session}-{turn}").choice([n for n, m in enumerate(matched) if m == max(matched)])


def stack_session(replicas: Sequence[Replica], engines: Sequence[Engine], chain: Sequence[bytes], session: str, turn: int) -> int:
    return int.from_bytes(hashlib.blake2b(session.encode(), digest_size=8).digest()) % len(replicas)


OTHERS: dict[str, Callable[[Sequence[Replica], Sequence[Engine], Sequence[bytes], str, int], int]] = {
    f.__name__: f for f in (llmd, stack_loadaware, stack_prefix, stack_session)
}
