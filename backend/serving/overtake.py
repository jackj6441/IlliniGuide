"""Let small requests pass one that is waiting for KV cache.

vLLM admits waiting requests strictly in order. When the first one needs more
blocks than are free, everybody behind it waits too, also a follow-up call whose
prompt is almost completely cached and needs a few blocks. Here such a request
may go first. Each waiting request is overtaken at most LIMIT times, so none
starves.

Nothing of ``schedule()`` is copied: this only reorders the queue before it.
No vLLM import here, so that the rule can be tested without a GPU.
"""

from __future__ import annotations

import logging
import os
from typing import Any

LIMIT = int(os.getenv("OVERTAKE_LIMIT", "8"))
WINDOW = 8  # how far to look; each look costs a cache lookup in the engine loop
log = logging.getLogger("vllm.overtake")


class Overtaking:
    """Mix in before a vLLM 0.19.1 Scheduler."""

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        self._let_one_pass()
        return super().schedule(*args, **kwargs)  # type: ignore[misc]

    def _let_one_pass(self) -> None:
        # The order in which vLLM's FCFS policy visits its two queues.
        order = [*self.skipped_waiting, *self.waiting]  # type: ignore[attr-defined]
        if len(order) < 2 or len(self.running) >= self.max_num_running_reqs:  # type: ignore[attr-defined]
            return
        head = order[0]
        times = getattr(head, "times_overtaken", 0)
        if times >= LIMIT or self._is_blocked_waiting_status(head.status) or self._fits(head):  # type: ignore[attr-defined]
            return
        for request in order[1 : 1 + WINDOW]:
            if not self._is_blocked_waiting_status(request.status) and self._fits(request):  # type: ignore[attr-defined]
                break
        else:
            return
        head.times_overtaken = times + 1
        source = self.skipped_waiting if request in list(self.skipped_waiting) else self.waiting  # type: ignore[attr-defined]
        source.remove_request(request)
        (self.skipped_waiting or self.waiting).prepend_request(request)  # type: ignore[attr-defined]
        self.overtakes = getattr(self, "overtakes", 0) + 1
        if self.overtakes % 10 == 1:
            log.info("overtakes so far: %d", self.overtakes)

    def _fits(self, request: Any) -> bool:
        """The admission test of ``schedule()``, without its effect on the metrics."""
        manager = self.kv_cache_manager  # type: ignore[attr-defined]
        if request.num_computed_tokens:
            return True
        blocks, hit = manager.coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        return manager.can_fit_full_sequence(request, hit, manager.create_kv_cache_blocks(blocks))
