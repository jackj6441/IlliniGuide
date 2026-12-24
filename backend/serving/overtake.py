"""Let small requests pass one that is waiting for KV cache.

vLLM stops admitting at the first waiting request that does not fit. When it needs
more blocks than are free, everybody behind it waits too, also a follow-up call whose
prompt is almost completely cached and needs a few blocks. Here such a request
may go first. This reordering passes each waiting request at most LIMIT times.
vLLM itself has no such limit: it always visits requests that needed a grammar
(tool_choice "required") before all others.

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
        if len(self.running) >= self.max_num_running_reqs:  # type: ignore[attr-defined]
            return
        # The order in which vLLM's FCFS policy visits its two queues. It steps
        # over a request that waits for its grammar, so such a one blocks nobody.
        order = [r for r in (*self.skipped_waiting, *self.waiting) if self._ready(r)]  # type: ignore[attr-defined]
        if len(order) < 2 or self._fits(order[0]):
            return
        passed = []
        for request in order[: 1 + WINDOW]:
            if passed and self._fits(request):
                break
            if getattr(request, "times_overtaken", 0) >= LIMIT:
                return
            passed.append(request)
        else:
            return
        for other in passed:
            other.times_overtaken = getattr(other, "times_overtaken", 0) + 1
        source = self.skipped_waiting if request in list(self.skipped_waiting) else self.waiting  # type: ignore[attr-defined]
        source.remove_request(request)
        (self.skipped_waiting or self.waiting).prepend_request(request)  # type: ignore[attr-defined]
        self.overtakes = getattr(self, "overtakes", 0) + 1
        if self.overtakes % 10 == 1:
            log.info("overtakes so far: %d", self.overtakes)

    def _ready(self, request: Any) -> bool:
        """Would ``schedule()`` consider it now? A finished grammar only shows in
        the status when ``schedule()`` gets to the request."""
        if not self._is_blocked_waiting_status(request.status):  # type: ignore[attr-defined]
            return True
        constrained = request.structured_output_request
        return request.status.name == "WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR" and bool(constrained and constrained.grammar)

    def _fits(self, request: Any) -> bool:
        """The admission test of ``schedule()``, without its effect on the metrics."""
        manager = self.kv_cache_manager  # type: ignore[attr-defined]
        if request.num_computed_tokens:
            return True
        blocks, hit = manager.coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        return manager.can_fit_full_sequence(request, hit, manager.create_kv_cache_blocks(blocks))
