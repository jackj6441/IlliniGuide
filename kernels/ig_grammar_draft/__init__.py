"""vLLM plugin: let the grammar draft the tokens that it has already decided.

With a JSON schema, much of the output is fixed: after ``{"CS`` only one key can
follow. vLLM 0.35 still generates it token by token, because its speculative
drafts come from n-grams or from a model. This plugin replaces the draft of such a
request with the tokens that xgrammar says must come next.

The model still verifies every draft, exactly like any other draft, so the grammar
changes how many steps an answer takes, not which answer the model chooses. Where
the model splits a word into other tokens, it rejects the draft and loses nothing.

Two hooks, because the scheduler knows the grammar and the worker owns the drafts:

1. ``Scheduler.update_draft_token_ids``: after a step, plan the next draft.
2. ``GPUModelRunner.prepare_inputs``: write it into the draft buffer on the GPU.

Needs speculative decoding and ``--no-async-scheduling``: an asynchronous scheduler
plans a step before it knows the last token. ``IG_GRAMMAR_DRAFT=1`` enables it.

The idea is not ours: see "jump-forward decoding" (SGLang) and vLLM pull request
74201, "Grammar-as-a-Drafter", which covers all drafters. This is the smallest
version that works for the n-gram drafter, to measure it on our own requests.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

logger = logging.getLogger("vllm.ig_grammar_draft")
EMPTY = -1  # vLLM's value for an unused place in the draft buffer


def forced_tokens(grammar: Any, width: int) -> list[int]:
    """The next tokens, at most ``width``, that the grammar leaves no choice about."""
    matcher = getattr(grammar, "matcher", None)
    if matcher is None or grammar.is_terminated():
        return []
    tokens = matcher.find_jump_forward_tokens()[:width]
    return grammar.validate_tokens(tokens) if tokens else []


def draft_for(request: Any, width: int, constrained: bool) -> list[int]:
    """The draft of ``request`` for the next step: the grammar's, else the one it has."""
    if not constrained or request.is_finished():
        return request.spec_token_ids
    grammar = request.structured_output_request.grammar
    return forced_tokens(grammar, width) or request.spec_token_ids


def rows_to_write(drafts: Mapping[str, Sequence[int]], width: int) -> dict[str, list[int]]:
    """Full rows of the draft buffer. A row of placeholders says that the drafts are on
    the GPU already, so it is left alone."""
    return {
        req_id: [*tokens, *[EMPTY] * (width - len(tokens))]
        for req_id, tokens in drafts.items()
        if tokens and tokens[0] != EMPTY and len(tokens) <= width
    }


def register() -> None:
    """Entry point ``vllm.general_plugins``. Safe to call more than once."""
    if os.getenv("IG_GRAMMAR_DRAFT", "0") != "1":
        return
    import torch
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(Scheduler, "_ig_grammar_draft", False):
        return
    update, prepare = Scheduler.update_draft_token_ids, GPUModelRunner.prepare_inputs

    def update_draft_token_ids(self: Any, draft_token_ids: Any) -> None:
        update(self, draft_token_ids)
        for req_id in draft_token_ids.req_ids:
            request = self.requests.get(req_id)
            if request is None or not request.use_structured_output or request.is_prefill_chunk:
                continue
            # Before the end of the reasoning the grammar does not apply yet.
            bounds = self.structured_output_manager._get_constraint_bounds(request, ())
            request.spec_token_ids = draft_for(request, self.num_spec_tokens, bounds.constraint_start == 0)

    def prepare_inputs(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        buffer = self.req_states.draft_tokens
        rows = rows_to_write(scheduler_output.scheduled_spec_decode_tokens or {}, buffer.shape[1])
        if rows:
            index = torch.tensor([self.req_states.req_id_to_index[r] for r in rows], device=buffer.device)
            buffer[index] = torch.tensor(list(rows.values()), dtype=buffer.dtype, device=buffer.device)
        return prepare(self, scheduler_output, *args, **kwargs)

    Scheduler.update_draft_token_ids = update_draft_token_ids
    GPUModelRunner.prepare_inputs = prepare_inputs
    Scheduler._ig_grammar_draft = True
    logger.info("ig_grammar_draft: the grammar drafts the tokens it has decided")
