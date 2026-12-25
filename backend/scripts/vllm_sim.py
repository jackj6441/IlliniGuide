"""A SIMULATED vLLM engine for testing routing and autoscaling. NOT a model.

    uvicorn --factory scripts.vllm_sim:create_app --port 8000

It copies the parts of vLLM's scheduler that decide queueing: continuous
batching, a token budget per step with chunked prefill, a fixed KV pool, prefix
caching with LRU eviction, and preemption by recompute. The text is filler, and
the step time is a formula, so results show what a *policy* does. They are not
GPU performance and must be labelled "simulated".

Settings: SIM_KV_TOKENS, SIM_STEP_MS, SIM_SEQ_MS, SIM_PREFILL_TOK_S,
SIM_STARTUP_S (weight loading: /health answers 503 until it is over),
SIM_FAIL_RATE (this share of the requests gets a 500, for failure tests),
SIM_STREAM_ERROR_RATE (this share of the streams ends with vLLM's error event, after
status 200), SIM_CRASH_S (the process dies this long after it was ready),
SIM_MAX_SEQS (--max-num-seqs), SIM_CHARS_PER_TOKEN. POST /sim/fault/NAME starts a fault now.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Literal
from zlib import crc32

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response, StreamingResponse

from router.policy import prefix_hashes, prompt_text

BLOCK_TOKENS = 32  # vLLM uses 16; larger blocks make the simulation faster
CHARS_PER_TOKEN = 4.0  # of plain English; the published trace has 3.56
STEP_BUDGET = 2048  # max_num_batched_tokens
WINDOW = 8
SLOW = 5  # times longer steps, for the fault "slow"


@dataclass
class Settings:
    kv_tokens: int = 30_304
    # Fitted to one replay of Qwen3-14B-AWQ on a 16 GB H200 slice; docs/router.md
    # compares it with replays that were not used for the fit.
    step_ms: float = 30.0
    seq_ms: float = 0.6  # extra per running sequence
    prefill_tok_s: float = 2600.0
    # The policy of serving/overtake.py: a request that does not fit may be
    # overtaken this many times by one of the next WINDOW that does. 0 is vLLM.
    overtake: int = 0
    max_seqs: int = 256

    @classmethod
    def from_env(cls) -> Settings:
        return cls(**{
            name: kind(os.environ[key]) for name, kind, key in (
                ("kv_tokens", int, "SIM_KV_TOKENS"), ("step_ms", float, "SIM_STEP_MS"),
                ("seq_ms", float, "SIM_SEQ_MS"), ("prefill_tok_s", float, "SIM_PREFILL_TOK_S"),
                ("overtake", int, "SIM_OVERTAKE"), ("max_seqs", int, "SIM_MAX_SEQS"),
            ) if key in os.environ
        })


@dataclass
class Sequence:
    chain: list[bytes]
    prompt_tokens: int
    max_tokens: int
    output: asyncio.Queue[bool] = field(default_factory=asyncio.Queue)  # True: a token, False: the end
    generated: int = 0
    computed: int = 0
    held: list[bytes] = field(default_factory=list)  # shared, cached blocks
    private: int = 0  # blocks of its own
    queued_at: float = 0.0
    aborted: bool = False
    overtaken: int = 0
    # tool_choice "required" or a named tool. vLLM keeps requests that needed a
    # grammar in a second queue and always visits that one first.
    grammar: bool = False

    def __post_init__(self) -> None:
        # Only full blocks of the prompt can be shared.
        self.chain = self.chain[: self.prompt_tokens // BLOCK_TOKENS]

    @property
    def length(self) -> int:
        return self.prompt_tokens + self.generated


class Engine:
    """``step()`` advances one batch and returns how long it took, in seconds."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.total = settings.kv_tokens // BLOCK_TOKENS
        self.refs: dict[bytes, int] = {}
        self.idle: OrderedDict[bytes, None] = OrderedDict()  # cached, used by nobody
        self.private = 0
        self.constrained: deque[Sequence] = deque()  # vLLM: skipped_waiting
        self.others: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.counters = dict.fromkeys(
            ("prefix_cache_queries", "prefix_cache_hits", "num_preemptions", "prompt_tokens", "generation_tokens"), 0
        )

    @property
    def used(self) -> int:
        return len(self.refs) + self.private

    @property
    def waiting(self) -> list[Sequence]:
        """In the order in which they are admitted."""
        return [*self.constrained, *self.others]

    def add(self, seq: Sequence) -> None:
        (self.constrained if seq.grammar else self.others).append(seq)

    def _reserve(self, blocks: int) -> bool:
        """Make room for new blocks by evicting idle ones, oldest first."""
        if self.used + blocks > self.total:
            return False
        while self.used + len(self.idle) + blocks > self.total:
            self.idle.popitem(last=False)
        return True

    def _admit(self, seq: Sequence) -> bool:
        hit = 0
        while hit < len(seq.chain) and (seq.chain[hit] in self.refs or seq.chain[hit] in self.idle):
            hit += 1
        # Take the hits first, so that making room can't evict them.
        seq.held = seq.chain[:hit]
        for block in seq.held:
            self.idle.pop(block, None)
            self.refs[block] = self.refs.get(block, 0) + 1
        need = seq.length // BLOCK_TOKENS + 1 - hit
        if not self._reserve(need):
            self._release(seq)
            return False
        seq.private, self.private = need, self.private + need
        # At least one token must be computed to get the next one.
        seq.computed = min(hit * BLOCK_TOKENS, seq.length - 1)
        self.counters["prefix_cache_queries"] += seq.length
        self.counters["prefix_cache_hits"] += seq.computed
        return True

    def _publish(self, seq: Sequence) -> None:
        """After the prefill, its full prompt blocks can be shared."""
        for block in seq.chain[len(seq.held):]:
            if block not in self.refs:
                self.idle.pop(block, None)
                self.refs[block] = 0
            self.refs[block] += 1
            seq.held.append(block)
            seq.private, self.private = seq.private - 1, self.private - 1

    def _release(self, seq: Sequence) -> None:
        # Last block first, as vLLM does: shared beginnings live longest.
        for block in reversed(seq.held):
            self.refs[block] -= 1
            if not self.refs[block]:
                del self.refs[block]
                self.idle[block] = None
        self.private -= seq.private
        seq.held, seq.private, seq.computed = [], 0, 0

    def _finish(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self._release(seq)
        seq.output.put_nowait(False)

    def step(self) -> float:
        for seq in [s for s in self.running if s.aborted]:
            self._finish(seq)
        budget, prefilled, produced = STEP_BUDGET, 0, []
        given: dict[int, int] = {}  # tokens of this step, by sequence
        preempted = False
        for seq in list(self.running):
            if seq not in self.running:  # preempted by an earlier one
                continue
            while seq.length // BLOCK_TOKENS + 1 > len(seq.held) + seq.private and not self._reserve(1):
                victim = self.running.pop()
                self._release(victim)
                self.others.appendleft(victim)  # its grammar is ready, so it is an ordinary one now
                self.counters["num_preemptions"] += 1
                preempted = True
                back = given.pop(id(victim), 0)
                budget, prefilled = budget + back, prefilled - (back if back > 1 else 0)
                if victim is seq:
                    break
            if seq not in self.running:
                continue
            if seq.length // BLOCK_TOKENS + 1 > len(seq.held) + seq.private:
                seq.private, self.private = seq.private + 1, self.private + 1
            given[id(seq)] = tokens = min(seq.length - seq.computed, budget)
            budget -= tokens
            prefilled += tokens if tokens > 1 else 0
            seq.computed += tokens
            if tokens and seq.computed == seq.length:
                produced.append(seq)
        # Like vLLM: memory that a preemption just freed is not given away again.
        while not preempted and (waiting := self.waiting) and budget > 0 and len(self.running) < self.settings.max_seqs:
            seq = waiting[0]
            if not seq.aborted and not self._admit(seq):
                passed = []
                for seq in waiting[:1 + WINDOW] if self.settings.overtake else ():
                    if passed and not seq.aborted and self._admit(seq):
                        break
                    if seq.overtaken >= self.settings.overtake:
                        passed = []
                        break
                    passed.append(seq)
                else:
                    passed = []
                if not passed:
                    break
                for other in passed:
                    other.overtaken += 1
            (self.constrained if seq in self.constrained else self.others).remove(seq)
            if seq.aborted:
                continue
            self.running.append(seq)
            tokens = min(seq.length - seq.computed, budget)
            budget, prefilled, seq.computed = budget - tokens, prefilled + tokens, seq.computed + tokens
            if seq.computed == seq.length:
                produced.append(seq)
        for seq in produced:
            if seq not in self.running:
                continue
            if not seq.generated:
                self._publish(seq)
                self.counters["prompt_tokens"] += seq.prompt_tokens
            seq.generated += 1
            self.counters["generation_tokens"] += 1
            seq.output.put_nowait(True)
            if seq.generated >= seq.max_tokens:
                self._finish(seq)
        s = self.settings
        return (s.step_ms + s.seq_ms * len(self.running)) / 1000 + prefilled / s.prefill_tok_s


def needs_grammar(body: dict[str, Any]) -> bool:
    return bool(body.get("tools")) and body.get("tool_choice") not in (None, "auto", "none")


def create_app() -> FastAPI:
    engine, work, hung = Engine(Settings.from_env()), asyncio.Event(), asyncio.Event()
    ready_at = monotonic() + float(os.getenv("SIM_STARTUP_S", "0"))
    faults = {"errors": float(os.getenv("SIM_FAIL_RATE", "0")), "stream_errors": float(os.getenv("SIM_STREAM_ERROR_RATE", "0")), "slow": 0.0}
    chars = float(os.getenv("SIM_CHARS_PER_TOKEN", str(CHARS_PER_TOKEN)))
    crash_s = float(os.getenv("SIM_CRASH_S", "0"))

    async def run() -> None:
        while not hung.is_set():
            if not engine.running and not engine.waiting:
                work.clear()
                await work.wait()
                continue
            # The tokens of a step appear when it ends; sending them at its
            # start shifts every time by one step, the same for all policies.
            await asyncio.sleep(engine.step() * (SLOW if faults["slow"] else 1))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(run())
        if crash_s:
            asyncio.get_running_loop().call_later(ready_at - monotonic() + crash_s, os._exit, 1)
        yield
        task.cancel()

    app = FastAPI(title="SIMULATED vLLM", lifespan=lifespan)

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200 if monotonic() >= ready_at else 503)

    @app.post("/sim/hang")
    async def hang() -> Response:
        """The engine stops for good, and /health does not notice: as in vLLM when
        the engine process hangs and the API server process lives on."""
        hung.set()
        return Response()

    @app.post("/sim/fault/{name}")
    async def fault(name: Literal["hang", "crash", "errors", "stream_errors", "slow"]) -> Response:
        if name == "hang":
            hung.set()
        elif name == "crash":
            asyncio.get_running_loop().call_later(0.1, os._exit, 1)
        else:
            faults[name] = 1.0
        return Response()

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "simulated", "object": "model"}]}

    @app.get("/metrics")
    async def metrics() -> Response:
        values = {
            "num_requests_running": len(engine.running), "num_requests_waiting": len(engine.waiting),
            "kv_cache_usage_perc": engine.used / engine.total,
        } | {f"{name}_total": value for name, value in engine.counters.items()}
        return Response("".join(f'vllm:{k}{{model_name="simulated"}} {v}\n' for k, v in values.items()), media_type="text/plain")

    @app.post("/v1/chat/completions/render")
    async def render(body: dict[str, Any]) -> dict[str, Any]:
        """The prompt as token ids, which the official router asks for. Equal text
        gives equal ids, and that is all it needs."""
        text = prompt_text(body)
        return {"token_ids": [crc32(text[round(n * chars) : round((n + 1) * chars)].encode()) for n in range(int(len(text) / chars) + 1)]}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(body: dict[str, Any]) -> Response:
        if monotonic() < ready_at:
            return JSONResponse({"error": "loading"}, 503)
        if random.random() < faults["errors"]:
            return JSONResponse({"error": "simulated failure"}, 500)
        length = int(len(prompt_text(body)) / chars) + 1
        chain = prefix_hashes(body, round(BLOCK_TOKENS * chars))
        seq = Sequence(chain, length, int(body.get("max_tokens") or 64), grammar=needs_grammar(body))
        if seq.prompt_tokens + seq.max_tokens > engine.settings.kv_tokens - BLOCK_TOKENS:
            return JSONResponse({"error": {"message": "longer than the KV cache"}}, 400)
        engine.add(seq)
        work.set()

        async def tokens() -> AsyncIterator[bool]:
            try:
                while await seq.output.get():
                    yield True
            finally:
                seq.aborted = True  # no effect when it already finished

        def usage() -> dict[str, int]:
            return {"prompt_tokens": seq.prompt_tokens, "completion_tokens": seq.generated, "total_tokens": seq.length}

        if not body.get("stream"):
            count = sum([1 async for _ in tokens()])
            message = {"role": "assistant", "content": "word " * count}
            return JSONResponse({"model": "simulated", "choices": [{"index": 0, "message": message, "finish_reason": "length"}], "usage": usage()})

        async def events() -> AsyncIterator[str]:
            broken = random.random() < faults["stream_errors"]
            async for _ in tokens():
                if broken:  # as vLLM does it: an event, then the normal end
                    yield 'data: {"error": {"message": "simulated failure", "type": "InternalServerError", "param": null, "code": 500}}\n\ndata: [DONE]\n\n'
                    return
                yield 'data: {"choices": [{"index": 0, "delta": {"content": "word "}}]}\n\n'
            yield f"data: {json.dumps({'choices': [], 'usage': usage()})}\n\ndata: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app
