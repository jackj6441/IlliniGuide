import asyncio
import random

import httpx
import pytest

from scripts.vllm_sim import BLOCK_TOKENS, Engine, Sequence, Settings, create_app, needs_grammar


def seq(name: str, blocks: int = 4, output: int = 3, shared: int = 0) -> Sequence:
    chain = [f"shared{i}".encode() for i in range(shared)] + [f"{name}{i}".encode() for i in range(blocks - shared)]
    return Sequence(chain, blocks * BLOCK_TOKENS + 10, output)


def drain(engine: Engine, steps: int = 10_000) -> int:
    for n in range(steps):
        if not engine.running and not engine.waiting:
            return n
        engine.step()
    raise AssertionError("the engine is stuck")


def test_a_repeated_prompt_hits_the_cache_and_is_faster() -> None:
    engine = Engine(Settings())
    engine.add(seq("a"))
    cold = engine.step()
    drain(engine)
    engine.add(seq("a"))
    assert engine.step() < cold
    assert engine.counters["prefix_cache_hits"] == 4 * BLOCK_TOKENS


def test_a_long_prompt_is_prefilled_in_chunks() -> None:
    engine = Engine(Settings())
    long = seq("a", blocks=150, output=1)
    engine.add(long)
    engine.step()
    assert long.generated == 0 and long.computed == 2048
    drain(engine)
    assert long.generated == 1


def test_running_sequences_continue_while_others_wait_for_memory() -> None:
    engine = Engine(Settings(kv_tokens=8 * BLOCK_TOKENS))
    first, second = seq("a", output=20), seq("b", output=20)
    engine.add(first)
    engine.add(second)
    engine.step()
    assert engine.running == [first] and list(engine.waiting) == [second]
    drain(engine)
    assert first.generated == second.generated == 20


def test_growth_beyond_the_pool_preempts_the_newest_and_loses_no_token() -> None:
    engine = Engine(Settings(kv_tokens=16 * BLOCK_TOKENS))
    jobs = [seq("a", output=300), seq("b", output=300)]
    for job in jobs:
        engine.add(job)
    drain(engine)
    assert engine.counters["num_preemptions"] > 0
    assert [job.generated for job in jobs] == [300, 300]
    assert engine.counters["generation_tokens"] == 600


def test_a_step_that_preempts_admits_nobody() -> None:
    engine = Engine(Settings(kv_tokens=16 * BLOCK_TOKENS))
    for name in "ab":
        engine.add(seq(name, output=300))
    while not engine.counters["num_preemptions"]:
        engine.step()
    assert len(engine.running) == 1 and len(engine.waiting) == 1


def test_only_full_blocks_of_the_prompt_are_shared() -> None:
    job = Sequence([b"1", b"2", b"3"], prompt_tokens=2 * BLOCK_TOKENS + 1, max_tokens=1)
    assert job.chain == [b"1", b"2"]


def test_the_pool_is_never_overbooked_and_is_empty_at_the_end() -> None:
    rng = random.Random(1)
    engine = Engine(Settings(kv_tokens=60 * BLOCK_TOKENS))
    for number in range(200):
        if rng.random() < 0.5:
            engine.add(seq(f"s{rng.randrange(30)}-", rng.randint(3, 12), rng.randint(1, 200), shared=2))
        if engine.running and rng.random() < 0.1:
            rng.choice(engine.running).aborted = True
        engine.step()
        assert engine.used + len(engine.idle) <= engine.total and engine.private >= 0
    drain(engine)
    assert engine.used == 0 and not engine.refs


@pytest.mark.anyio
async def test_the_api_looks_like_vllm(monkeypatch) -> None:
    monkeypatch.setenv("SIM_STEP_MS", "0.1")
    app = create_app()
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://x") as client:
        body = {"messages": [{"role": "user", "content": "x" * 3000}], "max_tokens": 5}
        plain = (await client.post("/v1/chat/completions", json=body)).json()
        assert plain["usage"]["completion_tokens"] == 5
        stream = (await client.post("/v1/chat/completions", json=body | {"stream": True})).text
        assert stream.count('"content"') == 5 and '"completion_tokens": 5' in stream and stream.endswith("[DONE]\n\n")
        metrics = (await client.get("/metrics")).text
        assert 'vllm:num_requests_waiting{model_name="simulated"} 0' in metrics and "vllm:generation_tokens_total" in metrics
        assert (await client.post("/v1/chat/completions", json=body | {"max_tokens": 10**6})).status_code == 400


@pytest.mark.anyio
async def test_it_is_not_ready_while_it_loads(monkeypatch) -> None:
    monkeypatch.setenv("SIM_STARTUP_S", "60")
    app = create_app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://x") as client:
        assert (await client.get("/health")).status_code == 503


@pytest.mark.parametrize("limit, order", [(0, []), (1, ["small"])])
def test_a_small_prompt_may_overtake_one_that_does_not_fit(limit, order) -> None:
    engine = Engine(Settings(kv_tokens=16 * BLOCK_TOKENS, overtake=limit))
    engine.add(seq("running", blocks=8, output=50))
    engine.step()
    jobs = {"big": seq("big", blocks=12), "small": seq("small", blocks=2), "small2": seq("small2", blocks=2)}
    for job in jobs.values():
        engine.add(job)
    engine.step()
    assert [name for name, job in jobs.items() if job in engine.running] == order
    drain(engine)
    assert all(job.generated == 3 for job in jobs.values())


def test_a_request_with_a_grammar_goes_before_older_ones() -> None:
    """vLLM 0.19.1 visits skipped_waiting, where such requests start, before waiting."""
    engine = Engine(Settings(kv_tokens=16 * BLOCK_TOKENS))
    engine.add(seq("running", blocks=12, output=5))
    engine.step()
    follow_up, first_call = seq("old", blocks=12), seq("new", blocks=12)
    first_call.grammar = True
    engine.add(follow_up)
    engine.add(first_call)
    while engine.running != [first_call]:
        assert follow_up not in engine.running
        engine.step()


@pytest.mark.parametrize("body, needed", [
    ({"tools": [{}], "tool_choice": "required"}, True), ({"tools": [{}], "tool_choice": "auto"}, False),
    ({"tools": [{}], "tool_choice": {"type": "function"}}, True), ({"tool_choice": "required"}, False),
])
def test_only_forced_tool_calls_need_a_grammar(body, needed) -> None:
    assert needs_grammar(body) is needed


@pytest.mark.anyio
async def test_a_hung_engine_stays_healthy_and_silent() -> None:
    app = create_app()
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://sim") as client:
        await client.post("/sim/hang")
        assert (await client.get("/health")).status_code == 200
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.3):
                await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})
