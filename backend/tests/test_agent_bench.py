import json

import httpx
import pytest

from scripts import agent_bench
from scripts.agent_bench import ReplayConfig, combine, replay, session_plan, table, tagged
from scripts.vllm_bench import ServerSnapshot

CALL = {"before_s": 0.0, "request": {
    "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"}, {"role": "user", "content": "more"}],
    "tools": [{"type": "function"}], "tool_choice": "required", "max_tokens": 9,
}}
TRACE = [{"id": "a", "turns": [[CALL, CALL], [CALL]]}, {"id": "b", "turns": [[CALL]]}]


def _config(**changes) -> ReplayConfig:
    values = {
        "base_url": "http://x", "session_rates": [60.0], "duration_s": 0.5, "ramp_s": 0.1, "think_s": 0.01,
        "policy": "none", "repeats": 1, "seed": 3, "slo_s": 5.0, "label": "t", "server_args": "",
    }
    return ReplayConfig(**values | changes)


def _server(seen: list[dict], *, fail: bool = False) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if request.url.path == "/metrics":
            return httpx.Response(200, text=f"vllm:request_queue_time_seconds_sum {len(seen)}\n")
        seen.append(json.loads(request.content))
        if fail:
            return httpx.Response(500, text="down")
        events = [
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4}},
        ]
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")

    return httpx.MockTransport(handler)


def test_tag_goes_into_the_first_user_message_only() -> None:
    messages = CALL["request"]["messages"]
    out = tagged(messages, "s1")

    # The system prompt must stay equal across sessions: it is the shared prefix.
    assert out[0] == messages[0] and out[2] == messages[2]
    assert out[1]["content"] == "[s1]\nhi"
    assert messages[1]["content"] == "hi"


@pytest.mark.anyio
async def test_replay_keeps_order_and_tags_sessions() -> None:
    seen: list[dict] = []
    result, raw = await replay(TRACE, _config(), transport=_server(seen))

    level = result["levels"][0]
    assert level["errors"] == 0 and 0 < level["turns"] < len(raw)
    assert level["server"]["queue_s"] == pytest.approx(1.0)
    assert all(body["tools"] and body["tool_choice"] == "required" and "priority" not in body for body in seen)
    # Calls of one session share a tag; different sessions don't.
    tags = {body["messages"][1]["content"] for body in seen[3:]}
    assert len(tags) == len({row["session"] for row in raw})
    assert all(len(row["calls"]) in (1, 2) for row in raw)
    assert "| 60 |" in table(result)


@pytest.mark.anyio
async def test_turn_policy_gives_later_rounds_the_priority_of_their_turn() -> None:
    seen: list[dict] = []
    await replay(TRACE, _config(policy="turn"), transport=_server(seen))

    by_turn: dict[tuple, int] = {}
    for body in seen[3:]:
        by_turn.setdefault((body["messages"][1]["content"], body["priority"]), 0)
        by_turn[body["messages"][1]["content"], body["priority"]] += 1
    assert max(by_turn.values()) == 2  # two rounds, one priority
    assert all(isinstance(p, int) and p >= 0 for _, p in by_turn)


def test_the_plan_depends_only_on_seed_rate_and_repeat() -> None:
    base = session_plan(2, _config(), 60.0, 0)
    assert base[0] and len(base[0]) == len(base[1])
    assert session_plan(2, _config(policy="turn", label="other"), 60.0, 0) == base
    assert session_plan(2, _config(), 60.0, 1) != base


@pytest.mark.anyio
@pytest.mark.parametrize("choice, pinned", [("auto", True), ("required", False)])
async def test_output_length_follows_the_recording(choice, pinned) -> None:
    seen: list[dict] = []
    call = {"before_s": 0.0, "completion_tokens": 7, "request": CALL["request"] | {"tool_choice": choice}}
    await replay([{"id": "a", "turns": [[call]]}], _config(), transport=_server(seen))
    # The grammar of a required tool call decides where it ends.
    assert all(b["max_tokens"] == 7 and b.get("ignore_eos", False) is pinned and ("min_tokens" in b) is pinned for b in seen)


@pytest.mark.anyio
async def test_natural_length_lets_the_model_stop() -> None:
    seen: list[dict] = []
    await replay([{"id": "a", "turns": [[CALL]]}], _config(natural_length=True), transport=_server(seen))
    assert not any("ignore_eos" in b or "min_tokens" in b for b in seen[-1:])


@pytest.mark.anyio
async def test_an_error_event_in_a_200_stream_is_an_error() -> None:
    def handler(request):
        return httpx.Response(200, text='data: {"error": {"message": "engine died"}}\n\n')

    async with httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(handler)) as client:
        result = await agent_bench.send_call(client, "m", CALL, "t", None)
    assert "engine died" in result.error


@pytest.mark.anyio
async def test_failed_calls_end_the_turn_and_are_counted() -> None:
    result, raw = await replay(TRACE, _config(), transport=_server([], fail=True))

    assert result["levels"][0]["errors"] == result["levels"][0]["turns"] > 0
    assert all(len(row["calls"]) == 1 and "500" in row["calls"][0]["error"] for row in raw)
    table(result)  # no numbers, but no crash


def test_metrics_of_several_servers_are_combined() -> None:
    total = combine([
        ServerSnapshot({"kv_cache_usage": 0.9, "num_running": 3}, {"prefix_cache_hits": 10}, 5),
        ServerSnapshot({"kv_cache_usage": 0.2, "num_running": 4}, {"prefix_cache_hits": 7}, 4),
    ])
    assert total.gauges_max == {"kv_cache_usage": 0.9, "num_running": 7}
    assert total.counters_delta == {"prefix_cache_hits": 17} and total.samples == 4
    # A server whose metrics are missing makes the sum unknown, not smaller.
    assert combine([ServerSnapshot({}, {"preemptions": 1}, 5), ServerSnapshot({}, {}, 5)]).counters_delta == {}


@pytest.mark.anyio
async def test_a_refused_turn_is_not_an_error_but_misses_the_objective() -> None:
    marks: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            marks.append(request.headers.get("x-sheddable"))
            if marks[-1]:
                return httpx.Response(429)
        return inner.handler(request)

    inner = _server([])
    result, _ = await replay(TRACE, _config(), transport=httpx.MockTransport(handler))
    level = result["levels"][0]
    assert level["shed"] == level["turns"] > 0 and level["errors"] == 0 and level["slo_attainment"] == 0
    assert set(marks) == {None, "1"}  # the warm-up is not marked
