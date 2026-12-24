import pytest

from scripts.router_sim import simulate
from scripts.vllm_sim import Settings


def _trace() -> list[dict]:
    """Ten sessions of three turns, each turn two calls that extend the history."""
    trace = []
    for s in range(10):
        history, turns = [{"role": "system", "content": "rules " * 600}], []
        for t in range(3):
            history = history + [{"role": "user", "content": f"question {s} {t} " * 40}]
            calls = []
            for c in range(2):
                history = history + [{"role": "tool", "content": f"result {s} {t} {c} " * 60}]
                calls.append({"before_s": 0.01, "completion_tokens": 60, "prompt_tokens": sum(len(m["content"]) for m in history) // 4 + 300,
                              "request": {"messages": history}})
            turns.append(calls)
        trace.append({"id": str(s), "turns": turns})
    return trace


def test_same_input_gives_the_same_result() -> None:
    runs = [simulate(_trace(), "prefix", 2, 0.4, 120, 1, Settings()) for _ in range(2)]
    assert runs[0] == runs[1] and runs[0]["turns"] > 0
    assert 0 < simulate(_trace(), "prefix", 2, 0.4, 120, 1, Settings(), ramp=50)["turns"] < runs[0]["turns"]


@pytest.mark.parametrize("replicas", [4])
def test_prefix_routing_hits_more_than_round_robin(replicas) -> None:
    hit = {p: simulate(_trace(), p, replicas, 0.3 * replicas, 200, 1, Settings())["hit"] for p in ("round_robin", "prefix")}
    assert hit["prefix"] > hit["round_robin"] + 5
