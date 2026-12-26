import pytest

from router.policy import Replica
from scripts.other_routers import OTHERS
from scripts.router_sim import simulate
from scripts.vllm_sim import Engine, Sequence, Settings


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


def test_refusing_new_turns_helps_only_under_overload() -> None:
    def good(rate: float, limit: int) -> dict[str, float]:
        return simulate(_trace(), "prefix", 1, rate, 300, 1, Settings(), max_inflight=limit)

    assert good(0.05, 10) == good(0.05, 0)
    without, limited = good(0.8, 0), good(0.8, 10)
    assert limited["shed"] > 0 == without["shed"] and limited["slo"] > without["slo"] + 20


def test_the_rules_of_other_routers() -> None:
    replicas, engines = [Replica("a", inflight=4), Replica("b", inflight=1)], [Engine(Settings()), Engine(Settings())]
    replicas[0].remember([b"1", b"2"])
    choose = {name: rule(replicas, engines, [b"1", b"2"], "s", 0) for name, rule in OTHERS.items()}
    assert choose["llmd"] == choose["stack_prefix"] == 0  # the cache, and no queue
    assert choose["stack_loadaware"] == 1  # 1 - 0.6 against 0 + 0.6
    engines[0].private = engines[0].total  # full
    engines[0].add(Sequence([], 10, 10))
    assert OTHERS["llmd"](replicas, engines, [b"1", b"2"], "s", 0) == 1  # 3 against 2 + 2
    assert len({OTHERS["stack_session"](replicas, engines, [], str(n), n) for n in range(20)}) == 2
    assert simulate(_trace(), "llmd", 2, 0.4, 120, 1, Settings())["turns"] > 0


def test_the_real_cache_contents_tell_no_more_than_the_guess() -> None:
    guess, known = (simulate(_trace(), p, 4, 1.2, 200, 1, Settings()) for p in ("prefix", "known"))
    assert known["turns"] and abs(known["hit"] - guess["hit"]) < 5


def test_two_routers_need_a_sticky_entry() -> None:
    def hit(**more) -> float:
        return simulate(_trace(), "prefix", 4, 1.2, 200, 1, Settings(), **more)["hit"]

    assert hit(routers=2, sticky=True) > hit(routers=2) + 3
    assert abs(hit(routers=2, sticky=True) - hit()) < 5


def test_losing_a_router_breaks_what_it_streams_and_the_others_take_over() -> None:
    def run(**more) -> dict[str, float]:
        return simulate(_trace(), "prefix", 4, 1.2, 200, 1, Settings(), **more)

    alone, pair = run(lose_router=True), run(lose_router=True, routers=2, sticky=True)
    assert run()["broken"] == 0 < pair["broken"] < alone["broken"]
    assert pair["turns"] == run(routers=2, sticky=True)["turns"]


def test_a_lost_routers_share_of_the_limit_goes_to_the_others() -> None:
    def run(**more) -> dict[str, float]:
        return simulate(_trace(), "prefix", 2, 1.6, 300, 1, Settings(), max_inflight=6, **more)

    assert run()["shed"] > 0 and run()["shed_after"] > 0
    pair, lost = run(routers=2, sticky=True), run(routers=2, sticky=True, lose_router=True)
    assert abs(lost["shed"] - pair["shed"]) < 10


def test_engines_on_one_gpu_slow_each_other_down() -> None:
    def p50(replicas: int, rate: float, factor: float) -> float:
        return simulate(_trace(), "prefix", replicas, rate, 200, 1, Settings(), shared_gpu=factor)["p50"]

    assert p50(2, 0.4, 2.2) > 1.3 * p50(2, 0.4, 1.0)
    assert p50(1, 0.2, 2.2) == p50(1, 0.2, 1.0)  # alone, there is nobody to share with
