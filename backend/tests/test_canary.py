import random

import httpx
import pytest

from router.canary import CANARY, MIN_FAILURES, MIN_TIMES, STABLE, WINDOWS, Canary, chance
from router.main import create_app
from router.policy import Picker, Replica


class Stream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"{}"


def chat(first: str, *later: str) -> dict:
    return {"model": "m", "messages": [{"role": "system", "content": "s"}, *({"role": "user", "content": c} for c in (first, *later))]}


def test_the_share_is_kept_and_a_turn_stays_on_one_version() -> None:
    canary = Canary(0.1)
    groups = [canary.group(canary.conversation(chat(f"question {i}"))) for i in range(5000)]
    assert 0.08 < groups.count(CANARY) / 5000 < 0.12
    assert all(canary.group(canary.conversation(chat(f"question {i}", "more", "and more"))) == groups[i] for i in range(200))
    assert {Canary(0).group(Canary.conversation(chat(str(i)))) for i in range(50)} == {STABLE}
    assert {Canary(1).group(Canary.conversation(chat(str(i)))) for i in range(50)} == {CANARY}
    with pytest.raises(ValueError):
        Canary(1.5)


def test_failures_stop_it_for_good() -> None:
    canary = Canary(1)
    for _ in range(MIN_FAILURES - 1):
        assert not canary.record(CANARY, False)
    assert "3 of the last 3" in canary.record(CANARY, False)
    assert canary.group(canary.conversation(chat("hi"))) == STABLE
    assert canary.record(CANARY, False) == ""  # reported once


def test_the_chance_is_a_binomial_tail() -> None:
    assert chance(1, 2, 0.5) == pytest.approx(0.75)
    assert chance(0, 9, 0.1) == 1


def test_failures_that_hit_both_versions_do_not_stop_it() -> None:
    canary = Canary(0.5)
    for i in range(200):
        assert not canary.record(STABLE, i % 5 != 0)
        assert not canary.record(CANARY, i % 5 != 0)


def test_a_much_slower_first_byte_stops_it() -> None:
    slow, same = Canary(0.5), Canary(0.5)
    for _ in range(WINDOWS[CANARY]):
        slow.record(STABLE, True, 1.0)
        same.record(STABLE, True, 1.0)
    reasons = [slow.record(CANARY, True, 2.5) for _ in range(MIN_TIMES)]
    assert not any(reasons[:-1]) and "first byte" in reasons[-1]
    assert not any(same.record(CANARY, True, 1.8) for _ in range(WINDOWS[CANARY]))


def test_an_equal_version_is_rarely_stopped_by_chance() -> None:
    """500 canary attempts of a version as good as the old one, 3% failures, agent-like spread of times."""
    rng, stopped = random.Random(1), 0
    for _ in range(100):
        canary = Canary(0.05)
        for i in range(10_000):
            canary.record(CANARY if i % 20 == 0 else STABLE, rng.random() > 0.03, rng.lognormvariate(1, 0.6))
        stopped += bool(canary.stopped)
    assert stopped <= 5


def test_one_client_that_repeats_a_bad_request_counts_once() -> None:
    canary = Canary(1)
    assert not any(canary.record(CANARY, False, None, b"same") for _ in range(50))
    assert not canary.record(CANARY, False, None, b"second")
    assert canary.record(CANARY, False, None, b"third")


def test_clients_that_give_up_waiting_show_a_slow_version() -> None:
    canary = Canary(0.5)
    for _ in range(MIN_TIMES):
        assert not canary.record_left(CANARY, 30.0)  # nothing to compare with yet
    for _ in range(MIN_TIMES):
        canary.record(STABLE, True, 2.0)
    assert not any(canary.record_left(CANARY, 3.0) for _ in range(100))  # closed pages
    reasons = [canary.record_left(CANARY, 30.0) for _ in range(MIN_TIMES)]
    assert not any(reasons[:-1]) and "30.00 s" in reasons[-1]


# --- in the router ---------------------------------------------------------


def router(handler, share=1.0):
    replicas = [Replica("http://old"), Replica("http://new", canary=True)]
    canary = Canary(share)
    app = create_app(Picker(replicas), httpx.AsyncClient(transport=httpx.MockTransport(handler)), canary=canary)
    return replicas, canary, httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router")


@pytest.mark.anyio
async def test_a_bad_version_is_stopped_and_the_metric_says_so() -> None:
    _, canary, client = router(lambda r: httpx.Response(500 if r.url.host == "new" else 200, stream=Stream()))
    answers = [await client.post("/v1/chat/completions", json=chat(str(i))) for i in range(10)]
    assert [a.status_code for a in answers] == [500] * MIN_FAILURES + [200] * (10 - MIN_FAILURES)
    metrics = (await client.get("/metrics")).text
    assert canary.stopped and "router_canary_active 0.0" in metrics and "router_canary_rollbacks_total 1.0" in metrics


@pytest.mark.anyio
async def test_an_option_the_new_version_refuses_counts_as_a_failure() -> None:
    _, canary, client = router(lambda r: httpx.Response(400 if r.url.host == "new" else 200, stream=Stream()))
    for i in range(MIN_FAILURES):
        await client.post("/v1/chat/completions", json=chat(str(i)))
    assert canary.stopped


@pytest.mark.anyio
async def test_a_request_the_new_version_cannot_take_is_answered_by_the_old_one() -> None:
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(503 if request.url.host == "new" else 200, stream=Stream())

    _, _, client = router(handler)
    assert (await client.post("/v1/chat/completions", json=chat("hi"))).status_code == 200
    assert hosts == ["new", "old"]


def test_the_old_version_never_overflows_into_the_new_one() -> None:
    old, new = Replica("old", inflight=50), Replica("new", canary=True)
    assert Picker([old, new]).pick([]) is old
    assert Picker([old, new]).pick([], canary=True) is new
    assert Picker([old, new]).pick([], exclude=[old]) is None
    new.healthy = False
    assert Picker([old, new]).pick([], canary=True) is old


def test_discovery_keeps_the_two_versions_apart() -> None:
    picker = Picker([Replica("a"), Replica("b")])
    picker.update(["a"], ["b", "c"])
    assert [(r.url, r.canary) for r in picker.replicas] == [("a", False), ("b", True), ("c", True)]
    picker.update(["a", "c"])
    assert [(r.url, r.canary) for r in picker.replicas] == [("a", False), ("c", False)]
