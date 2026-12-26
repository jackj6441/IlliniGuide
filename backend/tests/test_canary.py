import asyncio
import random
import time
from math import comb

import httpx
import pytest

from router.canary import CANARY, ENOUGH, MIN_FAILURES, MIN_OLD, MIN_TIMES, STABLE, WINDOW, Canary, chance, chance_if_equal
from router.main import RelayResponse, create_app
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
    for _ in range(WINDOW):
        slow.record(STABLE, True, 1.0)
        same.record(STABLE, True, 1.0)
    reasons = [slow.record(CANARY, True, 2.5) for _ in range(MIN_TIMES)]
    assert not any(reasons[:-1]) and "first byte" in reasons[-1]
    assert not any(same.record(CANARY, True, 1.8) for _ in range(WINDOW))


def test_a_few_milliseconds_are_not_slow() -> None:
    canary = Canary(0.5)
    for _ in range(WINDOW):
        canary.record(STABLE, True, 0.004)
        assert not canary.record(CANARY, True, 0.010)
        assert not canary.record_left(CANARY, 0.1)


def test_an_equal_version_is_rarely_stopped_by_chance() -> None:
    """500 canary attempts of a version as good as the old one, 3% failures, agent-like spread of times."""
    rng, stopped = random.Random(1), 0
    for _ in range(40):
        canary = Canary(0.05)
        for i in range(10_000):
            canary.record(CANARY if i % 20 == 0 else STABLE, rng.random() > 0.03, rng.lognormvariate(1, 0.6))
        stopped += bool(canary.stopped)
    assert stopped <= 3


@pytest.mark.parametrize("peak", [1500, 4000])
def test_a_peak_that_slows_both_versions_stops_neither(peak) -> None:
    """With the last 500 attempts of the old version, 1,500 requests of peak stopped 60 of 60."""
    stopped = 0
    for seed in range(5):
        rng, canary = random.Random(seed), Canary(0.05)
        for i in range(peak + 4000):
            slow, failing = (4, 0.11) if i < peak else (1, 0.01)
            canary.record(CANARY if i % 20 == 0 else STABLE, rng.random() > failing, slow * rng.lognormvariate(1, 0.6))
        stopped += bool(canary.stopped)
    assert not stopped


def test_a_gap_without_the_new_version_does_not_count() -> None:
    """Peak, then the canary is down while the load falls, then it comes back."""
    rng, canary = random.Random(1), Canary(0.05)
    for i in range(8000):
        slow, group = 4 if i < 2000 else 1, CANARY if i % 20 == 0 else STABLE
        if group == CANARY:
            canary.up = not 2000 <= i < 4000
        assert not canary.record(group if canary.up else STABLE, True, slow * rng.lognormvariate(1, 0.6))


def test_the_old_version_is_kept_as_long_as_the_new_one_is_remembered() -> None:
    canary = Canary(0.5)
    for _ in range(1000):
        canary.record(STABLE, True, 1.0)
    assert len(canary.results[STABLE]) == MIN_OLD  # nothing to compare with yet
    canary.record(CANARY, True, 1.0)
    for _ in range(3000):
        canary.record(STABLE, True, 1.0)
    assert len(canary.results[STABLE]) == 3000


def test_it_passes_only_after_enough_attempts() -> None:
    canary = Canary(0.5)
    for _ in range(ENOUGH - 1):
        canary.record(CANARY, True, 1.0)
    assert not canary.passed
    canary.record(CANARY, True, 1.0)
    assert canary.passed and not Canary(0).passed
    canary.stopped = "a reason"
    assert not canary.passed


def test_rare_failures_that_only_the_new_version_has_are_no_pass() -> None:
    """A real vLLM with a known bug: 5 of 353 attempts failed, 0 of 651 on the old one.
    No 100 attempts in a row were bad enough to stop it, and it was called passed."""
    canary = Canary(0.35)
    for i in range(1, 1005):
        new = i % 20 < 7
        assert not canary.record(CANARY if new else STABLE, not (new and i % 200 == 1), 0.1, str(i).encode())
    assert canary.judged > ENOUGH and canary.doubtful and not canary.passed
    for i in range(6):  # the old version turns out to fail as often
        canary.record(STABLE, False, None, f"old {i}".encode())
    canary.record(CANARY, True, 0.1, b"one more")
    assert canary.passed and not canary.doubtful


def test_the_chance_stays_cheap_and_right_with_many_failures() -> None:
    exact = sum(comb(300, k) * comb(5700, 60 - k) for k in range(6, 61)) / comb(6000, 60)
    assert chance_if_equal(6, 300, 54, 5700) == pytest.approx(exact, rel=1e-5)
    assert chance_if_equal(0, 300, 60, 5700) == pytest.approx(1, abs=1e-6)
    began = time.perf_counter()
    chance_if_equal(1560, 50_000, 28_500, 950_000)  # weeks of traffic at 3% failures
    assert time.perf_counter() - began < 0.05


def test_without_a_canary_nothing_is_remembered() -> None:
    canary = Canary(0)
    for i in range(10):
        canary.record(STABLE, False, None, str(i).encode())
    assert not canary.failures[STABLE] and not canary.results[STABLE]


def test_a_single_failure_is_no_doubt_and_one_bad_client_is_one_failure() -> None:
    canary = Canary(0.05)
    for i in range(20 * (ENOUGH + 100)):
        bad = i % 2000 == 0 and i > 0  # further apart than the window
        canary.record(STABLE if i % 20 else CANARY, not bad, 0.1, b"same" if bad else str(i).encode())
    assert len(canary.failures[CANARY]) == 1 and canary.passed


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
    assert {a.status_code for a in answers} == {200}  # the old version answered instead, and the failures still count
    metrics = (await client.get("/metrics")).text
    assert 'router_canary_failures{version="canary"} 3.0' in metrics and 'router_canary_attempts{version="stable"}' in metrics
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


class Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


WORD = b'data: {"choices": [{"index": 0, "delta": {"content": "hi"}}]}\n\n'
ERROR = b'data: {"error": {"message": "no", "code": 500}}\n\ndata: [DONE]\n\n'
QUOTED = b'data: {"choices": [{"delta": {"content": "\\ndata: {\\"error\\": 1}"}}]}\n\n'


@pytest.mark.anyio
@pytest.mark.parametrize(("chunks", "bad"), [
    ((ERROR,), True), ((WORD, ERROR), True), ((WORD + ERROR,), True),
    ((WORD + ERROR[:9], ERROR[9:]), True), ((WORD, *(bytes([b]) for b in ERROR)), True),
    ((b'data: {"object": "error", "message": "no"}\n\n',), True),
    ((WORD, WORD), False), ((QUOTED,), False), ((WORD, QUOTED[:50], QUOTED[50:]), False),
])
async def test_an_error_inside_a_stream_counts_as_a_failure(chunks, bad) -> None:
    _, canary, client = router(lambda r: httpx.Response(200, stream=Chunks(*chunks)))
    for i in range(MIN_FAILURES):
        answer = await client.post("/v1/chat/completions", json=chat(str(i)) | {"stream": True})
        assert answer.status_code == 200 and answer.content == b"".join(chunks)
    assert bool(canary.stopped) == bad
    assert ('status="stream_error"' in (await client.get("/metrics")).text) == bad


@pytest.mark.anyio
@pytest.mark.parametrize("policy", ["prefix", "least_loaded"])
@pytest.mark.parametrize(("code", "taken_out"), [(500, True), (400, False)])
async def test_a_replica_whose_streams_fail_does_not_attract_all_requests(policy, code, taken_out) -> None:
    """It fails at once, so it is never busy. It got every request. A bad request
    (4xx) is the client's fault."""
    async def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(200)
        if request.url.host == "bad":
            return httpx.Response(200, stream=Chunks(ERROR.replace(b"500", str(code).encode())))
        await asyncio.sleep(0.05)
        return httpx.Response(200, stream=Chunks(WORD))

    replicas = [Replica("http://good"), Replica("http://bad")]
    app = create_app(Picker(replicas, policy), httpx.AsyncClient(transport=httpx.MockTransport(answer)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
        answers = await asyncio.gather(*(client.post("/v1/chat/completions", json=chat(str(i))) for i in range(4)))
        for i in range(30):
            answers.append(await client.post("/v1/chat/completions", json=chat(f"later {i}")))
    assert replicas[1].healthy != taken_out
    assert not taken_out or sum(b"error" in a.content for a in answers) <= 4


@pytest.mark.anyio
async def test_a_version_that_is_not_up_is_reported_and_not_passed() -> None:
    replicas, canary, client = router(lambda r: httpx.Response(200, stream=Stream()))
    replicas[1].healthy = False
    for i in range(5):
        assert (await client.post("/v1/chat/completions", json=chat(str(i)))).status_code == 200
    metrics = (await client.get("/metrics")).text
    assert "router_canary_missed_total 5.0" in metrics and "router_canary_passed 0.0" in metrics
    assert not canary.stopped and not canary.judged and not canary.results[STABLE]
    replicas[1].healthy = True
    await client.post("/v1/chat/completions", json=chat("again"))
    assert canary.up and canary.judged == 1


@pytest.mark.anyio
@pytest.mark.parametrize(("chunk", "silent_s", "status"), [(ERROR, 0, "stream_error"), (WORD, 30, "stalled"), (WORD, 1, "cancelled")])
async def test_a_client_that_leaves_does_not_hide_a_failure(monkeypatch, chunk, silent_s, status) -> None:
    """It leaves when the error arrives, or when nothing comes any more."""
    seen, left, now = [], asyncio.Event(), [1000.0]
    monkeypatch.setattr("router.main.time.monotonic", lambda: now[0])

    async def endless():
        now[0] += silent_s
        left.set()
        await asyncio.sleep(60)
        yield b""

    async def send(message):
        pass

    async def receive():
        await left.wait()
        return {"type": "http.disconnect"}

    class Upstream:
        status_code, headers = 200, {"content-type": "text/event-stream"}

        async def aclose(self) -> None:
            pass

    response = RelayResponse(Upstream(), chunk, endless(), Replica("new"), lambda _, status: seen.append(status), lambda *_: None)
    await response({"type": "http", "asgi": {"spec_version": "2.0"}}, receive, send)
    assert seen == [status]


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
