import asyncio
import gc
import json
import random
import re
import time

import httpx
import pytest

from router.main import RelayResponse, create_app
from router.policy import BLOCK_CHARS, Picker, Replica, prefix_hashes


def chat(*contents: str, system: str = "s" * 2000) -> dict:
    return {"model": "m", "messages": [{"role": "system", "content": system}, *({"role": "user", "content": c} for c in contents)]}


# --- policy ----------------------------------------------------------------


def test_a_longer_conversation_extends_the_chain() -> None:
    first, longer = prefix_hashes(chat("a" * 1000)), prefix_hashes(chat("a" * 1000, "b" * 1000))
    assert longer[: len(first)] == first and len(longer) > len(first)


def test_an_early_change_changes_every_later_hash() -> None:
    one, two = prefix_hashes(chat("x" * 3000)), prefix_hashes(chat("x" * 3000, system="t" + "s" * 1999))
    assert not set(one) & set(two)


def test_other_tools_or_model_do_not_match() -> None:
    body = chat("hi")
    assert prefix_hashes(body)[0] != prefix_hashes(body | {"tools": [{"name": "t"}]})[0]
    assert prefix_hashes(body)[0] != prefix_hashes(body | {"model": "other"})[0]


def test_prefix_policy_returns_to_the_replica_with_the_cache() -> None:
    picker = Picker([Replica("a"), Replica("b"), Replica("c")])
    chain = prefix_hashes(chat("q" * 2000))
    home = picker.pick(chain)
    home.remember(chain)
    assert all(picker.pick(chain) is home for _ in range(5))


def test_a_popular_prefix_spills_over_when_its_replica_is_busy() -> None:
    a, b = Replica("a"), Replica("b")
    chain = prefix_hashes(chat("q" * 2000))
    a.remember(chain)
    picker = Picker([a, b], load_factor=1.25)
    a.inflight, b.inflight = 6, 1  # limit = ceil(1.25 * 8 / 2) = 5
    assert picker.pick(chain) is b


def test_round_robin_and_least_loaded() -> None:
    a, b = Replica("a"), Replica("b", inflight=3)
    turns = [Picker([a, b], "round_robin")]
    assert {turns[0].pick([]).url for _ in range(2)} == {"a", "b"}
    assert all(Picker([a, b], "least_loaded").pick([]) is a for _ in range(3))


def test_the_work_policy_sees_a_huge_prompt_where_counting_requests_does_not() -> None:
    huge, small = Replica("a", inflight=1, pending=160), Replica("b", inflight=3, pending=3)
    chain = prefix_hashes(chat("q" * 2000))
    assert Picker([huge, small], "work").pick(chain) is small
    assert Picker([huge, small], "prefix").pick(chain) is huge


def test_the_work_policy_follows_the_cache_until_waiting_costs_more() -> None:
    home, other = Replica("a"), Replica("b")
    chain = [b"1", b"2", b"3", b"4"]
    home.remember(chain)
    home.pending = 31
    assert Picker([home, other], "work").pick(chain) is home  # 31 < 8 x 4
    home.pending = 33
    assert Picker([home, other], "work").pick(chain) is other
    # Nothing to compute anywhere, as for a very short prompt: fewest requests.
    assert Picker([Replica("a", inflight=2), Replica("b", inflight=1)], "work").pick([]).url == "b"


@pytest.mark.anyio
@pytest.mark.parametrize("fails", [False, True])
async def test_pending_work_ends_with_the_first_byte_or_the_failure(fails) -> None:
    seen = []

    def handler(request):
        seen.append(sum(r.pending for r in replicas))
        if fails:
            raise httpx.ReadError("gone")

        async def body():
            yield b"first"
            seen.append(sum(r.pending for r in replicas))
            yield b"second"

        stream = Stream([])
        stream.__class__ = type("Lazy", (Stream,), {"__aiter__": lambda self: body()})
        return httpx.Response(200, stream=stream)

    replicas, client = setup(handler, "work")
    await client.post("/v1/chat/completions", json=chat("q" * 2000))
    assert seen[0] == len(prefix_hashes(chat("q" * 2000)))
    assert fails or seen[1] == 0
    assert all(r.pending == 0 for r in replicas)


def test_unhealthy_and_excluded_replicas_are_not_used() -> None:
    a, b = Replica("a", healthy=False), Replica("b")
    picker = Picker([a, b])
    assert picker.pick([]) is b
    assert picker.pick([], exclude=[b]) is a  # better than refusing
    assert picker.pick([], exclude=[a, b]) is None


def test_memory_keeps_the_shared_beginning_longest() -> None:
    replica = Replica("a", capacity_blocks=3)
    replica.remember([b"1", b"2", b"3", b"4", b"5"])
    assert replica.matched([b"1", b"2", b"3", b"4", b"5"]) == 3


@pytest.mark.parametrize("bad", [{"policy": "magic"}, {"load_factor": 0.5}])
def test_bad_settings_are_rejected(bad) -> None:
    with pytest.raises(ValueError):
        Picker([Replica("a")], **bad)


# --- HTTP ------------------------------------------------------------------


class Stream(httpx.AsyncByteStream):
    def __init__(self, chunks, error=None):
        self.chunks, self.error, self.closed = chunks, error, False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error:
            raise self.error

    async def aclose(self):
        self.closed = True


def setup(handler, policy="prefix"):
    replicas = [Replica("http://a"), Replica("http://b")]
    app = create_app(Picker(replicas, policy), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return replicas, httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router")


@pytest.mark.anyio
async def test_the_answer_is_passed_through_and_counted() -> None:
    seen = []

    def handler(request):
        seen.append((request.url.host, json.loads(request.content), request.headers.get("authorization"), request.headers.get("cookie")))
        return httpx.Response(200, stream=Stream([b"data: 1\n\n", b"data: [DONE]\n\n"]), headers={"content-type": "text/event-stream"})

    replicas, client = setup(handler)
    body = chat("q" * BLOCK_CHARS)
    answers = [await client.post("/v1/chat/completions", json=body, headers={"authorization": "Bearer k", "cookie": "c"}) for _ in range(3)]

    assert answers[0].text == "data: 1\n\ndata: [DONE]\n\n"
    assert answers[0].headers["content-type"].startswith("text/event-stream")
    assert len({host for host, *_ in seen}) == 1  # same prompt, same replica
    assert seen[0][1] == body and seen[0][2] == "Bearer k" and seen[0][3] is None
    assert all(r.inflight == 0 for r in replicas)
    metrics = (await client.get("/metrics")).text
    assert f'router_requests_total{{replica="http://{seen[0][0]}",status="200"}} 3.0' in metrics
    blocks = len(prefix_hashes(body))
    assert f"router_matched_blocks_total {2 * blocks:.1f}" in metrics and f"router_prompt_blocks_total {3 * blocks:.1f}" in metrics


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["connect", 500, 503])
async def test_a_failure_before_the_first_byte_moves_to_another_replica(failure) -> None:
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        if len(hosts) == 1:
            if failure == "connect":
                raise httpx.ConnectError("refused")
            return httpx.Response(failure, stream=Stream([]))
        return httpx.Response(200, stream=Stream([b'{"ok": true}']))

    replicas, client = setup(handler)
    answer = await client.post("/v1/chat/completions", json=chat("hi"))

    assert answer.json() == {"ok": True} and len(set(hosts)) == 2
    assert all(r.inflight == 0 for r in replicas)
    # A refused connection means the replica is gone; 503 only means it is busy.
    assert sum(not r.healthy for r in replicas) == (failure == "connect")


@pytest.mark.anyio
async def test_no_replica_left_is_a_503_and_not_ready() -> None:
    def handler(request):
        raise httpx.ConnectError("refused")

    _, client = setup(handler)
    answer = await client.post("/v1/chat/completions", json=chat("hi"))
    assert answer.status_code == 503 and answer.headers["retry-after"] == "2"
    assert (await client.get("/health")).status_code == 503


def many(handler, number: int) -> tuple[list[Replica], httpx.AsyncClient]:
    replicas = [Replica(f"http://{n}") for n in range(number)]
    app = create_app(Picker(replicas), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return replicas, httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router")


@pytest.mark.anyio
@pytest.mark.parametrize("number", [2, 4])
async def test_a_request_that_breaks_every_engine_takes_none_out(number) -> None:
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(500, stream=Stream([b'{"error": "why"}']))

    replicas, client = many(handler, number)
    answer = await client.post("/v1/chat/completions", json=chat("poison"))
    assert answer.status_code == 500 and answer.json() == {"error": "why"}  # the engine's reason, not ours
    assert len(hosts) == len(set(hosts)) == 2
    for _ in range(20):  # the client tries again and again
        await client.post("/v1/chat/completions", json=chat("poison"))
    assert all(r.healthy for r in replicas)


@pytest.mark.anyio
async def test_two_broken_replicas_do_not_hide_behind_each_other() -> None:
    replicas, client = many(lambda _: httpx.Response(500, stream=Stream([b"{}"])), 2)
    for n in range(10):
        await client.post("/v1/chat/completions", json=chat(f"question {n}"))
    assert [r.healthy for r in replicas] == [False, False]


@pytest.mark.anyio
async def test_the_same_request_on_the_same_broken_replica_counts_every_time() -> None:
    """A user who repeats a question returns to the same replica."""
    broken = httpx.ReadError("gone")
    replicas, client = many(lambda r: httpx.Response(200, stream=Stream([b"half"], broken)), 1)
    for _ in range(3):
        with pytest.raises(httpx.HTTPError):
            await client.post("/v1/chat/completions", json=chat("hi"))
    assert not replicas[0].healthy


@pytest.mark.anyio
async def test_a_client_error_is_not_retried() -> None:
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, stream=Stream([b'{"error": "too long"}']))

    replicas, client = setup(handler)
    answer = await client.post("/v1/chat/completions", json=chat("hi"))
    assert answer.status_code == 400 and len(calls) == 1 and all(r.healthy for r in replicas)


@pytest.mark.anyio
async def test_a_broken_stream_is_not_replayed_on_another_replica() -> None:
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, stream=Stream([b"half"], httpx.ReadError("gone")))

    replicas, client = setup(handler)
    with pytest.raises(httpx.HTTPError):
        await client.post("/v1/chat/completions", json=chat("hi"))
    assert len(calls) == 1 and all(r.inflight == 0 for r in replicas)
    # One broken stream is a warning; three failures in a row take a replica out.
    assert sorted(r.request_failures for r in replicas) == [0, 1] and all(r.healthy for r in replicas)


@pytest.mark.anyio
async def test_a_replica_that_dies_after_the_headers_is_replaced() -> None:
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        if len(hosts) == 1:
            return httpx.Response(200, stream=Stream([], httpx.ReadError("gone")))
        return httpx.Response(200, stream=Stream([b"answer"]))

    replicas, client = setup(handler)
    answer = await client.post("/v1/chat/completions", json=chat("hi"))
    assert answer.text == "answer" and len(set(hosts)) == 2 and all(r.inflight == 0 for r in replicas)


@pytest.mark.anyio
async def test_a_client_that_leaves_during_the_prefill_cancels_the_upstream_call() -> None:
    started, leave, cancelled = asyncio.Event(), asyncio.Event(), []

    async def handler(request):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(1)
            raise

    replicas = [Replica("http://a")]
    app = create_app(Picker(replicas), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    messages = [{"type": "http.request", "body": json.dumps(chat("hi")).encode()}]

    async def receive():
        if messages:
            return messages.pop()
        await leave.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b"", "asgi": {"version": "3.0"}}
    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(started.wait(), 5)
    leave.set()
    await asyncio.wait_for(task, 5)
    await asyncio.sleep(0)
    assert cancelled and replicas[0].inflight == 0


@pytest.mark.anyio
async def test_three_failed_health_checks_take_a_replica_out(monkeypatch) -> None:
    monkeypatch.setattr("router.main.HEALTH_INTERVAL_S", 0.01)
    checks = []

    def handler(request):
        checks.append(1)
        return httpx.Response(500)

    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with app.router.lifespan_context(app):
        while replica.healthy:
            assert len(checks) <= 3
            await asyncio.sleep(0.001)
    assert replica.failures >= 3


@pytest.mark.anyio
async def test_a_client_that_leaves_frees_the_slot_and_closes_upstream() -> None:
    class Slow(Stream):
        async def __aiter__(self):
            yield b"first"
            await asyncio.sleep(30)

    stream = Slow([])
    replicas = [Replica("http://a")]
    app = create_app(Picker(replicas), httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=stream))))
    first, leave = asyncio.Event(), asyncio.Event()
    body, sent = json.dumps(chat("hi")).encode(), []

    async def receive():
        if not sent or sent[0] != "body":
            sent.insert(0, "body")
            return {"type": "http.request", "body": body}
        await leave.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("body"):
            first.set()

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b"", "asgi": {"version": "3.0", "spec_version": "2.0"}}
    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(first.wait(), 5)
    assert replicas[0].inflight == 1
    leave.set()
    await asyncio.wait_for(task, 5)
    assert replicas[0].inflight == 0 and stream.closed


@pytest.mark.anyio
async def test_a_client_that_leaves_before_the_first_byte_frees_the_slot() -> None:
    # The generator never starts here, so its own cleanup would not run.
    stream = Stream([b"x"])
    replicas = [Replica("http://a")]
    app = create_app(Picker(replicas), httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=stream))))
    body = json.dumps(chat("hi")).encode()

    sent = []

    async def receive():
        if sent:
            await asyncio.Event().wait()
        sent.append(1)
        return {"type": "http.request", "body": body}

    async def send(message):
        raise OSError("client is gone")

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b"", "asgi": {"version": "3.0", "spec_version": "2.4"}}
    with pytest.raises(Exception):
        await app(scope, receive, send)
    assert replicas[0].inflight == 0 and stream.closed


@pytest.mark.anyio
@pytest.mark.parametrize("content", [b"not json", b"[1]"])
async def test_a_bad_body_is_a_400(content) -> None:
    _, client = setup(lambda r: httpx.Response(200))
    assert (await client.post("/v1/chat/completions", content=content)).status_code == 400


def test_update_keeps_the_memory_of_known_replicas() -> None:
    old = Replica("http://a")
    old.remember([b"1"])
    picker = Picker([old, Replica("http://b")])
    picker.update(["http://a", "http://c"])
    assert picker.replicas[0] is old and old.matched([b"1"]) == 1
    assert [(r.url, r.healthy) for r in picker.replicas] == [("http://a", True), ("http://c", False)]


@pytest.mark.anyio
async def test_the_router_follows_the_service(monkeypatch) -> None:
    monkeypatch.setattr("router.main.HEALTH_INTERVAL_S", 0.005)
    pods = ["http://a"]

    async def discover(target):
        if not pods:
            raise OSError("no such host")
        return list(pods)

    monkeypatch.setattr("router.main.discover", discover)
    picker = Picker([])
    app = create_app(picker, httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))), target="vllm:8000")

    async def up() -> list[str]:
        await asyncio.sleep(0.05)
        return [r.url for r in picker.replicas if r.healthy]

    async with app.router.lifespan_context(app):
        assert await up() == ["http://a"]
        pods.append("http://b")
        assert await up() == ["http://a", "http://b"]
        pods.remove("http://a")
        assert await up() == ["http://b"]
        pods.clear()  # DNS trouble must not empty the list
        assert await up() == ["http://b"]


def test_a_replica_that_comes_back_with_running_requests_is_not_idle() -> None:
    picker = Picker([Replica("http://a", inflight=5), Replica("http://b")])
    busy = picker.replicas[0]
    picker.update(["http://b"])
    assert picker.leaving == [busy] and picker.pick([]).url == "http://b"
    picker.update(["http://a", "http://b"])
    assert picker.replicas[0] is busy and picker.leaving == []


@pytest.mark.anyio
async def test_ready_stays_up_when_every_check_fails(monkeypatch) -> None:
    monkeypatch.setattr("router.main.HEALTH_INTERVAL_S", 0.01)
    status = {"code": 503}
    replica = Replica("http://a", healthy=False)
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(status["code"]))))

    async def until(condition) -> None:
        async with asyncio.timeout(5):
            while not condition():
                await asyncio.sleep(0.01)

    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
        await until(lambda: replica.failures)
        assert (await client.get("/ready")).status_code == 503  # never had a replica
        status["code"] = 200
        await until(lambda: replica.healthy)
        status["code"] = 503
        await until(lambda: not replica.healthy)
        assert (await client.get("/ready")).status_code == 200
        assert (await client.get("/health")).status_code == 503


@pytest.mark.anyio
async def test_each_attempt_is_logged_with_a_clean_id(caplog) -> None:
    app = create_app(Picker([Replica("http://a")]), httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Stream([b"{}"])))))
    with caplog.at_level("INFO", logger="uvicorn.error"):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
            await client.post("/v1/chat/completions", json=chat("private words"), headers={"x-request-id": 'req-1" {x}'})
    line = json.loads(caplog.records[-1].message)
    assert line["request_id"] == "req-1x" and line["replica"] == "http://a" and line["attempt"] == 1
    assert "private words" not in caplog.text


@pytest.mark.anyio
async def test_a_hung_engine_that_still_answers_health_checks_loses_its_requests(monkeypatch) -> None:
    for name, value in (("HEALTH_INTERVAL_S", 0.01), ("STALL_S", 0.1), ("STALL_CHECK_S", 0.01)):
        monkeypatch.setattr(f"router.main.{name}", value)

    async def server(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(200)
        if request.url.host == "hung":
            await asyncio.sleep(60)
        return httpx.Response(200, stream=Stream([b"{}"]))

    hung, good = Replica("http://hung"), Replica("http://good", inflight=1)  # so that the first pick is the hung one
    app = create_app(Picker([hung, good], "least_loaded"), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    good.made_progress(float("inf"))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
        async with asyncio.timeout(5):
            answer = await client.post("/v1/chat/completions", json=chat("hi"))
        assert answer.status_code == 200 and answer.headers["x-routed-to"] == "http://good"
        await asyncio.sleep(0.05)  # /health says 200, but it stays out for a while
        assert not hung.healthy and hung.inflight == 0
        assert 'router_stalls_total{replica="http://hung"} 1.0' in (await client.get("/metrics")).text


def fast(monkeypatch, **more) -> None:
    for name, value in {"HEALTH_INTERVAL_S": 0.01, "STALL_S": 0.1, "STALL_CHECK_S": 0.01, **more}.items():
        monkeypatch.setattr(f"router.main.{name}", value)


def test_silent_time_adds_up_over_requests_but_not_over_idle_time() -> None:
    replica = Replica("a")
    replica.began(0)
    replica.ended(30)  # the client gave up
    replica.began(1000)
    assert replica.silent_s(1031) == 61
    replica.made_progress(1031)
    assert replica.silent_s(1032) == 1


@pytest.mark.anyio
async def test_a_replica_that_recovers_starts_with_a_clean_record(monkeypatch) -> None:
    fast(monkeypatch)
    replica = Replica("http://a", healthy=False)
    replica.began(0)
    replica.ended(1000)  # a long silence before it was taken out
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))))
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        while not replica.healthy:
            await asyncio.sleep(0.01)
    replica.began(2000)
    assert replica.silent_s(2001) == 1


@pytest.mark.anyio
async def test_a_hung_engine_is_found_although_every_client_gives_up_earlier(monkeypatch) -> None:
    fast(monkeypatch)

    async def server(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(200)
        if request.url.host == "hung":
            await asyncio.sleep(60)
        return httpx.Response(200, stream=Stream([b"{}"]))

    hung, good = Replica("http://hung"), Replica("http://good")
    hung.remember(prefix_hashes(chat("hi")))
    app = create_app(Picker([hung, good]), httpx.AsyncClient(transport=httpx.MockTransport(server)))

    async def ask() -> int:
        """One request whose client leaves after 0.05 s, half the stall time."""
        body, status = [{"type": "http.request", "body": json.dumps(chat("hi")).encode()}], []

        async def receive():
            if body:
                return body.pop()
            await asyncio.sleep(0.05)
            return {"type": "http.disconnect"}

        async def send(message):
            status.append(message.get("status"))

        await app({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b"", "asgi": {"version": "3.0"}}, receive, send)
        return status[0]

    async with app.router.lifespan_context(app):
        async with asyncio.timeout(5):
            answers = [await ask() for _ in range(6)]
    assert answers[0] == 499 and answers[-1] == 200 and not hung.healthy


@pytest.mark.anyio
@pytest.mark.parametrize("working", [True, False])
async def test_a_long_silent_answer_is_not_a_stall_while_the_engine_makes_tokens(monkeypatch, working) -> None:
    fast(monkeypatch)
    tokens = 0

    async def server(request: httpx.Request) -> httpx.Response:
        nonlocal tokens
        if request.url.path == "/metrics":
            tokens += working
            return httpx.Response(200, text=f'vllm:generation_tokens_total{{model_name="m"}} {tokens}.0\n')
        if request.url.path == "/v1/chat/completions":
            await asyncio.sleep(0.4)  # four times the stall time
            return httpx.Response(200, stream=Stream([b"{}"]))
        return httpx.Response(200)

    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
        answer = await client.post("/v1/chat/completions", json=chat("hi"))
    assert (answer.status_code, replica.healthy) == ((200, True) if working else (503, False))


@pytest.mark.anyio
@pytest.mark.parametrize(("error", "visited"), [(httpx.ReadError("crashed"), 2), (httpx.ConnectError("refused"), 4)])
async def test_a_request_that_crashes_engines_does_not_visit_them_all(error, visited) -> None:
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        raise error

    app = create_app(Picker([Replica(f"http://{n}") for n in "abcd"]), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
        assert (await client.post("/v1/chat/completions", json=chat("hi"))).status_code == 503
    assert len(hosts) == len(set(hosts)) == visited


@pytest.mark.anyio
@pytest.mark.parametrize("status", [500, 503])
async def test_a_replica_that_fails_requests_is_taken_out_although_health_is_fine(monkeypatch, status) -> None:
    fast(monkeypatch)

    def server(request: httpx.Request) -> httpx.Response:
        bad = request.url.host == "bad" and request.url.path == "/v1/chat/completions"
        return httpx.Response(status if bad else 200, stream=Stream([b"{}"]))

    bad, good = Replica("http://bad"), Replica("http://good")
    bad.remember(prefix_hashes(chat("hi")))
    app = create_app(Picker([bad, good]), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
        answers = []
        for _ in range(8):
            answers.append((await client.post("/v1/chat/completions", json=chat("hi"))).status_code)
            await asyncio.sleep(0.03)  # several passing health checks
    assert not bad.healthy and set(answers) == {200}  # each was tried again on the other


@pytest.mark.anyio
async def test_a_hanging_name_lookup_does_not_stop_the_health_checks(monkeypatch) -> None:
    fast(monkeypatch)
    monkeypatch.setattr("router.main.discover", lambda _: asyncio.sleep(60))
    monkeypatch.setattr("router.main.DISCOVER_S", 0.01)
    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(500))), target="vllm:8000")
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        while replica.healthy:
            await asyncio.sleep(0.01)


@pytest.mark.anyio
async def test_a_huge_body_is_refused(monkeypatch) -> None:
    monkeypatch.setattr("router.main.MAX_BODY_BYTES", 1000)
    _, client = setup(lambda _: httpx.Response(200))
    assert (await client.post("/v1/chat/completions", json=chat("hi"))).status_code == 413
    assert (await client.get("/live")).status_code == 200


@pytest.mark.anyio
async def test_the_only_replica_is_used_again_as_soon_as_it_works(monkeypatch) -> None:
    """It stays marked as down for a while, but refusing without trying helps nobody."""
    fast(monkeypatch)
    hung = True

    async def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and hung:
            await asyncio.sleep(60)
        return httpx.Response(200, stream=Stream([b"{}"]))

    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client, asyncio.timeout(5):
        assert (await client.post("/v1/chat/completions", json=chat("hi"))).status_code == 503
        # Still hung: a last try gets its own full time, and then ends.
        assert (await client.post("/v1/chat/completions", json=chat("hi"))).status_code == 503
        hung = False
        assert (await client.post("/v1/chat/completions", json=chat("hi"))).status_code == 200
        assert not replica.healthy


@pytest.mark.anyio
async def test_counters_with_alerts_exist_before_the_first_event(monkeypatch) -> None:
    fast(monkeypatch)
    replica = Replica("http://a", healthy=False)
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client, asyncio.timeout(5):
        while not replica.healthy:
            await asyncio.sleep(0.01)
        text = (await client.get("/metrics")).text
    assert 'router_stalls_total{replica="http://a"} 0.0' in text and 'router_retries_total{replica="http://a"} 0.0' in text


@pytest.mark.anyio
async def test_a_stalled_replica_comes_back_only_when_it_makes_a_token(monkeypatch) -> None:
    fast(monkeypatch, EJECT_S=0.02, ANSWER_S=0.02)
    hung = True

    async def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if request.url.path == "/v1/chat/completions" and hung:
            await asyncio.wait_for(asyncio.Event().wait(), request.extensions["timeout"]["read"])
        return httpx.Response(200, stream=Stream([b"{}"]))

    async def handler(request: httpx.Request) -> httpx.Response:
        try:
            return await server(request)
        except TimeoutError as exc:
            raise httpx.ReadTimeout("no token") from exc

    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=None))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client, asyncio.timeout(5):
        assert (await client.post("/v1/chat/completions", json=chat("hi"))).status_code == 503
        for _ in range(20):  # long after EJECT_S, with /health at 200
            await asyncio.sleep(0.01)
            assert not replica.healthy
        hung = False
        while not replica.healthy:
            await asyncio.sleep(0.01)
        assert not replica.must_answer


def failing(kind: str) -> httpx.Response:
    if kind == "500":
        return httpx.Response(500, stream=Stream([b"{}"]))
    return httpx.Response(200, stream=Stream([b'data: {"error": {"message": "x", "code": 500}}\n\ndata: [DONE]\n\n']))


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["500", "stream error"])
async def test_a_failing_replica_is_tested_with_our_own_request_first(monkeypatch, kind) -> None:
    fast(monkeypatch, EJECT_S=0.02)
    broken, users, keys = True, [], set()
    monkeypatch.setenv("VLLM_API_KEY", "k")

    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            keys.add(request.headers.get("authorization"))
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(200)
        if json.loads(request.content).get("max_tokens") != 1:
            users.append(request.url.host)
        if request.url.host == "a" and broken:
            return failing(kind)
        return httpx.Response(200, stream=Stream([b"data: {}\n\n"]))

    bad, good = Replica("http://a"), Replica("http://b")
    app = create_app(Picker([bad, good], "least_loaded"), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client, asyncio.timeout(5):
        for _ in range(40):  # many times EJECT_S, with /health at 200
            await client.post("/v1/chat/completions", json=chat("hi"))
            await asyncio.sleep(0.005)
        assert users.count("a") == 3 and not bad.healthy
        broken = False
        while not bad.healthy:
            await asyncio.sleep(0.01)
    assert keys == {"Bearer k"}


@pytest.mark.anyio
async def test_without_the_api_key_health_decides(monkeypatch) -> None:
    fast(monkeypatch, EJECT_S=0.02)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    replica = Replica("http://a", healthy=False, must_answer=True)
    server = httpx.MockTransport(lambda request: httpx.Response(200 if request.url.path == "/health" else 401))
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=server))
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        while not replica.healthy:
            await asyncio.sleep(0.01)


def test_the_limit_holds_when_no_replica_is_healthy() -> None:
    a, b = Replica("a", healthy=False, inflight=5), Replica("b", healthy=False, inflight=5)
    assert Picker([a, b]).full(5) and not Picker([a, b]).full(6)
    # A dead replica stays empty. It must not switch the limit off for the other one.
    assert Picker([a, Replica("dead", healthy=False)]).full(5)
    # Each version has its own limit; without a healthy new one its share goes to the old.
    new = Replica("new", inflight=1, canary=True)
    assert Picker([a, new]).full(5) and not Picker([a, new]).full(5, canary=True)
    assert not Picker([a, new]).full(6) and Picker([Replica("old"), new]).full(1, canary=True)
    new.healthy = False
    assert Picker([a, new]).full(5, canary=True)
    assert not Picker([a, Replica("c", inflight=1)]).full(5)


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["works", "still broken"])
async def test_an_answer_to_a_user_brings_the_only_replica_back(monkeypatch, kind) -> None:
    """A busy replica may be too slow for the test request, and all users are waiting for it."""
    fast(monkeypatch, EJECT_S=0.02)
    broken = True

    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            raise httpx.ReadTimeout("too busy")
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(200)
        return failing("500") if broken else httpx.Response(200, stream=Stream([b"data: {}\n\n"]))

    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client, asyncio.timeout(5):
        for _ in range(3):
            await client.post("/v1/chat/completions", json=chat("hi"))
        assert not replica.healthy
        broken = kind != "works"
        await client.post("/v1/chat/completions", json=chat("hi"))
        await asyncio.sleep(0.2)
        assert replica.healthy == (kind == "works")


def test_a_slow_client_is_not_silence_of_the_replica() -> None:
    replica = Replica("a")
    replica.began(0)
    replica.made_progress(1)
    replica.pause(1)  # the client reads for 100 s
    assert replica.silent_s(101) == 0 and replica.inflight == 1
    replica.wait(101)
    assert replica.silent_s(106) == 5
    replica.ended(106)
    assert replica.silent_s(200) == 0 and replica.inflight == 0


@pytest.mark.anyio
async def test_a_client_that_leaves_while_reading_is_counted_once() -> None:
    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Stream([b"x"] * 5)))))
    body = json.dumps(chat("hi")).encode()
    sent, left = [], asyncio.Event()

    async def receive():
        if not sent:
            sent.append(None)
            return {"type": "http.request", "body": body, "more_body": False}
        await left.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            left.set()
            await asyncio.sleep(60)

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [(b"content-type", b"application/json")], "query_string": b"", "http_version": "1.1"}
    async with asyncio.timeout(5):
        await app(scope, receive, send)
    assert replica.inflight == 0 and replica._waiting == 0


@pytest.mark.anyio
async def test_router_pods_share_the_limit_and_take_over_that_of_a_lost_one(monkeypatch) -> None:
    fast(monkeypatch, STALL_S=60)  # the requests in flight here never end
    monkeypatch.setenv("ROUTER_MAX_INFLIGHT", "5")
    monkeypatch.setenv("ROUTER_PEERS", "routers:9000")
    peers: list[str] | None = ["http://r1", "http://r2"]

    async def discover(_: str) -> list[str]:
        if peers is None:
            raise OSError("DNS is down")
        return peers

    monkeypatch.setattr("router.main.discover", discover)
    replica = Replica("http://a")
    handler = httpx.MockTransport(lambda request: httpx.Response(200, stream=Stream([b"{}"])))
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=handler))

    async def status(inflight: int) -> int:
        await asyncio.sleep(0.05)  # a few lookups
        while replica.inflight < inflight:  # not set directly: the stall clock starts here
            replica.began(time.monotonic())
        return (await client.post("/v1/chat/completions", json=chat("q"), headers={"x-sheddable": "1"})).status_code

    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
        assert (await status(2), await status(3)) == (200, 429)  # half of 5, rounded up
        peers = None
        assert await status(3) == 429  # keeps the last count
        peers = ["http://r1"]
        assert (await status(4), await status(5)) == (200, 429)


@pytest.mark.anyio
async def test_new_turns_are_refused_when_every_replica_is_full(monkeypatch) -> None:
    monkeypatch.setenv("ROUTER_MAX_INFLIGHT", "2")
    replicas, client = setup(lambda request: httpx.Response(200, stream=Stream([b"{}"])))
    new = {"x-sheddable": "1"}

    async def status(headers) -> int:
        return (await client.post("/v1/chat/completions", json=chat("q"), headers=headers)).status_code

    replicas[0].inflight, replicas[1].inflight = 2, 1
    assert await status(new) == 200  # one has room
    replicas[1].inflight = 2
    answer = await client.post("/v1/chat/completions", json=chat("q"), headers=new)
    assert answer.status_code == 429 and answer.headers["retry-after"]
    assert await status({}) == 200  # a later call of a turn, or a client that did not opt in
    replicas[0].healthy = False  # its room does not count
    replicas[0].inflight = 0
    assert await status(new) == 429
    assert "router_shed_total 2.0" in (await client.get("/metrics")).text


@pytest.mark.anyio
async def test_nothing_is_refused_without_a_limit(monkeypatch) -> None:
    replicas, client = setup(lambda request: httpx.Response(200, stream=Stream([b"{}"])))
    replicas[0].inflight = replicas[1].inflight = 99
    assert (await client.post("/v1/chat/completions", json=chat("q"), headers={"x-sheddable": "1"})).status_code == 200


@pytest.mark.anyio
async def test_the_model_list_comes_from_a_replica_that_answers() -> None:
    down = {"a"}

    def handler(request):
        if request.url.host in down:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"data": []})

    _, client = setup(handler)
    assert [(await client.get("/v1/models")).status_code for _ in range(4)] == [200] * 4
    down.add("b")
    assert (await client.get("/v1/models")).status_code == 503


@pytest.mark.anyio
async def test_only_a_request_that_moved_counts_as_a_retry() -> None:
    def handler(request):
        raise httpx.ConnectError("refused")

    app = create_app(Picker([Replica("http://a")]), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router")
    assert (await client.post("/v1/chat/completions", json=chat("q"))).status_code == 503
    text = (await client.get("/metrics")).text
    assert 'router_retries_total{replica="http://a"} 1.0' not in text and "router_rejections_total 1.0" in text


def test_the_settings_reach_the_right_fields(monkeypatch) -> None:
    """The cache size once went to miss_weight: with the policy "work" load hardly counted."""
    from router.main import picker_from_env

    monkeypatch.delenv("ROUTER_DISCOVER", raising=False)
    monkeypatch.setenv("ROUTER_REPLICAS", "http://a,http://b/")
    monkeypatch.setenv("ROUTER_CANARY_REPLICAS", "http://c")
    monkeypatch.setenv("ROUTER_POLICY", "work")
    monkeypatch.setenv("ROUTER_LOAD_FACTOR", "1.5")
    monkeypatch.setenv("ROUTER_CAPACITY_BLOCKS", "228")
    picker = picker_from_env()
    assert (picker.policy, picker.load_factor, picker.capacity_blocks, picker.miss_weight) == ("work", 1.5, 228, Picker([]).miss_weight)
    assert [(r.url, r.canary, r.capacity_blocks) for r in picker.replicas] == [("http://a", False, 228), ("http://b", False, 228), ("http://c", True, 228)]
    picker.update(["http://d"])
    assert picker.replicas[0].capacity_blocks == 228


async def ask_and_leave(app, after_s: float) -> list[bytes]:
    """A streaming client that disconnects after ``after_s``; the chunks it got."""
    body, got = [{"type": "http.request", "body": json.dumps(chat("hi") | {"stream": True}).encode()}], []

    async def receive():
        if body:
            return body.pop()
        await asyncio.sleep(after_s)
        return {"type": "http.disconnect"}

    async def send(message):
        got.append(message.get("body", b""))

    await app({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b"", "asgi": {"version": "3.0"}}, receive, send)
    return [part for part in got if part]


class HangsAfterOne(httpx.AsyncByteStream):
    """An answer that starts and never goes on."""

    async def __aiter__(self):
        yield b"data: 1\n\n"
        await asyncio.sleep(60)


@pytest.mark.anyio
async def test_the_checks_survive_a_client_that_left_before_its_replica_hung(monkeypatch) -> None:
    """The answer it left behind was still in the books, with a timer that had ended.
    Moving that timer raised in the check loop, and nothing was ever checked again."""
    fast(monkeypatch)
    hung = True

    def server(request: httpx.Request) -> httpx.Response:
        works = not hung or request.url.path != "/v1/chat/completions"
        return httpx.Response(200, stream=Stream([b'{"data": [{"id": "m"}]}']) if works else HangsAfterOne(), headers={"content-type": "text/event-stream"})

    for name, value in (("EJECT_S", 0.05), ("CHECK_S", 0.1)):  # the mock transport has no timeouts
        monkeypatch.setattr(f"router.main.{name}", value)
    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        assert await ask_and_leave(app, 0.03) == [b"data: 1\n\n"]
        told = await ask_and_leave(app, 60)  # stays, and must hear that the replica hangs
        assert b"stopped answering" in told[-1] and not replica.healthy
        hung = False
        while not replica.healthy:  # only the loop can bring it back
            await asyncio.sleep(0.01)


@pytest.mark.anyio
async def test_one_check_that_fails_in_an_unexpected_way_does_not_end_the_loop(monkeypatch) -> None:
    fast(monkeypatch)
    calls = 0

    def server(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.url.host == "odd":
            raise RuntimeError("a bug in our code")
        return httpx.Response(200)

    odd, good = Replica("http://odd"), Replica("http://good", healthy=False)
    app = create_app(Picker([odd, good]), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client, asyncio.timeout(5):
        while calls < 20 or not good.healthy:
            await asyncio.sleep(0.01)
        errors = re.search(r"^router_check_errors_total (\S+)", (await client.get("/metrics")).text, re.M)
        assert errors and float(errors[1]) >= 5


@pytest.mark.anyio
async def test_the_liveness_probe_fails_when_the_checks_have_stopped(monkeypatch) -> None:
    fast(monkeypatch, CHECKS_STOPPED_S=0.1)
    app = create_app(Picker([Replica("http://a")]), httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client:
        async with app.router.lifespan_context(app):
            await asyncio.sleep(0.2)
            assert (await client.get("/live")).status_code == 200
        await asyncio.sleep(0.2)  # the loop has ended
        assert (await client.get("/live")).status_code == 503


@pytest.mark.anyio
async def test_nothing_is_left_after_many_clients_and_faults(monkeypatch) -> None:
    """Clients that stay, leave early and leave late, while engines hang, break and recover."""
    fast(monkeypatch, STALL_S=0.05, EJECT_S=0.02)
    rng, faults = random.Random(1), {"a": "", "b": "", "c": ""}

    class Answer(httpx.AsyncByteStream):
        def __init__(self, host: str) -> None:
            self.host = host

        async def __aiter__(self):
            for _ in range(4):
                if faults[self.host] == "hang":
                    await asyncio.sleep(60)
                if faults[self.host] == "break":
                    raise httpx.ReadError("gone")
                yield b"data: 1\n\n"
                await asyncio.sleep(0.002)

    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            if faults[request.url.host] == "refuse":
                raise httpx.ConnectError("refused")
            return httpx.Response(200, stream=Answer(request.url.host))
        return httpx.Response(200, stream=Stream([b'{"data": [{"id": "m"}]}']))

    async def one() -> None:
        try:
            await ask_and_leave(app, rng.choice([0.001, 0.004, 0.03, 60]))
        except httpx.HTTPError:  # half an answer: the server closes the connection
            pass

    replicas = [Replica(f"http://{host}") for host in faults]
    app = create_app(Picker(replicas), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), asyncio.timeout(30):
        for _ in range(25):
            faults[rng.choice("abc")] = rng.choice(["", "", "hang", "break", "refuse"])
            await asyncio.gather(*(one() for _ in range(10)))
        faults.update(dict.fromkeys(faults, ""))
        while not all(r.healthy for r in replicas):
            await asyncio.sleep(0.01)
    assert [(r.inflight, r._waiting, r.pending) for r in replicas] == [(0, 0, 0)] * 3
    gc.collect()
    # Only of this test: the ones before it may have left some, in saved tracebacks.
    left = [o for o in gc.get_objects() if isinstance(o, RelayResponse) and any(o.replica is r for r in replicas)]
    assert not left


@pytest.mark.anyio
async def test_a_hung_replica_that_leaves_the_service_still_ends_its_streams(monkeypatch) -> None:
    """The readiness probe can remove the pod before the router calls it stalled."""
    fast(monkeypatch)
    pods = ["http://a"]

    async def discover(_: str) -> list[str]:
        return pods

    monkeypatch.setattr("router.main.discover", discover)
    server = lambda request: httpx.Response(  # noqa: E731
        200, stream=HangsAfterOne() if request.url.path == "/v1/chat/completions" else Stream([b"{}"]), headers={"content-type": "text/event-stream"}
    )
    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(server)), target="vllm:8000")
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        stream = asyncio.create_task(ask_and_leave(app, 60))
        while not replica.inflight:
            await asyncio.sleep(0.001)
        pods[:] = ["http://b"]
        assert b"stopped answering" in (await stream)[-1]
    assert replica.inflight == 0


@pytest.mark.anyio
async def test_an_old_health_answer_does_not_let_a_failing_replica_back(monkeypatch) -> None:
    """/health was asked before the requests failed and answered after."""
    fast(monkeypatch)
    asked, answer = asyncio.Event(), asyncio.Event()

    async def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            asked.set()
            await answer.wait()
            return httpx.Response(200)
        return httpx.Response(503, stream=Stream([b"{}"]))

    replica = Replica("http://a")
    app = create_app(Picker([replica]), httpx.AsyncClient(transport=httpx.MockTransport(server)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://router") as client, asyncio.timeout(5):
        await asked.wait()
        for n in range(3):
            await client.post("/v1/chat/completions", json=chat(f"question {n}"))
        assert not replica.healthy
        answer.set()
        await asyncio.sleep(0.05)
        assert not replica.healthy and replica.must_answer


def test_a_stable_pod_with_the_old_address_of_a_canary_is_stable() -> None:
    """The canary is gone and its name no longer resolves, so the router keeps its last address."""
    picker = Picker([])
    picker.update(["http://a"], ["http://c"])
    for _ in range(3):
        picker.update(["http://c"], [r.url for r in picker.replicas if r.canary])
        assert [(r.url, r.canary) for r in picker.replicas] == [("http://c", False)]

