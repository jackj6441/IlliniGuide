import asyncio
from collections import Counter

import httpx
import pytest

from app.services.llm.client import create_llm_client
from app.services.llm.router_entry import AVOID_S, REFRESH_S, RouterEntry, conversation_key
from app.services.llm.schemas import LLMMessage
from app.services.llm.vllm_backend import VLLMRemoteClient, VLLMServerError

PODS = ["http://10.0.0.1:9000", "http://10.0.0.2:9000", "http://10.0.0.3:9000"]
KEYS = [f"conversation {n}".encode() for n in range(600)]
OK = {"choices": [{"message": {"content": "fine"}, "finish_reason": "stop"}]}


class Dns:
    def __init__(self, *pods: str) -> None:
        self.pods, self.calls, self.error, self.now = list(pods), 0, None, 0.0

    async def find(self, name: str) -> list[str]:
        self.calls += 1
        if self.error:
            raise self.error
        return self.pods

    def entry(self) -> RouterEntry:
        return RouterEntry("routers:9000", self.find, lambda: self.now)


def test_all_calls_of_a_turn_have_the_same_key_and_other_questions_another():
    start = [{"role": "system", "content": "rules"}, {"role": "user", "content": "Is ECE 391 hard?"}]
    later = [*start, {"role": "assistant", "content": ""}, {"role": "tool", "content": "{}"}, {"role": "user", "content": "correct it"}]
    assert conversation_key(start) == conversation_key(later)
    assert conversation_key(start) != conversation_key([start[0], {"role": "user", "content": "Is CS 225 hard?"}])
    assert conversation_key([]) == b"[]"


@pytest.mark.anyio
async def test_conversations_are_spread_and_only_those_of_a_lost_pod_move():
    dns = Dns(*PODS)
    entry = dns.entry()
    before = {key: await entry.pick(key) for key in KEYS}
    assert all(150 < n < 250 for n in Counter(before.values()).values())
    dns.pods, dns.now = PODS[1:], REFRESH_S
    after = {key: await entry.pick(key) for key in KEYS}
    assert {key for key in KEYS if before[key] != after[key]} == {key for key in KEYS if before[key] == PODS[0]}


@pytest.mark.anyio
async def test_a_failed_pod_is_left_out_for_a_while_and_then_tried_again():
    dns = Dns(*PODS)
    entry = dns.entry()
    first = await entry.pick(b"key")
    entry.failed(first)
    assert await entry.pick(b"key") != first
    dns.now = AVOID_S
    assert await entry.pick(b"key") == first


@pytest.mark.anyio
async def test_the_only_pod_is_tried_even_when_it_just_failed():
    entry = Dns(PODS[0]).entry()
    entry.failed(PODS[0])
    assert await entry.pick(b"key") == PODS[0]


@pytest.mark.anyio
@pytest.mark.parametrize("error", [OSError("no such host"), None])
async def test_known_pods_are_kept_when_the_lookup_fails_or_is_empty(error):
    dns = Dns(*PODS)
    entry = dns.entry()
    chosen = await entry.pick(b"key")
    dns.pods, dns.error, dns.now = [], error, REFRESH_S
    assert await entry.pick(b"key") == chosen
    assert dns.calls == 2


@pytest.mark.anyio
async def test_no_pod_known_means_the_normal_address():
    dns = Dns()
    dns.error = OSError()
    assert await dns.entry().pick(b"key") is None


@pytest.mark.anyio
async def test_a_lookup_that_hangs_does_not_block_the_call(monkeypatch):
    monkeypatch.setattr("app.services.llm.router_entry.LOOKUP_S", 0.01)

    async def hang(name: str) -> list[str]:
        await asyncio.sleep(60)
        return PODS

    assert await RouterEntry("routers:9000", hang).pick(b"key") is None


@pytest.mark.anyio
async def test_calls_that_arrive_before_the_first_lookup_ends_share_it():
    dns = Dns(*PODS)

    async def slow(name: str) -> list[str]:
        await asyncio.sleep(0.01)
        return await dns.find(name)

    entry = RouterEntry("routers:9000", slow)
    assert len(set(await asyncio.gather(*(entry.pick(b"key") for _ in range(20)))) - {None}) == 1
    assert None not in await asyncio.gather(*(entry.pick(key) for key in KEYS[:20])) and dns.calls == 1


@pytest.mark.anyio
@pytest.mark.parametrize("error", [httpx.RemoteProtocolError, httpx.ReadError])
async def test_a_connection_that_breaks_is_retried_at_the_same_pod(error):
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        if len(asked) == 1:
            raise error("closed", request=request)
        return httpx.Response(200, json=OK)

    assert (await client(handler, Dns(*PODS).entry()).chat([{"role": "user", "content": "hello"}], [])).content == "fine"
    assert len(asked) == 2 and asked[0] == asked[1]


@pytest.mark.anyio
async def test_streams_to_a_dead_pod_move_on_and_do_not_open_the_breaker():
    dead = httpx.URL(await Dns(*PODS).entry().pick(conversation_key([{"role": "user", "content": "hello"}]))).host

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == dead:
            raise httpx.ConnectTimeout("no answer", request=request)
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"fine"}}]}\n\ndata: [DONE]\n\n')

    llm = client(handler, Dns(*PODS).entry())

    async def stream() -> str:
        return "".join([part async for part in llm.stream_generate([LLMMessage("user", "hello")])])

    assert await asyncio.gather(*(stream() for _ in range(5))) == ["fine"] * 5
    assert llm.breaker.allow()


def client(handler, entry: RouterEntry) -> VLLMRemoteClient:
    return VLLMRemoteClient("http://service.test", "m", transport=httpx.MockTransport(handler), initial_backoff_seconds=0, entry=entry)


@pytest.mark.anyio
async def test_the_retry_after_a_refused_connection_meets_another_pod():
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(f"http://{request.url.host}:{request.url.port}")
        if asked[-1] == asked[0]:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json=OK)

    llm = client(handler, Dns(*PODS).entry())
    question = [{"role": "user", "content": "hello"}]
    assert (await llm.chat(question, [])).content == "fine"
    assert (await llm.chat(question, [])).content == "fine"
    assert len(asked) == 3 and asked[0] != asked[1] == asked[2]


@pytest.mark.anyio
async def test_a_busy_or_failing_answer_is_no_reason_to_leave_the_pod():
    asked = set()

    def handler(request: httpx.Request) -> httpx.Response:
        asked.add(request.url.host)
        return httpx.Response(503)

    with pytest.raises(VLLMServerError):
        await client(handler, Dns(*PODS).entry()).chat([{"role": "user", "content": "hello"}], [])
    assert len(asked) == 1


@pytest.mark.anyio
async def test_streaming_enters_at_the_same_pod_and_falls_back_to_the_service():
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        if b'"stream":true' in request.content.replace(b" ", b""):
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"fine"}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json=OK)

    messages = [LLMMessage("user", "hello")]
    llm = client(handler, Dns(*PODS).entry())
    await llm.generate(messages)
    assert [part async for part in llm.stream_generate(messages)] == ["fine"]
    assert asked[0] == asked[1] and asked[0].startswith("10.0.0.")
    await client(handler, Dns().entry()).generate(messages)
    assert asked[2] == "service.test"


def test_the_setting_turns_it_on_and_clients_share_what_they_learn(monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", "http://vllm-router:9000")
    monkeypatch.delenv("VLLM_ROUTER_PODS", raising=False)
    assert create_llm_client(backend="vllm_remote").entry is None
    monkeypatch.setenv("VLLM_ROUTER_PODS", "vllm-router-pods:9000")
    one, two = create_llm_client(backend="vllm_remote"), create_llm_client(backend="vllm_remote")
    assert one.entry is two.entry and one.entry.name == "vllm-router-pods:9000"
