"""One trace from the agent turn through the router to the engine."""

import asyncio

import httpx
import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.observability import tracing
from app.services.llm.vllm_backend import VLLMRemoteClient
from app.services.tools.trace import ToolTraceCollector
from router.main import create_app
from router.policy import Picker, Replica
from scripts.trace_view import decode, draw

SECRET = "my GPA is 2.1"


@pytest.fixture
def spans(monkeypatch):
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(tracing, "_provider", provider)
    return memory


ANSWER = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 1}}


def run_turn(first_status: int = 200) -> list[str]:
    """One agent turn with one model call; returns the traceparent each replica got."""
    seen: list[str] = []

    def vllm(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("traceparent", ""))
        return httpx.Response(first_status if len(seen) == 1 else 200, json=ANSWER)

    router = create_app(Picker([Replica("http://a"), Replica("http://b")]), httpx.AsyncClient(transport=_Streaming(vllm)))

    async def turn() -> None:
        client = VLLMRemoteClient("http://router", "m", transport=httpx.ASGITransport(router))
        collector = ToolTraceCollector()
        with tracing.span("agent_turn"):
            with collector.time_tool("llm_chat", {}) as span:
                reply = await client.chat([{"role": "user", "content": SECRET}], [], tool_choice="none", max_tokens=5)
                span.set_result_summary({"prompt_tokens": reply.prompt_tokens, "text": SECRET})
            tracing.current().set(outcome="accepted")

    asyncio.run(turn())
    return seen


class _Streaming(httpx.MockTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        answer = await super().handle_async_request(request)

        async def body():
            yield answer.content

        return httpx.Response(answer.status_code, content=body(), headers={"content-type": "application/json"})


def test_the_engine_is_a_child_of_the_attempt_and_the_attempt_of_the_call(spans) -> None:
    (header,) = run_turn()
    found = {s.name: s for s in spans.get_finished_spans()}
    turn, call, attempt = found["agent_turn"], found["llm_chat"], found["route"]
    assert call.parent.span_id == turn.context.span_id
    assert attempt.parent.span_id == call.context.span_id
    assert header.split("-")[1:3] == [f"{turn.context.trace_id:032x}", f"{attempt.context.span_id:016x}"]
    assert turn.attributes["outcome"] == "accepted" and call.attributes["prompt_tokens"] == 7
    assert attempt.attributes["status"] == "200"


def test_a_retry_is_a_second_attempt(spans) -> None:
    assert len(run_turn(first_status=503)) == 2
    attempts = [s for s in spans.get_finished_spans() if s.name == "route"]
    assert [(s.attributes["attempt"], s.status.is_ok) for s in attempts] == [(1, False), (2, True)]
    assert attempts[0].attributes["replica"] != attempts[1].attributes["replica"]


def test_no_text_of_the_student_gets_into_a_span(spans) -> None:
    run_turn()
    with pytest.raises(ValueError), tracing.span("broken"):
        raise ValueError(SECRET)
    assert SECRET not in "".join(s.to_json() for s in spans.get_finished_spans())


def test_off_without_an_endpoint(monkeypatch) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert tracing.configure_tracing("x") is False
    assert run_turn() == [""]


def test_the_viewer_reads_what_the_exporter_sends(spans) -> None:
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    run_turn()
    received = decode(encode_spans(spans.get_finished_spans()).SerializeToString())
    picture = draw(received).splitlines()
    assert [line.split(": ")[1].split()[0] for line in picture] == ["agent_turn", "llm_chat", "route"]
    received[0]["attributes"] |= {"gen_ai.latency.time_in_queue": 1.5}
    assert "queue" in draw(received) and "1.50 s" in draw(received)


def test_shutdown_sends_the_last_spans(monkeypatch) -> None:
    """A pod that is replaced must not lose the seconds before its end."""
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    sent: list[str] = []

    class Exporter(InMemorySpanExporter):
        def export(self, batch):
            sent.extend(s.name for s in batch)
            return super().export(batch)

    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(Exporter(), schedule_delay_millis=60_000))
    monkeypatch.setattr(tracing, "_provider", provider)

    async def life() -> None:
        app = create_app(Picker([Replica("http://a")]), httpx.AsyncClient(transport=_Streaming(lambda _: httpx.Response(200, json=ANSWER))))
        async with app.router.lifespan_context(app):
            tracing.start("route").end()
            assert sent == []

    asyncio.run(life())
    assert sent == ["route"]


def test_the_web_framework_adds_no_spans(spans) -> None:
    async def probe() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(create_app(Picker([Replica("http://a")]))), base_url="http://r") as http:
            await http.get("/live", params={"q": SECRET})

    asyncio.run(probe())
    assert spans.get_finished_spans() == ()
