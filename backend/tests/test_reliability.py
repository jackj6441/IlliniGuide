"""Outage behaviour: breaker, readiness, production config, stream errors."""

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.observability.request_log import logger as request_logger
from app.config import ConfigurationError, debug_trace_allowed, validate_runtime_config
from app.db.models import CorpusState
from app.db.session import get_db_session
from app.main import UNAVAILABLE_DETAIL, create_app
from app.observability.request_log import request_id_from
from app.schemas import ChatRequest
from app.services.advising_service import build_chat_response, open_chat_stream
from app.services.llm import MockLLMClient
from app.services.llm.circuit_breaker import CircuitBreaker
from app.services.llm.schemas import LLMMessage
from app.services.llm.vllm_backend import (
    VLLMClientError,
    VLLMRemoteClient,
    VLLMServerError,
    VLLMUnavailableError,
)
from fakes import FakeCatalogSession


class _DownSession(FakeCatalogSession):
    def _fail(self, *_args, **_kwargs):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    scalar = scalars = execute = get = _fail


def _client(session: FakeCatalogSession) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_db_session] = lambda: session
    return TestClient(app)


def _state(**overrides) -> CorpusState:
    fields = dict(
        id=1,
        snapshot_sha256="x",
        catalog_term="Fall 2026",
        embedding_backend="mock",
        embedding_model="mock-embedding",
        course_count=3,
        chunk_count=9,
    )
    return CorpusState(**{**fields, **overrides})


# --- circuit breaker -------------------------------------------------------


def test_breaker_opens_then_allows_one_probe_per_cooldown() -> None:
    now = [0.0]
    breaker = CircuitBreaker(failure_threshold=2, cooldown_s=10, clock=lambda: now[0])

    breaker.record_failure()
    assert breaker.allow()
    breaker.record_failure()
    assert not breaker.allow()

    now[0] = 10.0
    assert breaker.allow()  # the probe
    assert not breaker.allow()  # everyone else still fails fast

    breaker.record_success()
    assert breaker.allow() and not breaker.is_open


@pytest.mark.anyio
async def test_open_breaker_stops_contacting_the_llm_server() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, text="boom")

    client = VLLMRemoteClient(
        base_url="http://vllm.test",
        model_name="m",
        max_retries=0,
        transport=httpx.MockTransport(handler),
        breaker=CircuitBreaker(failure_threshold=2, cooldown_s=60),
    )
    messages = [LLMMessage(role="user", content="hi")]

    for _ in range(2):
        with pytest.raises(VLLMServerError):
            await client.generate(messages)
    with pytest.raises(VLLMUnavailableError):
        await client.generate(messages)
    with pytest.raises(VLLMUnavailableError):
        _ = [chunk async for chunk in client.stream_generate(messages)]
    assert calls == 2


@pytest.mark.anyio
async def test_client_errors_do_not_open_the_breaker() -> None:
    """A 400 is our bug; the server that answered it is healthy."""
    client = VLLMRemoteClient(
        base_url="http://vllm.test",
        model_name="m",
        transport=httpx.MockTransport(lambda _r: httpx.Response(400)),
        breaker=CircuitBreaker(failure_threshold=1),
    )

    for _ in range(3):
        with pytest.raises(VLLMClientError):
            await client.generate([LLMMessage(role="user", content="hi")])


# --- production configuration ----------------------------------------------

_GOOD = {
    "APP_ENV": "production",
    "LLM_BACKEND": "vllm_remote",
    "VLLM_BASE_URL": "http://vllm:8000",
    "MODEL_NAME": "Qwen/Qwen3-8B",
    "CHAT_MAX_INFLIGHT": "24",
    "EMBEDDING_BACKEND": "sentence_transformer",
    "DATABASE_URL": "postgresql+psycopg://app:long-random@db/app",
}


def test_valid_production_configuration_is_accepted() -> None:
    validate_runtime_config(_GOOD)
    validate_runtime_config({**_GOOD, "LLM_BACKEND": "evidence_only", "CHAT_MAX_INFLIGHT": ""})


@pytest.mark.parametrize(
    ("override", "problem"),
    [
        ({"LLM_BACKEND": "mock"}, "LLM_BACKEND"),
        ({"LLM_BACKEND": "external_debug"}, "LLM_BACKEND"),
        ({"EMBEDDING_BACKEND": "mock"}, "EMBEDDING_BACKEND"),
        ({"CHAT_MAX_INFLIGHT": ""}, "CHAT_MAX_INFLIGHT"),
        ({"VLLM_BASE_URL": ""}, "VLLM_BASE_URL"),
        ({"DATABASE_URL": ""}, "DATABASE_URL"),
        (
            {"DATABASE_URL": "postgresql+psycopg://illiniguideserve:illiniguideserve@db/x"},
            "development password",
        ),
    ],
)
def test_production_refuses_development_settings(override, problem) -> None:
    with pytest.raises(ConfigurationError, match=problem):
        validate_runtime_config({**_GOOD, **override})


def test_development_defaults_still_start() -> None:
    validate_runtime_config({})


def test_debug_trace_is_off_by_default_only_in_production() -> None:
    assert debug_trace_allowed({}) is True
    assert debug_trace_allowed({"APP_ENV": "production"}) is False
    assert debug_trace_allowed({"APP_ENV": "production", "ALLOW_DEBUG_TRACE": "true"}) is True


# --- readiness and metadata ------------------------------------------------


@pytest.mark.parametrize(
    ("session", "status"),
    [
        (FakeCatalogSession(state=_state()), 200),
        (FakeCatalogSession(state=None), 503),
        (FakeCatalogSession(state=_state(embedding_model="another-model")), 503),
        (_DownSession(), 503),
    ],
    ids=["ready", "not-bootstrapped", "wrong-embedding-model", "database-down"],
)
def test_readiness(session, status, monkeypatch) -> None:
    monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)
    client = _client(session)

    assert client.get("/ready").status_code == status
    assert client.get("/health").status_code == 200  # liveness never depends on the database


def test_meta_lists_directions_and_corpus() -> None:
    body = _client(FakeCatalogSession(state=_state())).get("/api/meta").json()

    assert body["catalog_term"] == "Fall 2026"
    assert {"key": "ai_infra", "label": "AI infrastructure"} in body["directions"]


# --- request behaviour during an outage ------------------------------------


@pytest.mark.parametrize("path", ["/api/chat", "/api/chat/stream"])
def test_database_outage_is_a_503_before_any_stream_byte(path) -> None:
    response = _client(_DownSession()).post(path, json={"message": "What is ECE 391?"})

    assert response.status_code == 503
    assert response.json()["detail"] == UNAVAILABLE_DETAIL
    assert response.headers["retry-after"] == "5"


def test_outage_cause_is_logged_without_the_question(monkeypatch) -> None:
    lines: list[str] = []
    monkeypatch.setattr(request_logger, "warning", lines.append)

    _client(_DownSession()).post("/api/chat", json={"message": "What is ECE 391? private"})

    assert any("OperationalError" in line for line in lines)
    assert not any("private" in line for line in lines)


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/compare", {"course_ids": ["ECE 391", "ECE 408"]}),
        ("/api/recommend", {"target_direction": "systems"}),
    ],
)
def test_direct_endpoints_also_return_503(path, body) -> None:
    assert _client(_DownSession()).post(path, json=body).status_code == 503


class _SessionStateRecorder(MockLLMClient):
    """Remembers whether the DB session was already closed at LLM time."""

    def __init__(self, session: FakeCatalogSession) -> None:
        super().__init__()
        self.session = session
        self.closed_at_llm_time: list[bool] = []

    async def generate(self, messages, **kwargs):
        self.closed_at_llm_time.append(self.session.closed > 0)
        return await super().generate(messages, **kwargs)

    async def stream_generate(self, messages, **kwargs):
        self.closed_at_llm_time.append(self.session.closed > 0)
        async for chunk in super().stream_generate(messages, **kwargs):
            yield chunk


@pytest.mark.anyio
async def test_database_connection_is_released_before_generation() -> None:
    """Otherwise the pool size, not the GPU, would cap concurrent chats."""
    request = ChatRequest(message="What is ECE 391?")

    session = FakeCatalogSession()
    llm = _SessionStateRecorder(session)
    await build_chat_response(request, session, llm)
    assert llm.closed_at_llm_time == [True]

    session = FakeCatalogSession()
    llm = _SessionStateRecorder(session)
    events = [event async for event in await open_chat_stream(request, session, llm)]
    assert llm.closed_at_llm_time == [True]
    assert events[-1] == "data: [DONE]\n\n"


# --- input limits and request ids ------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"message": "   "},
        {"message": "x" * 2001},
        {"message": "hi", "completed_courses": ["not a course"]},
        {"message": "hi", "completed_courses": ["ECE 391"] * 61},
        {"message": "hi", "history": ["q"] * 7},
    ],
)
def test_out_of_bounds_chat_input_is_a_422(body) -> None:
    assert _client(FakeCatalogSession()).post("/api/chat", json=body).status_code == 422


def test_debug_trace_is_refused_when_disabled(monkeypatch) -> None:
    monkeypatch.setenv("ALLOW_DEBUG_TRACE", "false")

    response = _client(FakeCatalogSession()).post(
        "/api/chat", json={"message": "What is ECE 391?", "debug": True}
    )

    assert response.json()["debug_trace"] is None


def test_request_id_is_reused_only_when_well_formed() -> None:
    assert request_id_from("abc12345") == "abc12345"
    assert request_id_from('x"\n{"forged": 1}') != 'x"\n{"forged": 1}'
    assert _client(FakeCatalogSession()).get("/health").headers["x-request-id"]
