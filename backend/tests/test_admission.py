import asyncio

import pytest
from fastapi.testclient import TestClient

from app.db.session import get_db_session
from app.main import create_app
from app.services.admission import AdmissionController, OverloadedError, admission_from_env


@pytest.mark.anyio
async def test_unlimited_controller_never_blocks() -> None:
    ctl = AdmissionController(max_inflight=None)
    for _ in range(100):
        await ctl.acquire()
    assert ctl.inflight == 100


@pytest.mark.anyio
async def test_waiting_request_is_admitted_when_a_slot_frees() -> None:
    ctl = AdmissionController(max_inflight=1, queue_timeout_s=1.0)
    await ctl.acquire()

    async def free_soon():
        await asyncio.sleep(0.05)
        ctl.release()

    asyncio.create_task(free_soon())
    await ctl.acquire()  # does not raise
    assert ctl.inflight == 1


@pytest.mark.anyio
async def test_request_is_rejected_after_queue_timeout() -> None:
    ctl = AdmissionController(max_inflight=1, queue_timeout_s=0.01, retry_after_s=3)
    async with ctl.slot():
        with pytest.raises(OverloadedError) as info:
            await ctl.acquire()
    assert info.value.retry_after_s == 3
    assert ctl.inflight == 0


@pytest.mark.parametrize("kwargs", [{"max_inflight": 0}, {"max_inflight": 1, "queue_timeout_s": -1}])
def test_invalid_configuration_is_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        AdmissionController(**kwargs)


def test_admission_from_env(monkeypatch) -> None:
    monkeypatch.delenv("CHAT_MAX_INFLIGHT", raising=False)
    assert admission_from_env().max_inflight is None
    monkeypatch.setenv("CHAT_MAX_INFLIGHT", "24")
    monkeypatch.setenv("CHAT_QUEUE_TIMEOUT_S", "0.5")
    ctl = admission_from_env()
    assert (ctl.max_inflight, ctl.queue_timeout_s) == (24, 0.5)


class _Empty:
    def all(self):
        return []


class _FakeSession:
    def scalar(self, _):
        return None

    def scalars(self, _):
        return _Empty()

    def execute(self, _):
        return _Empty()


def _client_with(ctl: AdmissionController) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_db_session] = lambda: iter([_FakeSession()])
    app.state.admission = ctl
    return TestClient(app)


def test_chat_returns_503_with_retry_after_when_saturated() -> None:
    ctl = AdmissionController(max_inflight=1, queue_timeout_s=0.0, retry_after_s=2)
    ctl._inflight = 1  # simulate a slot held by another request
    ctl._semaphore = asyncio.Semaphore(0)
    client = _client_with(ctl)

    for path in ("/api/chat", "/api/chat/stream"):
        response = client.post(path, json={"message": "What is ECE 391?"})
        assert response.status_code == 503
        assert response.headers["retry-after"] == "2"


def test_stream_releases_its_slot_when_finished() -> None:
    ctl = AdmissionController(max_inflight=1, queue_timeout_s=0.5)
    client = _client_with(ctl)

    for _ in range(3):  # would 503 on the second call if the slot leaked
        response = client.post("/api/chat/stream", json={"message": "What is ECE 391?"})
        assert response.status_code == 200
        assert response.text.rstrip().endswith("data: [DONE]")
    assert ctl.inflight == 0
