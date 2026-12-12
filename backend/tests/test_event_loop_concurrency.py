"""Regression test: blocking tool work must not serialize concurrent chats.

Tools do synchronous Postgres I/O and CPU embedding. If the service called
them directly on the event loop, N concurrent requests would take N times
the tool latency, and token streams of other requests would freeze too.
"""

import asyncio
import time
from time import perf_counter

import pytest

from app.schemas import ChatRequest
from app.services import advising_service
from app.services.llm import MockLLMClient
from app.services.tools.dispatcher import DispatchedResults

TOOL_SECONDS = 0.3
CONCURRENT_REQUESTS = 8


@pytest.fixture
def slow_blocking_tools(monkeypatch):
    def slow_execute_plan(session, plan, collector):
        time.sleep(TOOL_SECONDS)  # stands in for a blocking DB query
        return DispatchedResults()

    monkeypatch.setattr(advising_service, "execute_plan", slow_execute_plan)


@pytest.mark.anyio
async def test_concurrent_chats_overlap_their_blocking_tool_work(slow_blocking_tools) -> None:
    async def one(i: int):
        return await advising_service.build_chat_response(
            ChatRequest(message=f"What is ECE {400 + i}?"),
            db_session=None,
            llm_client=MockLLMClient(),
        )

    started = perf_counter()
    responses = await asyncio.gather(*(one(i) for i in range(CONCURRENT_REQUESTS)))
    elapsed = perf_counter() - started

    assert len(responses) == CONCURRENT_REQUESTS
    # Serialized on the loop this would take ~2.4 s; overlapped it is ~0.3 s.
    assert elapsed < TOOL_SECONDS * CONCURRENT_REQUESTS / 2


@pytest.mark.anyio
async def test_event_loop_stays_responsive_during_blocking_tools(slow_blocking_tools) -> None:
    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beat = asyncio.create_task(heartbeat())
    await advising_service.build_chat_response(
        ChatRequest(message="What is ECE 391?"), db_session=None, llm_client=MockLLMClient()
    )
    beat.cancel()

    # A blocked loop would record ~0 ticks during the 0.3 s tool call.
    assert ticks >= 10
