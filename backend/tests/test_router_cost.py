import asyncio
from functools import partial

import pytest

from scripts import router_cost


@pytest.mark.anyio
@pytest.mark.parametrize("interval", [1, 4])
async def test_the_stub_streams_every_token_and_late_streams_are_seen(monkeypatch, interval) -> None:
    monkeypatch.setattr(router_cost, "TOKENS", 7)
    monkeypatch.setattr(router_cost, "GAP_S", 0.001)
    async with await asyncio.start_server(partial(router_cost.stub, interval=interval), "127.0.0.1", 0) as server, asyncio.timeout(10):
        port = server.sockets[0].getsockname()[1]
        row = await router_cost.measure([port], 1, [b"{}"], 50, 0.2, interval)
        assert (row["requests"], row["failed"], row["tokens_s"]) == (10, 0, 350)
        assert row["first_ms"]["50"] > 0 and row["late_ms"]["50"] >= 0


@pytest.mark.anyio
async def test_a_refused_request_counts_as_failed() -> None:
    async def refuse(reader, writer) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 503 No\r\n\r\ndata:")
        writer.close()

    async with await asyncio.start_server(refuse, "127.0.0.1", 0) as server, asyncio.timeout(10):
        row = await router_cost.measure([server.sockets[0].getsockname()[1]], 1, [b"{}"], 50, 0.1)
    assert row["failed"] == row["requests"] == 5 and "503" in row["error"]


def test_the_table_takes_the_middle_repeat() -> None:
    rows = [{"router": "prefix", "rate": 5.0, "tokens_s": 480.0, "first_ms": {"50": ms, "99": ms}, "late_ms": {"50": 1, "99": 2}, "cores": 0.5, "failed": 0, "requests": 10} for ms in (4, 5, 900)]
    assert "| 5 | 480 | prefix | 5.0 / 5.0 | 1 / 2 | 0.50 | 0 of 30 |" in router_cost.table(rows)


def test_events_come_when_vllm_sends_them(monkeypatch) -> None:
    monkeypatch.setattr(router_cost, "TOKENS", 7)
    assert [t for t in range(7) if router_cost.sends(t, 4)] == [0, 4, 6]
    assert [t for t in range(7) if router_cost.sends(t, 1)] == list(range(7))
