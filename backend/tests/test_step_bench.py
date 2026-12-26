import asyncio

import httpx

from scripts.step_bench import measure


def _server(speculates: bool) -> httpx.MockTransport:
    drafted = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal drafted
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if request.url.path == "/metrics":
            line = f'vllm:spec_decode_num_drafts_total{{engine="0"}} {drafted}\n' if speculates else ""
            return httpx.Response(200, text="# HELP x\n" + line)
        drafted += 64  # 128 later tokens in 64 steps: every second token was a draft
        return httpx.Response(200, text='data: {"a": 1}\n\ndata: {"a": 2}\n\ndata: [DONE]\n\n')

    return httpx.MockTransport(answer)


def test_a_step_is_longer_than_a_token_when_drafts_are_accepted(monkeypatch) -> None:
    client = httpx.AsyncClient
    for speculates in (True, False):
        monkeypatch.setattr(httpx, "AsyncClient", lambda s=speculates, **kw: client(transport=_server(s), **kw))
        result = asyncio.run(measure("http://engine", rounds=1, seed=0))
        assert set(result["prefill_ms"]) == {256, 750, 2000}
        assert ("decode_ms_per_step" in result) == speculates
        if speculates:  # medians of the same three runs
            assert all(abs(result["decode_ms_per_step"][n] / result["decode_ms_per_token"][n] - 2) < 0.01 for n in (1, 8, 16))
