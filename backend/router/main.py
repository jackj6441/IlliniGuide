"""HTTP side of the router: one OpenAI-compatible endpoint, many vLLM servers.

    ROUTER_REPLICAS=http://localhost:8000,http://localhost:8100 ROUTER_POLICY=prefix \\
        uvicorn --factory router.main:create_app --port 9000

A request that fails before the first response byte goes to another replica. After
that byte the client has part of an answer, so an error is passed on.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest
from starlette.types import Receive, Scope, Send

from router.policy import Picker, Replica, prefix_hashes

HEALTH_INTERVAL_S = 2.0
# The replica is alive but can't serve this request now; another one may.
RETRY_STATUS = {502, 503, 504}


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("router_requests_total", "Requests sent to a replica.", ("replica", "status"), registry=self.registry)
        self.retries = Counter("router_retries_total", "Requests moved to another replica.", ("replica",), registry=self.registry)
        self.blocks = Counter("router_prompt_blocks_total", "Full prompt blocks routed.", registry=self.registry)
        self.matched = Counter("router_matched_blocks_total", "Blocks the chosen replica had probably cached.", registry=self.registry)
        self.inflight = Gauge("router_inflight", "Requests in flight.", ("replica",), registry=self.registry)
        self.up = Gauge("router_replica_up", "1 when the replica takes traffic.", ("replica",), registry=self.registry)


class RelayResponse(StreamingResponse):
    """Pass the replica's bytes on, and release the replica in every case.

    The release belongs here and not in the generator: when a client leaves
    before the first chunk, the generator never starts and its ``finally``
    never runs.
    """

    def __init__(
        self, upstream: httpx.Response, replica: Replica,
        finish: Callable[[Replica, str], None], set_health: Callable[[Replica, bool], None],
    ) -> None:
        super().__init__(
            self._chunks(), upstream.status_code, media_type=upstream.headers.get("content-type"),
            headers={"x-routed-to": replica.url},
        )
        self._upstream, self._replica, self._finish, self._set_health = upstream, replica, finish, set_health
        self._status = "cancelled"

    async def _chunks(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._upstream.aiter_raw():
                yield chunk
        except httpx.HTTPError:
            self._status = "broken_stream"
            self._set_health(self._replica, False)
            raise
        self._status = str(self._upstream.status_code)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Count first: closing may itself be cancelled. The close ends the
            # connection, which tells vLLM to stop generating.
            self._finish(self._replica, self._status)
            await self._upstream.aclose()


def create_app(picker: Picker | None = None, client: httpx.AsyncClient | None = None) -> FastAPI:
    picker = picker or picker_from_env()
    metrics = Metrics()
    http = client or httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=2.0), limits=httpx.Limits(max_connections=None, max_keepalive_connections=256)
    )

    def set_health(replica: Replica, healthy: bool) -> None:
        if healthy and not replica.healthy:
            replica.forget()
        replica.healthy = healthy
        metrics.up.labels(replica.url).set(healthy)

    async def check(replica: Replica) -> None:
        try:
            set_health(replica, (await http.get(f"{replica.url}/health", timeout=2.0)).status_code == 200)
        except httpx.HTTPError:
            set_health(replica, False)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async def watch() -> None:
            while True:
                await asyncio.gather(*(check(r) for r in picker.replicas))
                await asyncio.sleep(HEALTH_INTERVAL_S)

        task = asyncio.create_task(watch())
        yield
        task.cancel()
        await http.aclose()

    app = FastAPI(title="vLLM router", lifespan=lifespan)

    def finish(replica: Replica, status: str) -> None:
        replica.inflight -= 1
        metrics.inflight.labels(replica.url).set(replica.inflight)
        metrics.requests.labels(replica.url, status).inc()

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        raw = await request.body()
        try:
            body = json.loads(raw)
            chain = prefix_hashes(body)
        except (ValueError, AttributeError, TypeError):
            return JSONResponse({"error": "the body must be a chat completion request"}, 400)
        headers = {k: v for k, v in request.headers.items() if k in ("content-type", "authorization", "x-request-id")}
        tried: list[Replica] = []
        while (replica := picker.pick(chain, tried)) is not None:
            tried.append(replica)
            metrics.blocks.inc(len(chain))
            metrics.matched.inc(replica.matched(chain))
            replica.remember(chain)
            replica.inflight += 1
            metrics.inflight.labels(replica.url).set(replica.inflight)
            try:
                upstream = await http.send(
                    http.build_request("POST", f"{replica.url}/v1/chat/completions", content=raw, headers=headers), stream=True
                )
            except httpx.HTTPError as exc:
                finish(replica, "error")
                if isinstance(exc, httpx.TransportError):
                    set_health(replica, False)
                metrics.retries.labels(replica.url).inc()
                continue
            except BaseException:  # the client left while we waited
                finish(replica, "cancelled")
                raise
            if upstream.status_code in RETRY_STATUS:
                await upstream.aclose()
                finish(replica, str(upstream.status_code))
                metrics.retries.labels(replica.url).inc()
                continue
            return RelayResponse(upstream, replica, finish, set_health)
        return JSONResponse({"error": "no replica can take the request"}, 503, headers={"Retry-After": "2"})

    @app.get("/v1/models")
    async def models() -> Response:
        replica = picker.pick([])
        if replica is None:
            return JSONResponse({"error": "no replica is up"}, 503)
        answer = await http.get(f"{replica.url}/v1/models", timeout=5.0)
        return Response(answer.content, answer.status_code, media_type="application/json")

    @app.get("/health")
    async def health() -> Response:
        up = [r.url for r in picker.replicas if r.healthy]
        return JSONResponse({"up": up, "total": len(picker.replicas)}, 200 if up else 503)

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type="text/plain; version=0.0.4")

    return app


def picker_from_env() -> Picker:
    urls = [u.strip().rstrip("/") for u in os.environ["ROUTER_REPLICAS"].split(",") if u.strip()]
    capacity = int(os.getenv("ROUTER_CAPACITY_BLOCKS", "4096"))
    return Picker(
        [Replica(url, capacity) for url in urls], os.getenv("ROUTER_POLICY", "prefix"), float(os.getenv("ROUTER_LOAD_FACTOR", "1.25"))
    )
