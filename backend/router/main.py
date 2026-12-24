"""HTTP side of the router: one OpenAI-compatible endpoint, many vLLM servers.

    ROUTER_REPLICAS=http://localhost:8000,http://localhost:8100 ROUTER_POLICY=prefix \\
        uvicorn --factory router.main:create_app --port 9000

In Kubernetes, ROUTER_DISCOVER=vllm:8000 replaces the list: the router looks up
that headless Service and follows its ready pods.

A request that fails before the first response byte goes to another replica. After
that byte the client has part of an answer, so an error is passed on.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import socket
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest
from starlette.types import Receive, Scope, Send

from router.policy import Picker, Replica, prefix_hashes

HEALTH_INTERVAL_S = 2.0
# One slow answer under load must not take a replica out and cost its cache memory.
MAX_FAILURES = 3
# An engine can hang while its /health still answers 200. A replica with work that
# sends no byte at all for this long is stalled. Per replica, not per request: a
# request that waits in a long queue is slow, but its replica still finishes others.
STALL_S = 60.0
STALL_CHECK_S = 1.0
# The replica is alive but can't serve this request now; another one may.
RETRY_STATUS = {502, 503, 504}
log = logging.getLogger("uvicorn.error")  # the logger that uvicorn always shows


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("router_requests_total", "Requests sent to a replica.", ("replica", "status"), registry=self.registry)
        self.retries = Counter("router_retries_total", "Requests moved to another replica.", ("replica",), registry=self.registry)
        self.blocks = Counter("router_prompt_blocks_total", "Full prompt blocks routed.", registry=self.registry)
        self.matched = Counter("router_matched_blocks_total", "Blocks the chosen replica had probably cached.", registry=self.registry)
        self.stalls = Counter("router_stalls_total", "Replica taken out: work, but no output.", ("replica",), registry=self.registry)
        self.rejected = Counter("router_rejections_total", "Answered 503: every replica failed.", registry=self.registry)
        self.inflight = Gauge("router_inflight", "Requests in flight.", ("replica",), registry=self.registry)
        self.up = Gauge("router_replica_up", "1 when the replica takes traffic.", ("replica",), registry=self.registry)


async def client_gone(request: Request) -> None:
    """Returns when the client disconnects. Call it after reading the body."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


class RelayResponse(StreamingResponse):
    """Pass the replica's bytes on, and release the replica in every case.

    The release belongs here and not in the generator: when a client leaves
    before the first chunk, the generator never starts and its ``finally``
    never runs.
    """

    def __init__(
        self, upstream: httpx.Response, first: bytes, rest: AsyncIterator[bytes], replica: Replica,
        finish: Callable[[Replica, str], None], failed: Callable[[Replica, Exception], None],
    ) -> None:
        super().__init__(
            self._chunks(), upstream.status_code, media_type=upstream.headers.get("content-type"),
            headers={"x-routed-to": replica.url},
        )
        self._first, self._rest = first, rest
        self._upstream, self._replica, self._finish, self._failed = upstream, replica, finish, failed
        self._status = "cancelled"

    async def _chunks(self) -> AsyncIterator[bytes]:
        try:
            yield self._first
            async for chunk in self._rest:
                self._replica.progress = time.monotonic()
                yield chunk
        except httpx.HTTPError as exc:
            self._status = "broken_stream"
            self._failed(self._replica, exc)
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


async def discover(target: str) -> list[str]:
    """The servers behind a DNS name, one per address."""
    host, _, port = target.rpartition(":")
    found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM, family=socket.AF_INET)
    return sorted({f"http://{address[0]}:{address[1]}" for *_, address in found})


def create_app(picker: Picker | None = None, client: httpx.AsyncClient | None = None, target: str = "") -> FastAPI:
    target = target or os.getenv("ROUTER_DISCOVER", "")
    picker = picker or picker_from_env()
    metrics = Metrics()
    http = client or httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=2.0), limits=httpx.Limits(max_connections=None, max_keepalive_connections=256)
    )

    def drop(gauge: Gauge, replica: Replica) -> None:
        try:
            gauge.remove(replica.url)
        except KeyError:  # never checked
            pass

    def set_health(replica: Replica, healthy: bool) -> None:
        if healthy and not replica.healthy:
            replica.forget()
        replica.healthy = healthy
        app.state.ready = app.state.ready or healthy
        if healthy:
            replica.failures = 0
        metrics.up.labels(replica.url).set(healthy)
        metrics.inflight.labels(replica.url).set(replica.inflight)  # exists before the first request

    def failed(replica: Replica, error: Exception | None = None) -> None:
        replica.failures += 1
        # A refused connection is certain: nothing listens there.
        if isinstance(error, httpx.ConnectError) or replica.failures >= MAX_FAILURES:
            set_health(replica, False)

    def stalled(replica: Replica) -> bool:
        return replica.inflight > 0 and time.monotonic() - replica.progress > STALL_S

    async def check(replica: Replica) -> None:
        if stalled(replica) and replica.healthy:
            replica.out_until = time.monotonic() + 5 * STALL_S
            metrics.stalls.labels(replica.url).inc()
            set_health(replica, False)
        if stalled(replica) or time.monotonic() < replica.out_until:
            return
        try:
            answer = await http.get(f"{replica.url}/health", timeout=2.0)
        except httpx.HTTPError as exc:
            failed(replica, exc)
            return
        if answer.status_code == 200:
            set_health(replica, True)
        else:
            failed(replica)

    async def start(replica: Replica, raw: bytes, headers: dict[str, str]) -> tuple[httpx.Response, bytes, AsyncIterator[bytes]]:
        """Send, and wait for the first body bytes: vLLM sends the headers of a
        stream before the prefill, so headers alone don't mean it will answer."""
        upstream = await http.send(
            http.build_request("POST", f"{replica.url}/v1/chat/completions", content=raw, headers=headers), stream=True
        )
        try:
            chunks = upstream.aiter_raw()
            return upstream, await anext(chunks, b""), chunks
        except BaseException:
            await upstream.aclose()
            raise

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async def refresh() -> None:
            try:
                urls = await discover(target)
            except OSError:  # no ready pod, or DNS is down: keep what works
                return
            gone = [r for r in picker.replicas if r.url not in urls]
            picker.update(urls)
            for replica in gone:
                drop(metrics.up, replica)
                if not replica.inflight:
                    drop(metrics.inflight, replica)

        async def watch() -> None:
            while True:
                if target:
                    await refresh()
                await asyncio.gather(*(check(r) for r in picker.replicas))
                await asyncio.sleep(HEALTH_INTERVAL_S)

        task = asyncio.create_task(watch())
        yield
        task.cancel()
        await http.aclose()

    app = FastAPI(title="vLLM router", lifespan=lifespan)
    app.state.ready = False

    def finish(replica: Replica, status: str) -> None:
        replica.inflight -= 1
        metrics.inflight.labels(replica.url).set(replica.inflight)
        metrics.requests.labels(replica.url, status).inc()
        if replica in picker.leaving and not replica.inflight:
            picker.leaving.remove(replica)
            drop(metrics.inflight, replica)

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        raw = await request.body()
        try:
            body = json.loads(raw)
            chain = prefix_hashes(body)
        except (ValueError, AttributeError, TypeError):
            return JSONResponse({"error": "the body must be a chat completion request"}, 400)
        headers = {k: v for k, v in request.headers.items() if k in ("content-type", "authorization", "x-request-id")}
        gone = asyncio.create_task(client_gone(request))
        try:
            return await route(raw, chain, headers, gone)
        finally:
            gone.cancel()

    async def route(raw: bytes, chain: list[bytes], headers: dict[str, str], gone: asyncio.Task[None]) -> Response:
        tried: list[Replica] = []
        # Text from the client: keep only what an id needs, and not too much.
        request_id = re.sub(r"[^\w.-]", "", headers.get("x-request-id", ""))[:80] or None
        while (replica := picker.pick(chain, tried)) is not None:
            tried.append(replica)
            metrics.blocks.inc(len(chain))
            matched = replica.matched(chain)
            metrics.matched.inc(matched)
            replica.remember(chain)
            if not replica.inflight:
                replica.progress = time.monotonic()
            replica.inflight += 1
            metrics.inflight.labels(replica.url).set(replica.inflight)
            log.info(json.dumps({"request_id": request_id, "replica": replica.url, "attempt": len(tried), "blocks": len(chain), "matched": matched}))
            attempt = asyncio.create_task(start(replica, raw, headers))
            try:
                while not attempt.done() and not gone.done() and not (stalled(replica) and not replica.healthy):
                    await asyncio.wait({attempt, gone}, timeout=STALL_CHECK_S, return_when=asyncio.FIRST_COMPLETED)
                if not attempt.done() and not gone.done():  # stalled: safe to retry, no byte was sent
                    attempt.cancel()
                    finish(replica, "stalled")
                    metrics.retries.labels(replica.url).inc()
                    continue
                if not attempt.done():  # nobody waits for the answer: free the GPU
                    attempt.cancel()
                    finish(replica, "cancelled")
                    return Response(status_code=499)
                upstream, first, rest = attempt.result()
                replica.progress = time.monotonic()
            except httpx.HTTPError as exc:
                finish(replica, "error")
                failed(replica, exc)
                metrics.retries.labels(replica.url).inc()
                continue
            except BaseException:  # the server is shutting down
                attempt.cancel()
                finish(replica, "cancelled")
                raise
            if upstream.status_code in RETRY_STATUS:
                await upstream.aclose()
                finish(replica, str(upstream.status_code))
                metrics.retries.labels(replica.url).inc()
                continue
            return RelayResponse(upstream, first, rest, replica, finish, failed)
        metrics.rejected.inc()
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

    @app.get("/ready")
    async def ready() -> Response:
        """For the readiness probe: 200 from the first healthy replica on. Not
        /health: when all checks fail the router still tries every replica, and
        an unready pod would get neither the requests nor the metric scrapes."""
        return Response(status_code=200 if app.state.ready else 503)

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type="text/plain; version=0.0.4")

    return app


def picker_from_env() -> Picker:
    urls = [u.strip().rstrip("/") for u in os.getenv("ROUTER_REPLICAS", "").split(",") if u.strip()]
    if not urls and not os.getenv("ROUTER_DISCOVER"):
        raise RuntimeError("set ROUTER_REPLICAS or ROUTER_DISCOVER")
    capacity = int(os.getenv("ROUTER_CAPACITY_BLOCKS", "4096"))
    return Picker(
        [Replica(url, capacity) for url in urls], os.getenv("ROUTER_POLICY", "prefix"), float(os.getenv("ROUTER_LOAD_FACTOR", "1.05")), capacity
    )
