"""HTTP side of the router: one OpenAI-compatible endpoint, many vLLM servers.

    ROUTER_REPLICAS=http://localhost:8000,http://localhost:8100 ROUTER_POLICY=prefix \\
        uvicorn --factory router.main:create_app --port 9000

In Kubernetes, ROUTER_DISCOVER=vllm:8000 replaces the list: the router looks up
that headless Service and follows its ready pods.

A request that fails before the first response byte goes to another replica, but
only once if the first one may have started it: a prompt that crashes its engine
must not visit every replica. After the first byte the client has part of an
answer, so an error is passed on.

ROUTER_CANARY_REPLICAS (or ROUTER_CANARY_DISCOVER) with ROUTER_CANARY_SHARE=0.05
sends 5% of the agent turns to a new version until router/canary.py stops it.
The decision is kept in memory: a restarted router tries the canary again.
"Not stopped" can also mean "never tested", so router_canary_passed turns 1 only
after enough attempts without more failures than the old version (else
router_canary_doubtful is 1), and router_canary_missed_total counts the turns that the old
version answered because the new one was not up.

ROUTER_MAX_INFLIGHT=10 answers 429 when every replica has that many requests, but
only to requests marked with "X-Sheddable: 1". The app marks the first call of an
agent turn: it then answers with its rules engine at once. Later calls are never
refused, because that would throw away the work already done for the turn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import socket
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.types import Receive, Scope, Send

from app.observability.tracing import Span, configure_tracing, start as start_span, stop_tracing
from router.canary import CANARY, STABLE, Canary
from router.policy import Picker, Replica, prefix_hashes

HEALTH_INTERVAL_S = 2.0
# One slow answer under load must not take a replica out and cost its cache memory.
MAX_FAILURES = 3
# A replica that fails requests stays out this long, whatever its /health says. Then
# it must answer a request of ours before it gets one of a user, and one more
# failure takes it out again.
EJECT_S = 10.0
# An engine can hang while its /health still answers 200. A replica that has work
# but shows no progress for this long is stalled. The time adds up over requests:
# clients with a shorter timeout would otherwise reset it each time they give up.
# Below the 30 s timeout of our app, so that a request can still move in time.
STALL_S = 20.0
STALL_CHECK_S = 1.0
# To come back, such a replica must produce a token in this time. Short: all
# replicas are checked together, so a slow answer delays the checks of the others.
ANSWER_S = 2.0
DISCOVER_S = 1.0
# One round of checks takes a few seconds at most. After this long without one the
# liveness probe fails: a router that checks nothing still answers, but never takes a
# broken replica out or back in.
CHECK_S = 10.0
CHECKS_STOPPED_S = 60.0
# A request that was sent may have reached the engine. Try it this often in total;
# refused connections don't count.
MAX_SENT = 2
# Remember this many requests that failed, to tell a bad request from a bad replica.
MAX_SUSPECTS = 1000
MAX_BODY_BYTES = 4_000_000
# httpcore looks at every idle connection, with a system call each, whenever a request
# starts or ends. With 256 of them that took 40% of the time at 120 requests/s, and the
# p99 of the first token was seconds. A new connection costs one round trip.
MAX_IDLE_CONNECTIONS = 32
# A long answer without streaming is one silent wait. These counters still move.
_PROGRESS = re.compile(r"^vllm:(?:generation|prompt)_tokens_total\{.*\} (\S+)$", re.M)
# How vLLM reports an error once the stream has begun: the status is 200 by then.
# Text of the model can't look like this, because JSON escapes its line breaks.
_STREAM_ERROR = re.compile(rb'(?:^|\n)data: ?\{"(?:error"|object": ?"error")')
# A broken request says nothing about the replica, also when vLLM notices it late.
_CLIENT_ERROR = re.compile(rb'"code": ?4\d\d')
# Another replica may serve it. 500 too: that is what vLLM answers when its engine
# process has died (EngineDeadError).
RETRY_STATUS = {500, 502, 503, 504}
log = logging.getLogger("uvicorn.error")  # the logger that uvicorn always shows


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("router_requests_total", "Requests sent to a replica.", ("replica", "status"), registry=self.registry)
        self.retries = Counter("router_retries_total", "Requests moved to another replica.", ("replica",), registry=self.registry)
        self.blocks = Counter("router_prompt_blocks_total", "Full prompt blocks routed.", registry=self.registry)
        self.matched = Counter("router_matched_blocks_total", "Blocks the chosen replica had probably cached.", registry=self.registry)
        self.stalls = Counter("router_stalls_total", "Replica taken out: work, but no output.", ("replica",), registry=self.registry)
        self.check_errors = Counter("router_check_errors_total", "Health checks that failed in a way the code did not expect.", registry=self.registry)
        self.rejected = Counter("router_rejections_total", "Answered 503: no replica answered.", registry=self.registry)
        self.shed = Counter("router_shed_total", "Answered 429: a new turn while every replica was full.", registry=self.registry)
        self.first_byte = Histogram(
            "router_first_byte_seconds", "From sending a request to the first body byte.", ("version",),
            buckets=(0.1, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 60), registry=self.registry,
        )
        self.canary = Gauge("router_canary_active", "1 while the new version gets its share.", registry=self.registry)
        self.passed = Gauge("router_canary_passed", "1 once the new version had enough attempts, was not stopped and does not fail more often than the old one.", registry=self.registry)
        self.doubtful = Gauge("router_canary_doubtful", "1 while the new version fails more often than the old one, but not enough to stop it.", registry=self.registry)
        self.canary_attempts = Gauge("router_canary_attempts", "Attempts of the whole rollout. Sum them over the router pods.", ("version",), registry=self.registry)
        self.canary_failures = Gauge("router_canary_failures", "Failed ones of them, a repeated conversation counted once.", ("version",), registry=self.registry)
        self.missed = Counter("router_canary_missed_total", "Requests of the canary share that the old version got: no canary was up.", registry=self.registry)
        self.rollbacks = Counter("router_canary_rollbacks_total", "The new version was stopped.", registry=self.registry)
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
        finish: Callable[[Replica, str], None], failed: Callable[[Replica, Exception | None], None],
    ) -> None:
        super().__init__(
            self._chunks(), upstream.status_code, media_type=upstream.headers.get("content-type"),
            headers={"x-routed-to": replica.url},
        )
        self._first, self._rest = first, rest
        self._upstream, self._replica, self._finish, self._failed = upstream, replica, finish, failed
        self._status = "cancelled"
        self._waiting_since: float | None = None  # for the replica, not for a slow client
        self._client_reads = False
        self._wait: asyncio.Timeout | None = None

    @property
    def replica(self) -> Replica:
        return self._replica

    def end_if_silent(self, now: float) -> None:
        """Its replica is stalled. No other one can go on with half an answer, but the
        client should know now, and not when its own timeout ends, if it has one."""
        if self._wait and self._waiting_since and now - self._waiting_since > STALL_S:
            self._wait.reschedule(0)
            self._wait = None  # once: a timer that has ended can't be moved

    def _pause(self) -> None:
        self._client_reads = True
        self._replica.pause(time.monotonic())

    def _resume(self) -> None:
        if self._client_reads:
            self._client_reads = False
            self._replica.wait(time.monotonic())

    async def _chunks(self) -> AsyncIterator[bytes]:
        # The start of a line may be in one chunk and its end in the next.
        tail, chunk, failed = b"", self._first, False
        try:
            while chunk is not None:
                if not failed and _STREAM_ERROR.search(tail + chunk):
                    failed, self._status = True, "stream_error"  # now: the client may leave at once
                    # A replica that fails fast is never busy, so it would get every request.
                    if not _CLIENT_ERROR.search(tail + chunk):
                        self._failed(self._replica, None)
                tail = (tail + chunk)[-32:]
                self._pause()
                yield chunk
                self._resume()
                self._waiting_since = time.monotonic()
                async with asyncio.timeout(None) as self._wait:
                    chunk = await anext(self._rest, None)
                self._waiting_since = self._wait = None
                if chunk is not None:
                    self._replica.made_progress(time.monotonic())
        except TimeoutError:
            self._status, self._waiting_since = "stalled", None
            if not (self.media_type or "").startswith("text/event-stream"):
                raise  # closes the connection: the client sees that the body is not complete
            yield b'data: {"error": {"message": "the model server stopped answering", "type": "ServiceUnavailable", "code": 503}}\n\ndata: [DONE]\n\n'
            return
        except httpx.HTTPError as exc:
            self._status = "broken_stream"
            self._failed(self._replica, exc)
            raise
        if not failed:
            self._status = str(self._upstream.status_code)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            if self._status == "cancelled" and self._waiting_since and time.monotonic() - self._waiting_since > STALL_S:
                self._status = "stalled"  # the client left because nothing came any more
            self._resume()  # a client that left while it was reading
            self._wait = None
            # Count first: closing may itself be cancelled. The close ends the
            # connection, which tells vLLM to stop generating.
            self._finish(self._replica, self._status)
            await self._upstream.aclose()


async def discover(target: str) -> list[str]:
    """The servers behind a DNS name, one per address."""
    host, _, port = target.rpartition(":")
    found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM, family=socket.AF_INET)
    return sorted({f"http://{address[0]}:{address[1]}" for *_, address in found})


def create_app(
    picker: Picker | None = None, client: httpx.AsyncClient | None = None, target: str = "", canary: Canary | None = None
) -> FastAPI:
    target = target or os.getenv("ROUTER_DISCOVER", "")
    canary_target = os.getenv("ROUTER_CANARY_DISCOVER", "")
    canary = canary or Canary(float(os.getenv("ROUTER_CANARY_SHARE", "0")))
    picker = picker or picker_from_env()
    max_inflight = int(os.getenv("ROUTER_MAX_INFLIGHT", "0"))
    # Router pods count only their own requests, so they share the limit. By the pods
    # that are there now: when one dies, the others take over its part.
    peers_target, peers = os.getenv("ROUTER_PEERS", ""), 1
    # Only for our own test requests: a user's request brings its own key.
    key = {"authorization": f"Bearer {value}"} if (value := os.getenv("VLLM_API_KEY")) else {}
    metrics = Metrics()
    metrics.canary.set(canary.share > 0)
    http = client or httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=2.0), limits=httpx.Limits(max_connections=None, max_keepalive_connections=MAX_IDLE_CONNECTIONS)
    )

    def drop(gauge: Gauge, replica: Replica) -> None:
        try:
            gauge.remove(replica.url)
        except KeyError:  # never checked
            pass

    def set_health(replica: Replica, healthy: bool) -> None:
        if healthy and not replica.healthy:
            replica.forget()
            replica.made_progress(time.monotonic())  # what it did before counts no more
        replica.healthy = healthy
        app.state.ready = app.state.ready or healthy
        if healthy:
            replica.failures = 0
        if replica in picker.replicas:  # one that left must not come back in the metrics
            metrics.up.labels(replica.url).set(healthy)
            metrics.inflight.labels(replica.url).set(replica.inflight)  # exists before the first request
            # A counter that first appears at 1 has no increase for Prometheus:
            # without the zero, the first stall would raise no alert.
            metrics.stalls.labels(replica.url)
            metrics.retries.labels(replica.url)

    def check_failed(replica: Replica, error: Exception | None = None) -> None:
        replica.failures += 1
        # A refused connection is certain: nothing listens there.
        if isinstance(error, httpx.ConnectError) or replica.failures >= MAX_FAILURES:
            set_health(replica, False)

    relays: set[RelayResponse] = set()  # answers that have begun

    # Where a request failed first; None once it failed on a second replica too.
    suspects: OrderedDict[int, Replica | None] = OrderedDict()

    def request_failed(replica: Replica, error: Exception | None = None, request: int = 0) -> None:
        """Counted apart from the checks: a passing /health must not clear these."""
        if isinstance(error, httpx.ConnectError):
            set_health(replica, False)
            return
        # One bad request that its client repeats must not take out every replica. Two
        # broken replicas can't hide behind this: each is the first for some requests.
        if suspects.setdefault(request, replica) is not replica:
            suspects[request] = None
            return
        if len(suspects) > MAX_SUSPECTS:
            suspects.popitem(last=False)
        replica.request_failures += 1
        if replica.request_failures >= MAX_FAILURES:
            replica.request_failures = MAX_FAILURES - 1
            replica.out_until, replica.must_answer = time.monotonic() + EJECT_S, True
            set_health(replica, False)

    def stalled(replica: Replica) -> bool:
        return replica.silent_s(time.monotonic()) > STALL_S

    async def look_for_progress(replica: Replica) -> None:
        try:
            answer = await http.get(f"{replica.url}/metrics", timeout=2.0)
        except httpx.HTTPError:
            return
        tokens = sum(float(value) for value in _PROGRESS.findall(answer.text))
        if replica.tokens is not None and tokens != replica.tokens:
            replica.made_progress(time.monotonic())
        replica.tokens = tokens

    async def one_token(replica: Replica) -> httpx.Response:
        models = await http.get(f"{replica.url}/v1/models", headers=key, timeout=2.0)
        if models.status_code == 401:  # never let it back would be worse than not knowing
            log.warning("a replica wants an API key: set VLLM_API_KEY, or /health alone decides when it comes back")
            return await http.get(f"{replica.url}/health", timeout=2.0)
        try:
            model = models.json()["data"][0]["id"]
        except (ValueError, KeyError, IndexError, TypeError):
            return models if models.status_code != 200 else httpx.Response(502)
        body = {"model": model, "messages": [{"role": "user", "content": "1"}], "max_tokens": 1, "stream": True}
        answer = await http.post(f"{replica.url}/v1/chat/completions", json=body, headers=key, timeout=ANSWER_S)
        return httpx.Response(502) if _STREAM_ERROR.search(answer.content) else answer

    async def check(replica: Replica) -> None:
        # From the first silent check on: a reading that is compared with an old
        # one would count tokens made long ago as progress now.
        if replica.healthy and replica.silent_s(time.monotonic()) > HEALTH_INTERVAL_S:
            await look_for_progress(replica)
        if stalled(replica) and replica.healthy:
            replica.out_until, replica.must_answer = time.monotonic() + EJECT_S, True
            metrics.stalls.labels(replica.url).inc()
            set_health(replica, False)
        if stalled(replica) and not replica.healthy:
            for relay in [r for r in relays if r.replica is replica]:
                relay.end_if_silent(time.monotonic())
        if time.monotonic() < replica.out_until:
            return
        ejected = replica.out_until
        try:
            answer = await (one_token(replica) if replica.must_answer else http.get(f"{replica.url}/health", timeout=2.0))
        except httpx.HTTPError as exc:
            check_failed(replica, exc)
            return
        if replica.out_until != ejected:  # taken out while we waited: the answer is older than that
            return
        if answer.status_code == 200:
            replica.must_answer = False
            set_health(replica, True)
        else:
            check_failed(replica)

    async def check_safely(replica: Replica) -> None:
        """What goes wrong with one replica must not end the checks of all."""
        try:
            await asyncio.wait_for(check(replica), CHECK_S)
        except TimeoutError as exc:
            check_failed(replica, exc)
        except Exception:
            metrics.check_errors.inc()
            log.exception("the check of %s failed", replica.url)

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
        configure_tracing("vllm-router")

        async def lookup(name: str, canary: bool) -> list[str]:
            if name:
                try:
                    # A lookup that hangs must not stop the health checks below.
                    return await asyncio.wait_for(discover(name), DISCOVER_S)
                except (OSError, TimeoutError):  # no ready pod, or DNS is down: keep what works
                    pass
            return [r.url for r in picker.replicas if r.canary == canary]

        async def refresh() -> None:
            before = picker.replicas
            urls, new = await asyncio.gather(lookup(target, False), lookup(canary_target, True))
            picker.update(urls, new)
            gone = [r for r in before if r not in picker.replicas]
            for replica in gone:
                drop(metrics.up, replica)
                if not replica.inflight:
                    drop(metrics.inflight, replica)

        async def count_peers() -> None:
            nonlocal peers
            try:
                peers = len(await asyncio.wait_for(discover(peers_target), DISCOVER_S)) or peers
            except (OSError, TimeoutError):
                pass

        async def watch() -> None:
            while True:
                try:
                    if peers_target:
                        await count_peers()
                    if target or canary_target:
                        await refresh()
                except Exception:
                    metrics.check_errors.inc()
                    log.exception("looking up the servers failed")
                await asyncio.gather(*(check_safely(r) for r in (*picker.replicas, *picker.leaving)))
                app.state.checked_at = time.monotonic()
                await asyncio.sleep(HEALTH_INTERVAL_S)

        task = asyncio.create_task(watch())
        yield
        task.cancel()
        await http.aclose()
        await stop_tracing()

    app = FastAPI(title="vLLM router", lifespan=lifespan)
    app.state.ready = False
    app.state.checked_at = time.monotonic()

    def finish(
        replica: Replica, status: str, conversation: bytes, span: Span,
        first_byte_s: float | None = None, waited_s: float | None = None, last_resort: bool = False, request: int = 0,
    ) -> None:
        """waited_s: how long the client waited before it left without a byte.
        last_resort: it was sent while the replica was out, because all were."""
        replica.ended(time.monotonic())
        span.set(status=status, first_byte_s=first_byte_s)
        if status != "cancelled" and not (status.isdigit() and int(status) < 400):
            span.failed(status)
        span.end()
        version = CANARY if replica.canary else STABLE
        if first_byte_s is not None:
            metrics.first_byte.labels(version).observe(first_byte_s)
        # A refused request (4xx) counts: a new version may not know an old option.
        reason = ""
        if status != "cancelled":
            reason = canary.record(version, status.isdigit() and int(status) < 400, first_byte_s, conversation)
        elif waited_s is not None:
            reason = canary.record_left(version, waited_s, conversation)
        metrics.passed.set(canary.passed)
        metrics.doubtful.set(canary.doubtful)
        metrics.canary_attempts.labels(version).set(canary.attempts[version])
        metrics.canary_failures.labels(version).set(len(canary.failures[version]))
        if reason:
            log.warning(json.dumps({"canary": "rolled back", "reason": reason}))
            metrics.canary.set(0)
            metrics.rollbacks.inc()
        if status.isdigit() and int(status) < 500:
            suspects.pop(request, None)
            replica.request_failures = 0
            if last_resort and int(status) < 400:
                # A whole answer proves more than our own test request, which a busy
                # replica may not answer in time.
                replica.must_answer = False
        metrics.inflight.labels(replica.url).set(replica.inflight)
        metrics.requests.labels(replica.url, status).inc()
        if replica in picker.leaving and not replica.inflight:
            picker.leaving.remove(replica)
            drop(metrics.inflight, replica)

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        raw = b""
        async for part in request.stream():
            raw += part
            if len(raw) > MAX_BODY_BYTES:
                return JSONResponse({"error": "the body is too large"}, 413)
        try:
            body = json.loads(raw)
            chain = prefix_hashes(body)
            conversation = canary.conversation(body)
        except (ValueError, AttributeError, TypeError):
            return JSONResponse({"error": "the body must be a chat completion request"}, 400)
        if request.headers.get("x-sheddable") == "1" and picker.full(math.ceil(max_inflight / peers), canary.group(conversation) == CANARY):
            metrics.shed.inc()
            return JSONResponse({"error": "the model servers are full; no new work now"}, 429, headers={"Retry-After": "5"})
        headers = {k: v for k, v in request.headers.items() if k in ("content-type", "authorization", "x-request-id", "traceparent", "tracestate")}
        gone = asyncio.create_task(client_gone(request))
        try:
            return await route(raw, chain, headers, gone, conversation)
        finally:
            gone.cancel()

    async def route(raw: bytes, chain: list[bytes], headers: dict[str, str], gone: asyncio.Task[None], conversation: bytes) -> Response:
        try_new = canary.group(conversation) == CANARY
        request, answer = hash(raw), None
        tried: list[Replica] = []
        sent = 0
        # Text from the client: keep only what an id needs, and not too much.
        request_id = re.sub(r"[^\w.-]", "", headers.get("x-request-id", ""))[:80] or None
        while sent < MAX_SENT and (replica := picker.pick(chain, tried, try_new and not tried)) is not None:
            if tried:
                metrics.retries.labels(tried[-1].url).inc()
            if try_new and not tried:
                canary.up = replica.canary
                metrics.missed.inc(not canary.up)
            tried.append(replica)  # a second try goes to the old version
            metrics.blocks.inc(len(chain))
            matched = replica.matched(chain)
            metrics.matched.inc(matched)
            replica.remember(chain)
            replica.pending += len(chain) - matched
            sent_at, last_resort = time.monotonic(), not replica.healthy
            replica.began(sent_at)
            sent += 1
            metrics.inflight.labels(replica.url).set(replica.inflight)
            log.info(json.dumps({"request_id": request_id, "replica": replica.url, "attempt": len(tried), "blocks": len(chain), "matched": matched}))
            # One span per attempt, so a retry shows up as two children of the turn.
            span = start_span("route", headers)
            span.set(replica=replica.url, attempt=len(tried), canary=replica.canary, inflight=replica.inflight, blocks=len(chain), matched=matched)
            sent_headers = dict(headers)
            span.inject(sent_headers)
            attempt = asyncio.create_task(start(replica, raw, sent_headers))

            def give_up() -> bool:
                if replica.healthy or not stalled(replica):
                    return False
                # Nothing better was left when this one was sent. The replica may
                # have recovered since it was taken out, so give it the full time.
                return not last_resort or time.monotonic() - sent_at > STALL_S

            try:
                while not attempt.done() and not gone.done() and not give_up():
                    await asyncio.wait({attempt, gone}, timeout=STALL_CHECK_S, return_when=asyncio.FIRST_COMPLETED)
                if not attempt.done() and not gone.done():  # stalled, and the client has no byte yet
                    attempt.cancel()
                    finish(replica, "stalled", conversation, span)
                    continue
                if not attempt.done():  # nobody waits for the answer: free the GPU
                    attempt.cancel()
                    finish(replica, "cancelled", conversation, span, waited_s=time.monotonic() - sent_at)
                    return Response(status_code=499)
                upstream, first, rest = attempt.result()
                replica.made_progress(time.monotonic())
            except httpx.HTTPError as exc:
                finish(replica, "error", conversation, span)
                request_failed(replica, exc, request)
                if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
                    sent -= 1
                continue
            except BaseException:  # the server is shutting down
                attempt.cancel()
                finish(replica, "cancelled", conversation, span)
                raise
            finally:  # the prefill is over, or nobody needs it any more
                replica.pending -= len(chain) - matched
            if upstream.status_code in RETRY_STATUS:
                await upstream.aclose()
                finish(replica, str(upstream.status_code), conversation, span)
                request_failed(replica, request=request)
                if upstream.status_code == 500:  # its reason, in case the next one fails too
                    answer = Response(first, 500, media_type=upstream.headers.get("content-type"), headers={"x-routed-to": replica.url})
                continue
            if upstream.status_code >= 500:
                request_failed(replica, request=request)
            count = partial(finish, conversation=conversation, span=span, first_byte_s=time.monotonic() - sent_at, last_resort=last_resort, request=request)

            def done(replica: Replica, status: str) -> None:
                relays.discard(relay)
                count(replica, status)

            relay = RelayResponse(upstream, first, rest, replica, done, partial(request_failed, request=request))
            relays.add(relay)
            return relay
        if answer:
            return answer
        metrics.rejected.inc()
        return JSONResponse({"error": "no replica can take the request"}, 503, headers={"Retry-After": "2"})

    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        headers = {k: v for k, v in request.headers.items() if k == "authorization"}
        tried: list[Replica] = []
        while (replica := picker.pick([], tried)) is not None:
            tried.append(replica)
            try:
                answer = await http.get(f"{replica.url}/v1/models", headers=headers, timeout=2.0)
            except httpx.HTTPError:  # the health check decides whether it is down
                continue
            return Response(answer.content, answer.status_code, media_type="application/json")
        return JSONResponse({"error": "no replica is up"}, 503)

    @app.get("/health")
    async def health() -> Response:
        up = [r.url for r in picker.replicas if r.healthy]
        return JSONResponse({"up": up, "total": len(picker.replicas)}, 200 if up else 503)

    @app.get("/live")
    async def live() -> Response:
        """For the liveness probe: answers only while the event loop runs, and 503
        when the checks have stopped."""
        return Response(status_code=200 if time.monotonic() - app.state.checked_at < CHECKS_STOPPED_S else 503)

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
    new = [u.strip().rstrip("/") for u in os.getenv("ROUTER_CANARY_REPLICAS", "").split(",") if u.strip()]
    capacity = int(os.getenv("ROUTER_CAPACITY_BLOCKS", "4096"))
    return Picker(
        [Replica(url, capacity, canary=url in new) for url in (*urls, *new)],
        policy=os.getenv("ROUTER_POLICY", "prefix"),
        load_factor=float(os.getenv("ROUTER_LOAD_FACTOR", "1.05")),
        capacity_blocks=capacity,
    )
