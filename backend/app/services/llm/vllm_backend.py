"""OpenAI-compatible remote backend used for both vLLM and external_debug.

This is a thin wrapper over ``POST /v1/chat/completions`` using ``httpx``.
It exists so route handlers, tools, and the answer synthesizer never talk
to an HTTP client directly — they go through the ``LLMClient`` Protocol
and the factory chooses this class when ``LLM_BACKEND`` is ``vllm_remote``
or ``external_debug``.

The class is deliberately small: one payload builder, one response parser,
one retry loop. Everything is testable without a running vLLM by injecting
``httpx.MockTransport``.
"""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

import httpx

from app.observability.request_log import current_request_id
from app.observability.tracing import inject_current
from app.services.llm.circuit_breaker import CircuitBreaker
from app.services.llm.client import (
    BACKEND_VLLM_REMOTE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    _validate_generate_kwargs,
)
from app.services.llm.router_entry import RouterEntry, conversation_key
from app.services.llm.schemas import ChatMessage, LLMBusyError, LLMMessage, LLMResponse, ToolCall, sheddable
from app.services.llm.thinking_filter import ThinkingFilter, strip_thinking


CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_INITIAL_BACKOFF_SECONDS = 0.5
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5.0
THINKING_TOKENS = 2000
# Keep-alive pool sized above the expected gateway concurrency so a burst of
# requests does not wait on connection setup to the co-located vLLM server.
DEFAULT_POOL_MAX_CONNECTIONS = 256
DEFAULT_POOL_MAX_KEEPALIVE = 64

UsageCallback = Callable[[dict[str, Any]], None]

# Process-wide pooled clients keyed by (event loop id, base_url, timeout).
# httpx.AsyncClient is bound to the loop it first runs on, so the loop id is
# part of the key; tests that spin up a fresh loop get a fresh client.
_SHARED_CLIENTS: dict[tuple[int, str, float], httpx.AsyncClient] = {}

# One breaker per LLM server, shared by all requests in this process.
_BREAKERS: dict[str, CircuitBreaker] = {}

# One per headless Service: the pods it found and the ones that just failed.
_ENTRIES: dict[str, RouterEntry] = {}

# Not ReadTimeout: a server that is too slow is usually overloaded, and a retry
# makes the user wait again while adding a second generation to its queue.
_RETRIABLE_HTTPX_ERRORS: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
)
# Nothing was sent, so nothing can have been answered.
_NOT_CONNECTED: tuple[type[Exception], ...] = (httpx.ConnectError, httpx.ConnectTimeout)


class VLLMBackendError(Exception):
    """Base class for all errors raised by the remote LLM backend."""


class VLLMServerError(VLLMBackendError):
    """Server-side (5xx) or transport-layer error. Retriable."""


class VLLMUnavailableError(VLLMBackendError):
    """The circuit breaker is open; the server was not contacted."""


class VLLMClientError(VLLMBackendError):
    """Client-side (4xx) error. Never retried — retry cannot fix it."""


class VLLMBusyError(VLLMClientError, LLMBusyError):
    """429. Not retried either: a retry adds load, and the user would wait."""


@dataclass
class VLLMRemoteClient:
    base_url: str
    model_name: str
    api_key: str | None = None
    backend_name: str = BACKEND_VLLM_REMOTE
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    initial_backoff_seconds: float = DEFAULT_INITIAL_BACKOFF_SECONDS
    transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False)
    breaker: CircuitBreaker | None = field(default=None, repr=False)
    # Let a reasoning model think before a tool call or an answer. Slower.
    think_in_chat: bool = False
    # Several router pods: each conversation always enters at the same one.
    entry: RouterEntry | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.breaker is None:
            # Injected transports (tests) must not share process-wide state.
            self.breaker = (
                CircuitBreaker()
                if self.transport is not None
                else _BREAKERS.setdefault(self.base_url, CircuitBreaker())
            )

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMResponse:
        _validate_generate_kwargs(temperature, max_tokens)

        payload = self._build_payload(messages, temperature, max_tokens)
        started_at = perf_counter()
        with self._guard():
            raw = await self._post_with_retry(payload)
        latency_ms = max(0, int((perf_counter() - started_at) * 1000))

        return self._parse_response(raw, latency_ms)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: Literal["auto", "required", "none"] = "auto",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        json_schema: dict[str, Any] | None = None,
        regex: str | None = None,
    ) -> ChatMessage:
        """One turn with function calling, or with an answer that must fit ``json_schema`` or ``regex``.

        vLLM must run with ``--enable-auto-tool-choice`` and a
        ``--tool-call-parser`` that matches the model (``hermes`` for Qwen).
        The tools stay in the prompt with ``tool_choice="none"``, so the cached
        prefix is still valid.
        """
        _validate_generate_kwargs(temperature, max_tokens)
        payload = self._build_payload([], temperature, max_tokens)
        if self.think_in_chat and self.backend_name == BACKEND_VLLM_REMOTE:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["max_tokens"] = max_tokens + THINKING_TOKENS
        payload["messages"] = messages
        if tools:
            payload |= {"tools": tools, "tool_choice": tool_choice}
        if json_schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": json_schema, "strict": True}}
        if regex:  # vLLM's own field; json_schema is the one other servers know too
            payload["structured_outputs"] = {"regex": regex}
        with self._guard():
            raw = await self._post_with_retry(payload)
        try:
            choice = raw["choices"][0]
            message = choice["message"]
            calls = tuple(
                ToolCall(str(item.get("id") or f"call_{n}"), item["function"]["name"], item["function"]["arguments"])
                for n, item in enumerate(message.get("tool_calls") or ())
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise VLLMServerError(f"unusable chat response: {str(raw)[:300]}") from exc
        usage = raw.get("usage") or {}
        return ChatMessage(
            strip_thinking(message.get("content") or ""), calls, usage.get("prompt_tokens"), usage.get("completion_tokens"),
            cut_off=choice.get("finish_reason") == "length",
        )

    async def stream_generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        on_usage: UsageCallback | None = None,
    ) -> AsyncIterator[str]:
        """Yield content deltas; report final token usage through ``on_usage``.

        ``stream_options.include_usage`` asks the OpenAI-compatible server to
        append one last chunk with ``usage`` (and empty ``choices``). That is
        the only exact completion-token count available on the streaming
        path; counting SSE chunks is not the same thing.
        """
        _validate_generate_kwargs(temperature, max_tokens)

        payload = self._build_payload(messages, temperature, max_tokens)
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

        thinking = ThinkingFilter()
        with self._guard() as answered:
            for left in range(self.max_retries if self.entry else 0, -1, -1):
                try:
                    async for delta in self._stream_deltas(payload, on_usage):
                        answered[:] = [delta]
                        visible = thinking.feed(delta)
                        if visible:
                            yield visible
                    break
                except _NOT_CONNECTED:  # so before the first delta: try another router pod
                    if not left:
                        raise
        rest = thinking.finish()
        if rest:
            yield rest

    async def _stream_deltas(
        self, payload: dict[str, Any], on_usage: UsageCallback | None
    ) -> AsyncIterator[str]:
        async with self._client_scope() as client:
            async with self._entered(payload) as url, client.stream(
                "POST",
                url,
                json=payload,
                headers=self._headers(),
            ) as response:
                if response.status_code >= 500:
                    body = (await response.aread()).decode(errors="replace")
                    raise VLLMServerError(
                        f"vLLM server returned {response.status_code}: {body[:500]}"
                    )
                if response.status_code >= 400:
                    body = (await response.aread()).decode(errors="replace")
                    raise VLLMClientError(
                        f"vLLM server returned {response.status_code}: {body[:500]}"
                    )

                done = False
                async for line in response.aiter_lines():
                    if _DONE.match(line):
                        done = True  # and read on: closing early would end the connection
                    _raise_stream_error(line)
                    if on_usage is not None:
                        usage = _parse_sse_usage_line(line)
                        if usage is not None:
                            on_usage(usage)
                            continue
                    delta = _parse_sse_data_line(line)
                    if delta is not None:
                        yield delta
                if not done:  # every whole answer ends with it
                    raise VLLMServerError("vLLM stream ended before the answer did")

    @contextmanager
    def _guard(self) -> Iterator[list[str]]:
        """Fail fast while the server is down and record the call's outcome.

        A stream puts its first delta into the list. If its reader leaves after that,
        the server had answered; before that, nobody knows."""
        assert self.breaker is not None
        if not self.breaker.allow():
            raise VLLMUnavailableError("LLM server marked down; not contacted")
        began, answered = self.breaker.clock(), []
        try:
            yield answered
        except (VLLMServerError, httpx.HTTPError):
            self.breaker.record_failure(began)
            raise
        except (GeneratorExit, asyncio.CancelledError):
            if answered:
                self.breaker.record_success()
            raise
        except VLLMClientError:
            # A 4xx proves the server is up.
            self.breaker.record_success()
            raise
        else:
            self.breaker.record_success()

    def _build_payload(
        self,
        messages: list[LLMMessage],
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": msg.role, "content": msg.content} for msg in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.backend_name == BACKEND_VLLM_REMOTE:
            # A vLLM extension; other OpenAI-compatible APIs may reject it.
            # Chat templates without a thinking mode ignore it.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    async def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._post(payload)
                if response.status_code >= 500:
                    raise VLLMServerError(
                        f"vLLM server returned {response.status_code}: "
                        f"{response.text[:500]}"
                    )
                if response.status_code >= 400:
                    kind = VLLMBusyError if response.status_code == 429 else VLLMClientError
                    raise kind(
                        f"vLLM server returned {response.status_code}: "
                        f"{response.text[:500]}"
                    )
                return response.json()
            except _RETRIABLE_HTTPX_ERRORS as exc:
                last_exc = VLLMServerError(f"transport error: {exc!r}")
            except VLLMServerError as exc:
                last_exc = exc
            # non-retriable exceptions (VLLMClientError, httpx.HTTPStatusError
            # from unexpected paths, plain exceptions) propagate immediately

            if attempt >= self.max_retries:
                assert last_exc is not None
                raise last_exc
            await asyncio.sleep(self.initial_backoff_seconds * (2 ** attempt))

        # loop always returns or raises, but keep type checkers happy
        assert last_exc is not None
        raise last_exc

    async def _post(self, payload: dict[str, Any]) -> httpx.Response:
        async with self._client_scope() as client:
            async with self._entered(payload) as url:
                return await client.post(url, json=payload, headers=self._headers())

    @asynccontextmanager
    async def _entered(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        """The URL to call. A pod that can't be reached is left out for a while,
        so the next attempt meets another one."""
        pod = await self.entry.pick(conversation_key(payload["messages"])) if self.entry else None
        try:
            yield (pod or "") + CHAT_COMPLETIONS_PATH
        except _NOT_CONNECTED:
            if self.entry and pod:
                self.entry.failed(pod)
            raise

    @asynccontextmanager
    async def _client_scope(self) -> AsyncIterator[httpx.AsyncClient]:
        """Yield an HTTP client: the shared keep-alive pool in production.

        An injected ``transport`` (tests) gets a throwaway client so test
        handlers never leak into the process-wide pool.
        """
        if self.transport is not None:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self.transport,
            ) as client:
                yield client
            return
        yield _shared_client(self.base_url, self.timeout_seconds)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if sheddable.get():
            headers["X-Sheddable"] = "1"  # router/main.py may answer 429
        if request_id := current_request_id.get():
            # vLLM uses the header as its own id, which must be unique: a turn
            # makes several calls. The common beginning still finds them all.
            headers["X-Request-ID"] = f"{request_id}-{uuid4().hex[:6]}"
        inject_current(headers)
        return headers

    def _parse_response(
        self, raw: dict[str, Any], latency_ms: int
    ) -> LLMResponse:
        try:
            content = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VLLMServerError(
                f"vLLM response missing choices/message/content: {raw!r}"
            ) from exc
        if not isinstance(content, str):  # null when the tokens ran out during the reasoning
            raise VLLMServerError("vLLM response has no content")

        usage = raw.get("usage") or {}
        return LLMResponse(
            content=strip_thinking(content),
            model=raw.get("model", self.model_name),
            backend=self.backend_name,
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


_DONE = re.compile(r"data: ?\[DONE\]")


def _raise_stream_error(line: str) -> None:
    """vLLM, and our router, report an error in the stream once the status 200 is sent."""
    try:
        event = json.loads(line.removeprefix("data:")) if line.startswith("data:") else None
    except json.JSONDecodeError:
        return
    if not isinstance(event, dict) or not (event.get("error") or event.get("object") == "error"):
        return
    error = event["error"] if isinstance(event.get("error"), dict) else event
    code = error.get("code")
    kind = VLLMClientError if isinstance(code, int) and 400 <= code < 500 else VLLMServerError
    raise kind(f"vLLM error in the stream: {str(error.get('message') or event)[:500]}")


def _parse_sse_data_line(line: str) -> str | None:
    """Extract the content delta from one line of an OpenAI-style SSE stream.

    Returns the delta string, or None if the line is not a content chunk.
    Blank lines, ``data: [DONE]`` terminators, non-``data:`` lines, and
    events that carry only role or finish_reason produce None.
    """
    if not line or not line.startswith("data:"):
        return None
    payload = line[len("data:") :].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        event = json.loads(payload)
    except json.JSONDecodeError:
        return None
    try:
        delta = event["choices"][0].get("delta", {}) or {}
    except (KeyError, IndexError, TypeError):
        return None
    content = delta.get("content")
    if not isinstance(content, str) or not content:
        return None
    return content


def _parse_sse_usage_line(line: str) -> dict[str, Any] | None:
    """Return the ``usage`` object from the final include_usage chunk, if any."""
    if not line.startswith("data:"):
        return None
    payload = line[len("data:") :].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        event = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict):
        return None
    usage = event.get("usage")
    if isinstance(usage, dict) and not event.get("choices"):
        return usage
    return None


def _shared_client(base_url: str, timeout_seconds: float) -> httpx.AsyncClient:
    loop_id = id(asyncio.get_running_loop())
    key = (loop_id, base_url, timeout_seconds)
    client = _SHARED_CLIENTS.get(key)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(
                timeout_seconds, connect=DEFAULT_CONNECT_TIMEOUT_SECONDS
            ),
            limits=httpx.Limits(
                max_connections=DEFAULT_POOL_MAX_CONNECTIONS,
                max_keepalive_connections=DEFAULT_POOL_MAX_KEEPALIVE,
            ),
        )
        _SHARED_CLIENTS[key] = client
    return client


def shared_entry(name: str) -> RouterEntry:
    return _ENTRIES.setdefault(name, RouterEntry(name))


async def close_shared_clients() -> None:
    """Close pooled clients owned by the current event loop (app shutdown)."""
    loop_id = id(asyncio.get_running_loop())
    for key in [k for k in _SHARED_CLIENTS if k[0] == loop_id]:
        await _SHARED_CLIENTS.pop(key).aclose()
