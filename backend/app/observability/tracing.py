"""Traces that follow one agent turn from the app through the router into vLLM.

Off unless OTEL_EXPORTER_OTLP_ENDPOINT is set and the optional packages are there
(``pip install ".[tracing]"``). The rest is standard OpenTelemetry configuration:
OTEL_SERVICE_NAME, OTEL_TRACES_SAMPLER and so on. vLLM joins the same trace with
``--otlp-traces-endpoint``: it reads the ``traceparent`` header that ``inject`` adds.

Spans hold names, counts and times. Never put text of a conversation into one.
The router image contains this file too, so it imports nothing from the app.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from typing import Any

try:
    from opentelemetry import propagate, trace
except ImportError:  # the public site does not install it
    propagate = trace = None  # type: ignore[assignment]


class Span:
    """The few operations we use; all do nothing without a real span."""

    def __init__(self, real: Any = None) -> None:
        self._real = real

    def set(self, **attributes: str | int | float | bool | None) -> None:
        if self._real is not None:
            self._real.set_attributes({k: v for k, v in attributes.items() if v is not None})

    def failed(self, reason: str) -> None:
        if self._real is not None:
            self._real.set_status(trace.StatusCode.ERROR, reason)

    def end(self) -> None:
        if self._real is not None:
            self._real.end()

    def inject(self, headers: MutableMapping[str, str]) -> None:
        """Make the receiver of these headers a child of this span."""
        if self._real is not None:
            propagate.inject(headers, trace.set_span_in_context(self._real))


def configure_tracing(service: str) -> bool:
    if trace is None or not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", service)})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True


def start(name: str, headers: Mapping[str, str] | None = None) -> Span:
    """A span that the caller ends. With headers, a child of the sender's span."""
    if trace is None:
        return Span()
    context = propagate.extract(headers) if headers is not None else None
    return Span(trace.get_tracer("illiniguide").start_span(name, context))


@contextmanager
def span(name: str) -> Iterator[Span]:
    """The current span inside the block: spans that start there are its children."""
    if trace is None:
        yield Span()
        return
    # An exception marks the span as failed, but its message may hold user text.
    with trace.get_tracer("illiniguide").start_as_current_span(name, record_exception=False, set_status_on_exception=False) as real:
        try:
            yield Span(real)
        except Exception as exc:  # a student who leaves is not an error
            real.set_status(trace.StatusCode.ERROR, type(exc).__name__)
            raise


def annotate(**attributes: str | int | float | bool | None) -> None:
    """Add to the span that is open around the caller."""
    if trace is not None:
        Span(trace.get_current_span()).set(**attributes)


def inject_current(headers: MutableMapping[str, str]) -> None:
    if trace is not None and trace.get_current_span().get_span_context().is_valid:
        propagate.inject(headers)
