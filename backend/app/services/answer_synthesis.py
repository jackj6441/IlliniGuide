from collections.abc import AsyncIterator
from time import perf_counter

from app.observability.request_log import log_failure
from app.services.evidence_answer import no_evidence_answer, render_evidence_answer
from app.services.llm.client import BACKEND_EVIDENCE_ONLY, LLMClient
from app.observability.metrics import observe_stream_ttft
from app.services.llm.prompt_templates import build_prompt_messages
from app.services.tools.dispatcher import DispatchedResults
from app.services.tools.trace import ToolTraceCollector


# How the text the user sees was produced. Part of the public API.
MODE_LLM = "llm"
MODE_EVIDENCE_ONLY = "evidence_only"
MODE_LLM_TRUNCATED = "llm_truncated"


def _answer_without_llm(
    intent: str,
    results: DispatchedResults,
    llm_client: LLMClient,
    collector: ToolTraceCollector,
) -> str | None:
    """Return a deterministic answer when the LLM should not be called."""
    nothing_found = no_evidence_answer(intent, results)
    if nothing_found is not None:
        collector.add_note("No evidence found; the LLM was not called.")
        collector.answer_mode = MODE_EVIDENCE_ONLY
        return nothing_found
    if llm_client.backend_name == BACKEND_EVIDENCE_ONLY:
        collector.answer_mode = MODE_EVIDENCE_ONLY
        return render_evidence_answer(intent, results)
    return None


async def build_answer(
    intent: str,
    query: str,
    results: DispatchedResults,
    llm_client: LLMClient,
    collector: ToolTraceCollector,
) -> str:
    """Return a grounded natural-language answer for the given intent.

    Primary path: build intent-specific prompt messages, call the LLM,
    return its content. Fallback path: on any LLM error, record a note
    and return a deterministic evidence answer so the user is not blocked
    on infrastructure hiccups. The LLM call is timed via the collector,
    so its latency and status show up in the debug trace just like any
    other tool.
    """
    direct = _answer_without_llm(intent, results, llm_client, collector)
    if direct is not None:
        return direct

    messages = build_prompt_messages(intent, query, results)
    try:
        with collector.time_tool(
            "llm_generate",
            {
                "backend": llm_client.backend_name,
                "model": llm_client.model_name,
                "n_messages": len(messages),
            },
        ) as span:
            response = await llm_client.generate(messages)
            span.set_result_summary(
                {
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "backend_latency_ms": response.latency_ms,
                }
            )
        if not response.content.strip():
            raise ValueError("LLM returned an empty answer")
        collector.answer_mode = MODE_LLM
        return response.content
    except Exception as exc:
        log_failure("llm", exc)
        collector.add_note(
            f"LLM call failed ({type(exc).__name__}: {exc}); "
            "falling back to the evidence-only answer."
        )
        collector.answer_mode = MODE_EVIDENCE_ONLY
        return render_evidence_answer(intent, results)


async def stream_answer(
    intent: str,
    query: str,
    results: DispatchedResults,
    llm_client: LLMClient,
    collector: ToolTraceCollector,
) -> AsyncIterator[str]:
    """Yield the LLM answer incrementally as chunks arrive.

    Records the streaming call in the collector as ``llm_generate_stream``.
    Falls back to the deterministic evidence answer in two cases:

    1. The LLM fails before yielding anything → the evidence answer as one
       chunk, note added, status=error recorded.
    2. The LLM fails mid-stream → whatever chunks already reached the
       client stay; ``answer_mode`` becomes ``llm_truncated`` so the UI can
       say so, and status=error is recorded with ``partial: True``.
    """
    direct = _answer_without_llm(intent, results, llm_client, collector)
    if direct is not None:
        yield direct
        return

    messages = build_prompt_messages(intent, query, results)
    arguments = {
        "backend": llm_client.backend_name,
        "model": llm_client.model_name,
        "n_messages": len(messages),
    }

    started_at = perf_counter()
    chunks_yielded = 0
    stream_error: str | None = None
    usage: dict = {}

    try:
        async for chunk in llm_client.stream_generate(messages, on_usage=usage.update):
            if not chunk:
                continue
            if chunks_yielded == 0:
                observe_stream_ttft(
                    backend=llm_client.backend_name,
                    model=llm_client.model_name,
                    duration_seconds=perf_counter() - started_at,
                )
            chunks_yielded += 1
            yield chunk
        if chunks_yielded == 0:
            stream_error = "LLM stream ended without any content"
    except Exception as exc:
        log_failure("llm", exc)
        stream_error = f"{type(exc).__name__}: {exc}"

    latency_ms = max(0, int((perf_counter() - started_at) * 1000))

    if stream_error is None:
        collector.answer_mode = MODE_LLM
        collector.record_completed_tool(
            "llm_generate_stream",
            arguments,
            status="success",
            latency_ms=latency_ms,
            result_summary={
                "chunks_yielded": chunks_yielded,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            },
        )
        return

    if chunks_yielded == 0:
        collector.answer_mode = MODE_EVIDENCE_ONLY
        collector.record_completed_tool(
            "llm_generate_stream",
            arguments,
            status="error",
            latency_ms=latency_ms,
            error=stream_error,
            result_summary={"chunks_yielded": 0},
        )
        collector.add_note(
            f"LLM stream failed before any output ({stream_error}); "
            "falling back to the evidence-only answer."
        )
        yield render_evidence_answer(intent, results)
        return

    collector.answer_mode = MODE_LLM_TRUNCATED
    collector.record_completed_tool(
        "llm_generate_stream",
        arguments,
        status="error",
        latency_ms=latency_ms,
        error=stream_error,
        result_summary={"chunks_yielded": chunks_yielded, "partial": True},
    )
    collector.add_note(
        f"LLM stream failed mid-response ({stream_error}); "
        f"response is truncated after {chunks_yielded} chunk(s)."
    )
