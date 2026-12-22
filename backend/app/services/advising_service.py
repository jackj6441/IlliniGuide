import json
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, replace
from time import perf_counter

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.config import debug_trace_allowed
from app.observability.metrics import ANSWERS, observe_tool_calls
from app.schemas import (
    ChatRequest,
    ChatResponse,
    CompareRequest,
    CompareResponse,
    CourseSummary,
    Recommendation,
    RecommendRequest,
    RecommendResponse,
)
from app.services.answer_synthesis import build_answer, stream_answer
from app.services.citations import citations_from_results
from app.services.llm import LLMClient, create_llm_client
from app.services.tools.compare_tools import compare_courses
from app.services.tools.directions import direction_label
from app.services.tools.dispatcher import DispatchedResults, execute_plan
from app.services.tools.recommend_tools import recommend_courses
from app.services.tools.router import plan_tools
from app.services.tools.schemas import CourseRecommendation, ToolPlan
from app.services.tools.trace import ToolTraceCollector


@dataclass
class _PreparedChat:
    """State shared by the blocking and streaming answer paths."""

    plan: ToolPlan
    results: DispatchedResults
    collector: ToolTraceCollector
    client: LLMClient
    started_at: float

    def latency_ms(self) -> int:
        return int((perf_counter() - self.started_at) * 1000)

    def record_metrics(self) -> None:
        observe_tool_calls(self.collector.tool_calls())
        ANSWERS.labels(mode=self.collector.answer_mode, intent=self.plan.intent).inc()


async def _prepare_chat(
    request: ChatRequest, db_session: Session, llm_client: LLMClient | None
) -> _PreparedChat:
    started_at = perf_counter()
    collector = ToolTraceCollector()
    plan = plan_tools(request.message, request.completed_courses, request.history)
    # Tools do blocking DB I/O and CPU embedding work. Running them on the
    # event loop would stall every other in-flight request (including
    # token streaming), so they go to the threadpool.
    results = await run_in_threadpool(_run_tools, db_session, plan, collector)
    return _PreparedChat(
        plan, results, collector, llm_client or create_llm_client(), started_at
    )


def _run_tools(
    db_session: Session | None, plan: ToolPlan, collector: ToolTraceCollector
) -> DispatchedResults:
    try:
        return execute_plan(db_session, plan, collector)
    finally:
        # Return the pooled connection before the LLM starts. Generation takes
        # seconds and needs no database; holding the connection would cap
        # concurrent chats at the pool size.
        if db_session is not None:
            db_session.close()


async def build_chat_response(
    request: ChatRequest,
    db_session: Session,
    llm_client: LLMClient | None = None,
) -> ChatResponse:
    """End-to-end chat pipeline: router → dispatcher → LLM synthesis.

    ``llm_client`` is injectable for tests. Production callers pass nothing;
    the factory reads ``LLM_BACKEND`` from env and returns the right backend.
    """
    chat = await _prepare_chat(request, db_session, llm_client)
    answer = await build_answer(
        chat.plan.intent, request.message, chat.results, chat.client, chat.collector
    )
    chat.record_metrics()
    return ChatResponse(
        answer=answer,
        answer_mode=chat.collector.answer_mode,
        citations=citations_from_results(chat.results),
        used_tools=chat.collector.tool_names(),
        debug_trace=chat.collector.to_debug_trace() if _debug(request.debug) else None,
        latency_ms=chat.latency_ms(),
    )


async def open_chat_stream(
    request: ChatRequest,
    db_session: Session,
    llm_client: LLMClient | None = None,
) -> AsyncIterator[str]:
    """Run the tools, then return an iterator of Server-Sent Events (SSE).

    Tool failures raise here, before the caller has sent response headers.

    Event schema (each line ends with ``\\n\\n`` per the SSE spec):

    - ``data: {"type": "content", "delta": "..."}`` — a text chunk.
      Emitted 1..N times.
    - ``data: {"type": "metadata", "answer_mode": "llm", "citations": [...],
      "used_tools": [...], "latency_ms": 123, "debug_trace": {...}?}`` —
      emitted once, after the text. ``answer_mode`` is only known then.
    - ``data: [DONE]`` — end-of-stream marker. Its absence means the
      connection was cut.
    """
    chat = await _prepare_chat(request, db_session, llm_client)
    return _chat_events(request, chat)


async def _chat_events(request: ChatRequest, chat: _PreparedChat) -> AsyncIterator[str]:
    async for chunk in stream_answer(
        chat.plan.intent, request.message, chat.results, chat.client, chat.collector
    ):
        yield _sse_event({"type": "content", "delta": chunk})

    chat.record_metrics()
    metadata: dict = {
        "type": "metadata",
        "answer_mode": chat.collector.answer_mode,
        "citations": [item.model_dump() for item in citations_from_results(chat.results)],
        "used_tools": chat.collector.tool_names(),
        "latency_ms": chat.latency_ms(),
    }
    if _debug(request.debug):
        metadata["debug_trace"] = chat.collector.to_debug_trace().model_dump()

    yield _sse_event(metadata)
    yield "data: [DONE]\n\n"


def _debug(requested: bool) -> bool:
    return requested and debug_trace_allowed()


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def build_compare_response(
    request: CompareRequest,
    db_session: Session,
) -> CompareResponse:
    """Run compare_courses and shape the result for the compare endpoint.

    This is a direct endpoint (no router or LLM): the UI already knows the
    intent and the course ids.
    """
    comparison = compare_courses(
        db_session,
        request.course_ids,
        dimension=request.dimension,
        completed_courses=request.completed_courses,
    )
    found_ids = [item.course_id for item in comparison.courses]
    missing_ids = [item for item in comparison.course_ids if item not in found_ids]
    summary = f"Compared {', '.join(found_ids)}." if found_ids else ""
    if missing_ids:
        summary += f" Not found in the ECE/CS catalog: {', '.join(missing_ids)}."

    return CompareResponse(
        summary=summary.strip(),
        courses=[
            CourseSummary(
                course_id=item.course_id,
                title=item.title or item.course_id,
                notes=item.notes,
            )
            for item in comparison.courses
        ],
        comparison=asdict(comparison),
        citations=citations_from_results(DispatchedResults(comparison=comparison)),
    )


def build_recommend_response(
    request: RecommendRequest,
    db_session: Session,
) -> RecommendResponse:
    """Run recommend_courses and shape the result for the recommend endpoint."""
    result = recommend_courses(
        db_session,
        request.target_direction,
        completed_courses=request.completed_courses,
        max_results=request.max_results,
    )
    debug_scores = None
    if _debug(request.debug):
        debug_scores = [
            {
                "course_id": item.course_id,
                "title": item.title,
                "score": item.score,
                "score_breakdown": item.score_breakdown,
                "reason_codes": item.reason_codes,
                "target_direction": result.target_direction,
                "completed_courses": result.completed_courses,
            }
            for item in result.recommendations
        ]
    return RecommendResponse(
        recommendations=[
            Recommendation(
                course_id=item.course_id,
                title=item.title,
                reason=_format_reason(item, result.target_direction),
                description=item.description,
                average_gpa=item.average_gpa,
                citations=citations_from_results(
                    DispatchedResults(
                        recommendations=replace(result, recommendations=[item])
                    )
                ),
            )
            for item in result.recommendations
        ],
        debug_scores=debug_scores,
    )


def _format_reason(item: CourseRecommendation, direction: str) -> str:
    """Plain-language reason; internal codes and scores stay out of the UI."""
    parts = [f"Matches {direction_label(direction)}."]
    if "prerequisites_satisfied" in item.reason_codes:
        parts.append("No unmet prerequisites found.")
    parts += [note.rstrip(".") + "." for note in item.notes]
    return " ".join(parts)
