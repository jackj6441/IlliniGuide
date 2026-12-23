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
from app.observability.request_log import log_failure
from app.services.advisor import Reply, respond
from app.services.advisor.context import ConversationContext, Selection
from app.services.answer_synthesis import MODE_EVIDENCE_ONLY, build_answer, stream_answer
from app.services.citations import citations_from_results
from app.services.llm import LLMClient, create_llm_client
from app.services.llm.client import BACKEND_EVIDENCE_ONLY
from app.services.tools.compare_tools import compare_courses
from app.services.tools.course_tools import get_course_profile
from app.services.tools.gpa_tools import get_gpa_stats
from app.services.tools.directions import direction_label
from app.services.tools.dispatcher import DispatchedResults, execute_plan
from app.services.tools.recommend_tools import recommend_courses
from app.services.rag.normalize import extract_course_ids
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
    context: ConversationContext
    # Set when the conversation engine already wrote the answer.
    answer: str | None = None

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
    client = llm_client or create_llm_client()
    reply, question = await run_in_threadpool(_ask_advisor, db_session, request, collector, client)
    if reply is not None:
        plan, results, answer = reply
        context = _remember(request, answer.context)
        return _PreparedChat(plan, results, collector, client, started_at, context, answer.text)
    plan = plan_tools(question, request.completed_courses, _history(request))
    # Tools do blocking DB I/O and CPU embedding work. Running them on the
    # event loop would stall every other in-flight request (including
    # token streaming), so they go to the threadpool.
    results = await run_in_threadpool(_run_tools, db_session, plan, collector)
    return _PreparedChat(plan, results, collector, client, started_at, _remember(request, _context_of(plan, results)))


_LLM_KINDS = frozenset({
    "about", "choose_course", "difference", "course_search", "pick_course", "eligibility", "prerequisites", "requires", "covers",
})


def _ask_advisor(
    db_session: Session | None,
    request: ChatRequest,
    collector: ToolTraceCollector,
    client: LLMClient,
) -> tuple[tuple[ToolPlan, DispatchedResults, Reply] | None, str]:
    """Try the conversation engine; also return the question, tidied. A
    failure falls back to the tool pipeline."""
    if db_session is None:
        return None, request.message
    try:
        reply, question = respond(
            db_session, request.message, request.completed_courses, request.history, request.context
        )
        # A real LLM writes a better answer to a first question about facts:
        # the tools find the evidence and the model explains it.
        for_llm = (
            client.backend_name != BACKEND_EVIDENCE_ONLY
            and request.context is None
            and reply is not None
            and reply.kind in _LLM_KINDS
        )
        if reply is None or for_llm:
            return None, question or request.message
        collector.set_intent(reply.intent)
        with collector.time_tool("advisor", {"kind": reply.kind}) as span:
            profiles = {item: get_course_profile(db_session, item) for item in reply.courses[:8]}
            # An answer that quotes grades must cite the grade data, not only the catalog.
            quotes_grades = any(word in reply.text for word in ("GPA", "averages", "graded students"))
            grades = {item: get_gpa_stats(db_session, item) for item in reply.courses[:8]} if quotes_grades else {}
            summary: dict = {"n_courses": len(reply.courses)}
            if reply.readiness is not None:
                summary["readiness"] = reply.readiness
            span.set_result_summary(summary)
    except Exception as exc:
        log_failure("advisor", exc)
        db_session.rollback()
        return None, request.message
    db_session.close()
    collector.answer_mode = MODE_EVIDENCE_ONLY
    plan = ToolPlan(reply.intent, reply.courses, None, request.completed_courses, [], [])
    return (plan, DispatchedResults(course_profiles=profiles, gpa_stats=grades), reply), request.message


def _remember(request: ChatRequest, context: ConversationContext) -> ConversationContext:
    """Keep the last few single courses, so "which of those two" works."""
    before = request.context
    if before is None or context.kind != "courses" or before.kind != "courses":
        return context
    if len(context.courses) != 1:
        return context
    earlier = [item for item in before.courses if item not in context.courses][-3:]
    return context.model_copy(update={"courses": [*earlier, *context.courses]})


def _history(request: ChatRequest) -> list[str]:
    """Earlier questions, plus the courses last shown when this one names none."""
    context = request.context
    if context is None or extract_course_ids(request.message):
        return request.history
    shown = context.focus or context.courses[:4]
    return [*request.history, " and ".join(shown)] if shown else request.history


def _context_of(plan: ToolPlan, results: DispatchedResults) -> ConversationContext:
    """What the tool pipeline showed, for the next question."""
    listed = None
    if results.course_list is not None:
        listed = results.course_list.courses
    elif results.recommendations is not None:
        listed = results.recommendations.recommendations
    if listed is not None:
        source = results.course_list
        selection = Selection(direction=plan.target_direction)
        if source is not None:
            selection = Selection(
                direction=source.direction,
                subject=source.subject,
                level=source.level // 100 if source.level else None,
                open_only=source.unlocked_only,
                requires=source.requires,
                order=source.order,
                limit=6,
            )
        ids = [item.course_id for item in listed]
        return ConversationContext(kind="list", courses=ids, selection=selection)
    if results.comparison is not None:
        ids = [item.course_id for item in results.comparison.courses]
        return ConversationContext(courses=ids)
    found = [key for key, value in results.course_profiles.items() if value]
    found += [key for key, value in results.prereq_checks.items() if value]
    if not found and results.search_result is not None:
        found = list(dict.fromkeys(doc.course_id for doc in results.search_result.docs))
    return ConversationContext(courses=found, focus=found if len(found) == 1 else [])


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
    answer = chat.answer or await build_answer(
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
        context=chat.context,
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
    if chat.answer is not None:
        yield _sse_event({"type": "content", "delta": chat.answer})
    else:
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
        "context": chat.context.model_dump(),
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
