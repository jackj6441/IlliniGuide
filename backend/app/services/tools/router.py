"""Rule-based planner: question -> intent and an explicit list of tool calls.

Rules are used instead of an LLM planner because the four supported jobs are
narrow, a wrong route must be reproducible in a unit test, and routing should
keep working when the LLM is down.
"""

import re
from collections.abc import Callable, Sequence
from typing import Any

from app.services.rag.normalize import normalize_course_id
from app.services.tools.course_mentions import classify_course_mentions
from app.services.tools.directions import find_direction
from app.services.tools.schemas import ToolCall, ToolPlan


PREREQ_PATTERN = re.compile(
    r"\b("
    r"prereqs?|prerequisites?|corequisites?|ready (?:for|to take)|eligible (?:for|to take)|"
    r"(?:can|could|may) i (?:take|enroll in|register for|skip)|am i ready|"
    r"classes must i complete before|before (?:taking|i take)|prior coursework|"
    r"what do i need (?:for|to take)"
    r")\b",
    re.IGNORECASE,
)
RECOMMEND_PATTERN = re.compile(
    r"\b(recommend(?:ation|ations|ed)?|suggest(?:ion|ions)?|good for|useful for|courses for|"
    r"classes for|what (?:should|can|could) i take|what (?:to take )?next|"
    r"(?:which|what|best|good|easy|easiest)(?: [\w&-]+){0,4} (?:courses|classes|electives)\b)",
    re.IGNORECASE,
)
COMPARE_PATTERN = re.compile(
    r"\b(compare|vs|versus|difference between)\b", re.IGNORECASE
)
GPA_PATTERN = re.compile(
    r"\b(gpas?|grades?|grading|hard|harder|hardest|difficult|difficulty|easy|easier|easiest)\b",
    re.IGNORECASE,
)
# Words that point back to a course named in an earlier turn.
FOLLOW_UP_REFERENCE = re.compile(
    r"\b(its?|that (?:course|class|one)|this (?:course|class|one)|they|them|their|both|"
    r"those|these)\b",
    re.IGNORECASE,
)
FOLLOW_UP_OPENER = re.compile(r"^\s*(?:and|ok(?:ay)?,?\s+and|what about|how about)\b", re.IGNORECASE)

DEFAULT_RECOMMEND_MAX_RESULTS = 5
MAX_COURSES_PER_QUESTION = 4

PLAN_COURSE_QA = "course_qa"
PLAN_COMPARISON = "comparison"
PLAN_RECOMMENDATION = "recommendation"
PLAN_PREREQ = "prereq_check"


def plan_tools(
    query: str,
    completed_courses: Sequence[str] | None = None,
    history: Sequence[str] = (),
) -> ToolPlan:
    """Plan one question.

    ``completed_courses`` is the student's saved list. ``history`` holds their
    earlier questions, oldest first; it only resolves references ("its") and
    remembers courses they said they had taken.
    """
    stripped = query.strip()
    if not stripped:
        raise ValueError("query must be a non-empty string")

    mentions = classify_course_mentions(stripped)
    earlier = [classify_course_mentions(item) for item in history]
    course_ids = mentions.asked[:MAX_COURSES_PER_QUESTION]
    completed = _merge_completed(
        completed_courses or [],
        *(item.completed for item in earlier),
        mentions.completed,
    )

    inherited_intent: str | None = None
    if not course_ids and FOLLOW_UP_REFERENCE.search(stripped):
        course_ids = next((item.asked for item in reversed(earlier) if item.asked), [])
    elif course_ids and history and FOLLOW_UP_OPENER.search(stripped):
        # "What about CS 341?" repeats the previous kind of question.
        inherited_intent = plan_tools(history[-1]).intent

    intent = _choose_intent(stripped, course_ids, inherited_intent)
    if intent == PLAN_COURSE_QA and not course_ids:
        # "Has anyone taken ECE 391?" is about ECE 391, not the student's record.
        course_ids = mentions.completed[:MAX_COURSES_PER_QUESTION]
    completed = [item for item in completed if item not in course_ids]
    return _PLANNERS[intent](stripped, course_ids, completed)


def _merge_completed(*groups: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(normalize_course_id(item) for group in groups for item in group))


def _choose_intent(query: str, course_ids: list[str], inherited: str | None) -> str:
    asks_prereq = bool(PREREQ_PATTERN.search(query))
    asks_recommendation = bool(RECOMMEND_PATTERN.search(query))
    if asks_prereq and (course_ids or not asks_recommendation):
        return PLAN_PREREQ
    if asks_recommendation and not (
        len(course_ids) >= 2 and COMPARE_PATTERN.search(query)
    ):
        return PLAN_RECOMMENDATION
    if len(course_ids) >= 2 or COMPARE_PATTERN.search(query):
        return PLAN_COMPARISON
    return inherited or PLAN_COURSE_QA


def _plan_prereq_check(
    query: str, course_ids: list[str], completed: list[str]
) -> ToolPlan:
    if not course_ids:
        return _plan_course_qa(
            query,
            course_ids,
            completed,
            extra_notes=[
                "Prerequisite check requires a target course id in the query.",
            ],
        )

    # "Am I ready for A, or should I compare it with B?" asks about A.
    targets = course_ids[:1] if COMPARE_PATTERN.search(query) else course_ids
    return ToolPlan(
        intent=PLAN_PREREQ,
        course_ids=targets,
        target_direction=None,
        completed_courses=completed,
        tool_calls=[
            ToolCall(
                tool_name="check_prerequisites",
                arguments={"target_course": target, "completed_courses": completed},
            )
            for target in targets
        ],
        notes=[],
    )


def _plan_recommendation(
    query: str, course_ids: list[str], completed: list[str]
) -> ToolPlan:
    direction = find_direction(query)
    notes: list[str] = []
    if direction is None:
        notes.append(
            "No target direction detected; ask the user which direction they want."
        )

    return ToolPlan(
        intent=PLAN_RECOMMENDATION,
        course_ids=course_ids,
        target_direction=direction,
        completed_courses=completed,
        tool_calls=[
            ToolCall(
                tool_name="recommend_courses",
                arguments={
                    "target_direction": direction,
                    "completed_courses": completed,
                    "max_results": DEFAULT_RECOMMEND_MAX_RESULTS,
                },
            ),
        ],
        notes=notes,
    )


def _plan_comparison(
    query: str, course_ids: list[str], completed: list[str]
) -> ToolPlan:
    if len(course_ids) < 2:
        return _plan_course_qa(
            query,
            course_ids,
            completed,
            extra_notes=[
                "Comparison needs at least two course ids; falling back to a single-course lookup.",
            ],
        )

    direction = find_direction(query)
    tool_calls = _per_course_calls("get_course_profile", course_ids)
    tool_calls += _per_course_calls("get_gpa_stats", course_ids)
    tool_calls.append(
        ToolCall(
            tool_name="compare_courses",
            arguments={
                "course_ids": course_ids,
                "dimension": direction,
                "completed_courses": completed,
            },
        )
    )
    return ToolPlan(
        intent=PLAN_COMPARISON,
        course_ids=course_ids,
        target_direction=direction,
        completed_courses=completed,
        tool_calls=tool_calls,
        notes=[],
    )


def _plan_course_qa(
    query: str,
    course_ids: list[str],
    completed: list[str],
    extra_notes: list[str] | None = None,
) -> ToolPlan:
    tool_calls = _per_course_calls("get_course_profile", course_ids)
    if GPA_PATTERN.search(query):
        tool_calls += _per_course_calls("get_gpa_stats", course_ids)
    tool_calls.append(
        ToolCall(
            tool_name="search_course_docs",
            arguments=_search_arguments(query, course_ids),
        )
    )
    return ToolPlan(
        intent=PLAN_COURSE_QA,
        course_ids=course_ids,
        target_direction=None,
        completed_courses=completed,
        tool_calls=tool_calls,
        notes=list(extra_notes or []),
    )


_PLANNERS: dict[str, Callable[[str, list[str], list[str]], ToolPlan]] = {
    PLAN_PREREQ: _plan_prereq_check,
    PLAN_RECOMMENDATION: _plan_recommendation,
    PLAN_COMPARISON: _plan_comparison,
    PLAN_COURSE_QA: _plan_course_qa,
}


def _per_course_calls(tool_name: str, course_ids: list[str]) -> list[ToolCall]:
    return [
        ToolCall(tool_name=tool_name, arguments={"course_id": course_id})
        for course_id in course_ids
    ]


def _search_arguments(query: str, course_ids: list[str]) -> dict[str, Any]:
    args: dict[str, Any] = {"query": query, "top_k": 5}
    if course_ids:
        args["course_ids"] = course_ids
    return args
