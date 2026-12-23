"""Rule-based planner: question -> intent and an explicit list of tool calls.

Rules are used instead of an LLM planner because the four supported jobs are
narrow, a wrong route must be reproducible in a unit test, and routing should
keep working when the LLM is down.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from app.services.rag.normalize import extract_course_ids, find_course_mentions, normalize_course_id
from app.services.tools.course_mentions import CourseMentions, classify_course_mentions
from app.services.tools.directions import find_direction
from app.services.tools.list_tools import ORDER_ENROLLMENT, ORDER_GPA_HIGH, ORDER_GPA_LOW
from app.services.tools.question_focus import (
    COMPARISON_FOCUS,
    COURSE_FOCUS,
    DIFFICULTY,
    OFFERED,
    UNCLEAR_COURSE,
    find_focus,
    small_talk,
)
from app.services.tools.schemas import ToolCall, ToolPlan


PREREQ_PATTERN = re.compile(
    r"\b("
    r"prereq\w*|corequisites?|ready (?:for|to take)|eligible (?:for|to take)|"
    r"(?:can|could|may) i (?:take|enroll in|register for|skip)|am i ready|"
    r"classes must i complete before|before (?:taking|i take)|prior coursework|"
    r"what do i need (?:for|to take|before)"
    r")\b",
    re.IGNORECASE,
)
RECOMMEND_PATTERN = re.compile(
    r"\b(recommend(?:ation|ations|ed)?|suggest(?:ion|ions)?|good for|useful for|courses for|"
    r"classes for|what (?:should|can|could) i take|what(?:['’]?s| is)? (?:to take )?next|"
    r"(?:class|course) (?:should|can|could) i take|"
    r"how (?:do|can) i (?:become|get into|prepare for)|i want to (?:be|become|work)|"
    r"(?:which|what|best|good|easy|easiest)(?: [\w&-]+){0,4} (?:courses|classes|electives)\b)",
    re.IGNORECASE,
)
COMPARE_PATTERN = re.compile(
    r"\b(compare|vs|versus|difference between|same as)\b", re.IGNORECASE
)
_HIGH_GPA_PATTERN = re.compile(
    r"\b(?:easy|easier|easiest|(?:highest|high|best|good)(?: average)? (?:gpas?|grades?))\b",
    re.IGNORECASE,
)
_LOW_GPA_PATTERN = re.compile(
    r"\b(?:hardest|toughest|(?:lowest|low|worst)(?: average)? (?:gpas?|grades?))\b", re.IGNORECASE
)
# "Is ECE 210 a prereq for ECE 310?", "Do I need ECE 313 for CS 446?"
_IS_PREREQ_PATTERN = re.compile(
    r"\bis\b.*\b(?:prereq(?:uisite)?|required|needed|necessary)\b.*\b(?:for|to take)\b|"
    r"\b(?:do|will|would) i need\b.*\b(?:for|before|to take)\b|\bwithout\b",
    re.IGNORECASE,
)
_UNLOCKS_PATTERN = re.compile(
    r"\b(?:unlocks?|opens? up|leads? to|(?:have|has|need|needs|require|requires|list|lists)"
    r"\b.*\bas (?:a |an )?prereq(?:uisite)?s?|prereq(?:uisite)? (?:for|to)\s*\??$)",
    re.IGNORECASE,
)
_FIRST_COURSE_PATTERN = re.compile(
    r"\b(?:freshm[ae]n|first[- ]year|beginners?|start with|no (?:programming|coding) experience)\b",
    re.IGNORECASE,
)
LEVEL_PATTERN = re.compile(r"\b([1-5])(?:00|xx)(?:[- ]?levels?|s)\b", re.IGNORECASE)
_SUBJECT_PATTERN = re.compile(r"\b(ece|cs)\b", re.IGNORECASE)
# Words that point back to a course named in an earlier turn.
FOLLOW_UP_REFERENCE = re.compile(
    r"\b(its?|that (?:course|class|one)|this (?:course|class|one)|they|them|their|both|"
    r"those|these)\b",
    re.IGNORECASE,
)
# "Which one is easier?" asks about the last courses named, together.
_WHICH_ONE_PATTERN = re.compile(r"\bwhich (?:one|is|of (?:them|the two))\b", re.IGNORECASE)
_ONE_COURSE_REFERENCE = re.compile(
    r"\b(?:(?:about|for|take|taking|before|after) it|(?:that|this) (?:one|course|class)|"
    r"the (?:first|second|third|last|next) one)\b",
    re.IGNORECASE,
)
FOLLOW_UP_OPENER = re.compile(r"^\s*(?:and|ok(?:ay)?,?\s+and|what about|how about)\b", re.IGNORECASE)

DEFAULT_RECOMMEND_MAX_RESULTS = 5
MAX_COURSES_PER_QUESTION = 4

PLAN_COURSE_QA = "course_qa"
PLAN_COMPARISON = "comparison"
PLAN_RECOMMENDATION = "recommendation"
PLAN_PREREQ = "prereq_check"
PLAN_LIST = "course_list"
PLAN_SMALL_TALK = "small_talk"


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

    # "ECE 400-level" names a level, not the course ECE 400.
    mentions = classify_course_mentions(LEVEL_PATTERN.sub(" ", stripped))
    earlier = [classify_course_mentions(item) for item in history]
    course_ids = mentions.asked[:MAX_COURSES_PER_QUESTION]
    talk = small_talk(stripped)
    if talk and not course_ids and not mentions.completed:
        return ToolPlan(PLAN_SMALL_TALK, [], None, [], tool_calls=[], notes=[], focus=talk)
    completed = _merge_completed(
        completed_courses or [],
        *(item.completed for item in earlier),
        mentions.completed,
    )

    named = extract_course_ids(stripped)
    if len(named) == 1 and _UNLOCKS_PATTERN.search(stripped):
        return _plan_unlocked_by(named[0])
    if len(named) == 2 and _IS_PREREQ_PATTERN.search(stripped):
        return _plan_is_prerequisite(stripped, named)

    inherited_intent: str | None = None
    if not course_ids and _WHICH_ONE_PATTERN.search(stripped):
        course_ids = _last_two(earlier)
    if not course_ids and FOLLOW_UP_REFERENCE.search(stripped):
        course_ids = next((item.asked for item in reversed(earlier) if item.asked), [])
    elif course_ids and history and FOLLOW_UP_OPENER.search(stripped):
        # "What about CS 341?" repeats the previous kind of question.
        inherited_intent = plan_tools(history[-1]).intent

    intent = _choose_intent(stripped, course_ids, inherited_intent)
    if not course_ids and _asks_for_list(stripped, intent, completed):
        intent = PLAN_LIST
    if intent == PLAN_COURSE_QA and not course_ids:
        # "Has anyone taken ECE 391?" is about ECE 391, not the student's record.
        course_ids = mentions.completed[:MAX_COURSES_PER_QUESTION]
    if intent in (PLAN_COURSE_QA, PLAN_PREREQ) and not course_ids:
        if _ONE_COURSE_REFERENCE.search(stripped):
            return ToolPlan(
                PLAN_SMALL_TALK, [], None, [], tool_calls=[], notes=[], focus=UNCLEAR_COURSE
            )
    completed = [item for item in completed if item not in course_ids]
    plan = _PLANNERS[intent](stripped, course_ids, completed)
    if intent == PLAN_LIST and history and plan.target_direction is None:
        # "Which of those is the easiest?" stays within the last direction.
        direction = find_direction(history[-1]) if FOLLOW_UP_REFERENCE.search(stripped) else None
        if direction is not None:
            plan.tool_calls[0].arguments["direction"] = direction
            plan = replace(plan, target_direction=direction)
    return plan


def _last_two(earlier: Sequence[CourseMentions]) -> list[str]:
    """The two courses asked about most recently, or nothing if there is one."""
    recent = list(dict.fromkeys(item for turn in reversed(earlier) for item in turn.asked))[:2]
    return recent[::-1] if len(recent) == 2 else []


def _asks_for_list(query: str, intent: str, completed: list[str]) -> bool:
    if _HIGH_GPA_PATTERN.search(query) or _LOW_GPA_PATTERN.search(query):
        return True
    if LEVEL_PATTERN.search(query) or _FIRST_COURSE_PATTERN.search(query):
        return True
    # "What can I take next?" needs either a direction or a record to go on.
    return intent == PLAN_RECOMMENDATION and find_direction(query) is None and bool(completed)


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


def _plan_is_prerequisite(query: str, named: list[str]) -> ToolPlan:
    """"Is A needed for B?" names A first; "for B, do I need A?" and
    "can I take B without A?" name it last."""
    target_first = re.match(r"\s*(?:for|before|to take)\b", query, re.I) or "without" in query.lower()
    target, asked = named if target_first else reversed(named)
    arguments = {"target_course": target, "completed_courses": []}
    return ToolPlan(
        intent=PLAN_PREREQ,
        course_ids=[target],
        target_direction=None,
        completed_courses=[],
        tool_calls=[ToolCall(tool_name="check_prerequisites", arguments=arguments)],
        notes=[],
        asked_prerequisite=asked,
    )


def _plan_unlocked_by(course_id: str) -> ToolPlan:
    arguments = {"order": ORDER_ENROLLMENT, "requires": course_id, "max_results": 8}
    return ToolPlan(
        intent=PLAN_LIST,
        course_ids=[],
        target_direction=None,
        completed_courses=[],
        tool_calls=[ToolCall(tool_name="list_courses", arguments=arguments)],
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
        # "What classes teach Verilog?" names a topic instead: search for it.
        search = [
            ToolCall(
                tool_name="search_course_docs", arguments=_search_arguments(query, course_ids)
            )
        ]
    else:
        search = []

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
            *search,
        ],
        notes=notes,
    )


def _plan_course_list(query: str, course_ids: list[str], completed: list[str]) -> ToolPlan:
    level = LEVEL_PATTERN.search(query)
    subject = _SUBJECT_PATTERN.search(_without_course_ids(LEVEL_PATTERN.sub(" ", query)))
    direction = find_direction(query)
    if _HIGH_GPA_PATTERN.search(query):
        order = ORDER_GPA_HIGH
    elif _LOW_GPA_PATTERN.search(query):
        order = ORDER_GPA_LOW
    else:
        order = ORDER_ENROLLMENT
    wanted_level = int(level.group(1)) * 100 if level else None
    if wanted_level is None and _FIRST_COURSE_PATTERN.search(query):
        wanted_level = 100
    arguments = {
        "order": order,
        "subject": subject.group(1).upper() if subject else None,
        "level": wanted_level,
        "direction": direction,
        "completed_courses": completed,
        # With a record, "something easy" means something they can take now.
        "unlocked_only": bool(completed) and order != ORDER_GPA_LOW and wanted_level is None,
    }
    return ToolPlan(
        intent=PLAN_LIST,
        course_ids=[],
        target_direction=direction,
        completed_courses=completed,
        tool_calls=[ToolCall(tool_name="list_courses", arguments=arguments)],
        notes=[],
    )


def _without_course_ids(query: str) -> str:
    """Drop "CS" in "I finished CS 124": it is not a wish for CS courses."""
    for start, end, _ in reversed(find_course_mentions(query)):
        query = f"{query[:start]} {query[end:]}"
    return query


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
        focus=find_focus(query, COMPARISON_FOCUS),
    )


def _plan_course_qa(
    query: str,
    course_ids: list[str],
    completed: list[str],
    extra_notes: list[str] | None = None,
) -> ToolPlan:
    tool_calls = _per_course_calls("get_course_profile", course_ids)
    focus = find_focus(query, COURSE_FOCUS) if course_ids else None
    # Students want the GPA in any overview. For "when is it offered", the terms
    # with grade records are the best evidence.
    if focus in (None, DIFFICULTY, OFFERED):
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
        focus=focus,
    )


_PLANNERS: dict[str, Callable[[str, list[str], list[str]], ToolPlan]] = {
    PLAN_PREREQ: _plan_prereq_check,
    PLAN_RECOMMENDATION: _plan_recommendation,
    PLAN_COMPARISON: _plan_comparison,
    PLAN_COURSE_QA: _plan_course_qa,
    PLAN_LIST: _plan_course_list,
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
