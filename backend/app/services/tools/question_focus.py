"""What exactly does the question ask about a course?

"How many credits is ECE 408?" should be answered with "4 hours", not with
the whole catalog entry. The focus also marks facts we have no data for
(instructors, degree requirements, workload): saying so is the answer.
"""

from __future__ import annotations

import re


CREDITS = "credits"
DIFFICULTY = "difficulty"
OFFERED = "offered"
SAME_COURSE = "same_course"
# No data for these: never pass them to the LLM, it could only guess.
INSTRUCTOR = "instructor"
DEGREE_REQUIREMENT = "degree_requirement"
WORKLOAD = "workload"
SYLLABUS = "syllabus"
NOT_IN_DATA = frozenset({INSTRUCTOR, DEGREE_REQUIREMENT, WORKLOAD, SYLLABUS})

GREETING = "greeting"
THANKS = "thanks"
CAPABILITIES = "capabilities"
NOT_ENGLISH = "not_english"
UNCLEAR_COURSE = "unclear_course"


def _pattern(text: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:{text})\b", re.IGNORECASE)


_DIFFICULTY = _pattern(
    r"gpas?|grades?|grading|hard|harder|hardest|difficult|difficulty|easy|easier|easiest|tough|tougher"
)
# In order: the first match wins.
COURSE_FOCUS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (INSTRUCTOR, _pattern(
        r"who (?:teaches|taught|is teaching)|instructors?|professors?|profs?|"
        r"who should i take|which section"
    )),
    (WORKLOAD, _pattern(
        r"workload|time commitment|(?:hours|time) (?:per|a|each) week|time[- ]consuming|"
        r"how much (?:work|time)"
    )),
    (SYLLABUS, _pattern(
        r"exams?|midterms?|finals?|homeworks?|textbooks?|attendance|syllabus|curved?|"
        r"(?:is|are) \w+ \d+ graded|how is it graded|grading (?:policy|scheme|breakdown)|labs due"
    )),
    (DEGREE_REQUIREMENT, _pattern(
        r"counts? (?:as|toward|towards|for)|tech(?:nical)? electives?|gen[- ]?eds?|"
        r"fulfills?|satisf(?:y|ies)|degree requirements?|required for (?:my|the|a) (?:major|degree|minor)"
    )),
    (OFFERED, _pattern(
        r"offered|when is|when can i take|wait-?list|seats?|(?:which|what) (?:semesters?|terms?)|"
        r"(?:in|this|next|every) (?:the )?(?:fall|spring|summer|semester)"
    )),
    (CREDITS, _pattern(r"credits?|credit hours?|how many hours")),
    (DIFFICULTY, _DIFFICULTY),
)
COMPARISON_FOCUS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (SAME_COURSE, _pattern(r"(?:the )?same|identical|equivalent|cross[- ]?listed")),
    (DIFFICULTY, _DIFFICULTY),
)

_SMALL_TALK: tuple[tuple[str, re.Pattern[str]], ...] = (
    (GREETING, re.compile(r"\s*(?:hi|hello|hey|yo|good (?:morning|afternoon|evening))(?: there)?[\s!.,?]*", re.I)),
    (THANKS, re.compile(r"\s*(?:ok(?:ay)?,?\s*)?(?:thanks?|thank you|thx|ty|great|cool|got it)(?: (?:so much|a lot|very much|you))?[\s!.,]*", re.I)),
    (CAPABILITIES, re.compile(
        r"\s*(?:help|(?:what|how) (?:can|do|could) (?:you|this|it|i) (?:do|help|work|use (?:this|it)|ask(?: you)?)"
        r"(?: (?:me|with|for me|here))*|(?:who|what) are you|what is this(?: (?:site|app|website))?)[\s!.?]*", re.I)),
)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def find_focus(query: str, table: tuple[tuple[str, re.Pattern[str]], ...]) -> str | None:
    return next((focus for focus, pattern in table if pattern.search(query)), None)


def small_talk(query: str) -> str | None:
    """Messages that need no course data. The whole message must match."""
    if _CJK.search(query):
        return NOT_ENGLISH
    return next((kind for kind, pattern in _SMALL_TALK if pattern.fullmatch(query)), None)
