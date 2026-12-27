"""Small sentence builders shared by the answer modules."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from app.services.advisor.catalog import Catalog, CourseFacts, is_school_level
from app.services.advisor.context import ConversationContext
from app.services.tools.prereq_parser import PrereqClause

GPA_NOTE = "GPA is only a rough sign of difficulty."
SEASONS = {"sp": "Spring", "su": "Summer", "fa": "Fall", "wi": "Winter"}
MAX_SUMMARY = 200


@dataclass
class Reply:
    """A finished answer. ``courses`` become its citations."""

    kind: str
    text: str
    courses: list[str] = field(default_factory=list)
    context: ConversationContext = field(default_factory=ConversationContext)
    # Set when the answer is a prerequisite verdict, for traces and evaluation.
    readiness: str | None = None

    @property
    def intent(self) -> str:
        """The router's name for this kind, so traces and metrics stay comparable."""
        return _INTENTS.get(self.kind, "course_qa")


_INTENTS = {
    "eligibility": "prereq_check", "same_semester": "prereq_check", "background": "prereq_check",
    "prerequisites": "prereq_check", "requires": "prereq_check",
    "choose_course": "comparison", "difference": "comparison", "course_search": "recommendation", "pick_course": "recommendation",
    "plan": "recommendation", "start": "recommendation", "path": "recommendation",
}


def about_courses(kind: str, text: str, courses: Sequence[str], focus: Sequence[str] | None = None) -> Reply:
    ids = list(dict.fromkeys(courses))
    chosen = list(focus) if focus is not None else (ids if len(ids) == 1 else [])
    return Reply(kind, text, ids, ConversationContext(courses=ids[:24], focus=chosen[:4]))


def term_name(term: str) -> str:
    year, _, season = term.partition("-")
    return f"{SEASONS.get(season, season)} {year}"


def named(course: CourseFacts) -> str:
    ids = " / ".join([course.course_id, *course.aliases])
    return f"**{ids}: {course.title}**"


def gpa(course: CourseFacts | None) -> str:
    return f"{course.gpa:.2f}" if course is not None and course.gpa is not None else "no data"


LETTERS = {"A": 4.0, "A-": 3.67, "B+": 3.33, "B": 3.0, "B-": 2.67, "C+": 2.33, "C": 2.0}


def letter(value: float) -> str:
    """3.46 is "between B+ and A-": said here, because a small model places it wrongly."""
    for name, points in LETTERS.items():
        if abs(value - points) < 0.005:
            return f"exactly {name}"
    above = [name for name, points in LETTERS.items() if points > value]
    below = [name for name, points in LETTERS.items() if points < value]
    if not above:
        return "above A"
    return f"between {below[0]} and {above[-1]}" if below else f"below {above[-1]}"


def gpa_fact(course: CourseFacts) -> str:
    if course.gpa is None:
        return "no published GPA"
    return f"average GPA {course.gpa:.2f}"


def listing(items: Iterable[str], word: str = "and") -> str:
    parts = list(items)
    if len(parts) <= 1:
        return "".join(parts)
    comma = "," if len(parts) > 2 else ""
    return f"{', '.join(parts[:-1])}{comma} {word} {parts[-1]}"


def bold(ids: Iterable[str], word: str = "and") -> str:
    return listing([f"**{item}**" for item in ids], word)


def summary(course: CourseFacts) -> str:
    head, dot, _ = course.description.partition(". ")
    if len(head) > MAX_SUMMARY:
        return head[:MAX_SUMMARY].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return head + ("." if dot and not head.endswith(".") else "")


def requirements(clauses: Iterable[PrereqClause]) -> str:
    """"ECE 110 and (MATH 285 or MATH 286, same semester is fine)"."""
    items = list(clauses)
    parts = []
    for clause in items:
        text = _short(clause)
        if is_school_level(clause):
            parts.append(f"{text} or enough high-school math")
            continue
        notes = [", or another option the catalog lists"] if clause.has_other_alternative else []
        if clause.concurrent_ok:
            notes.append(", same semester is fine")
        grouped = len(items) > 1 and (" or " in text or " such as " in text or notes)
        parts.append(f"({text}{''.join(notes)})" if grouped else f"{text}{''.join(notes)}")
    return " and ".join(parts)


# The usual course for a topic, to name instead of a long list.
MATH_TOPICS = {"linear algebra": "MATH 257", "discrete math": "CS 173"}


def math_topic(clause: PrereqClause) -> str | None:
    """What a long list of accepted math courses has in common."""
    ids = clause.course_ids()
    if len(ids) < 4:
        return None
    if {"MATH 257", "MATH 415"} <= ids:
        return "linear algebra"
    if {"CS 173", "MATH 213"} <= ids:
        return "discrete math"
    return "probability" if "STAT 400" in ids else None


def _short(clause: PrereqClause) -> str:
    topic = math_topic(clause)
    if topic is None:
        return str(clause.expr)
    if topic == "probability":
        return "probability such as CS 361 or ECE 313" if "ECE 313" in clause.course_ids() else "probability such as STAT 400"
    return f"{topic} such as {MATH_TOPICS[topic]}"


def restrictions(course: CourseFacts) -> str:
    """Conditions that are not courses, such as "Restricted to ECE majors"."""
    return "; ".join(item.rstrip(".") for item in course.other_requirements)


def readiness(catalog: Catalog, course: CourseFacts, done: set[str]) -> str:
    """One clause about whether the student can take it."""
    if not course.clauses:
        other = restrictions(course)
        return f"no required courses, but: {other}" if other else "no prerequisites listed"
    missing = catalog.unmet(course, done)
    if not done:
        return f"needs {requirements(course.clauses)}"
    if missing:
        return f"you still need {requirements(missing)}"
    if "graduate students only" in restrictions(course).lower():
        return "you have the listed courses, but it is for graduate students only"
    standing = re.search(r"Restricted to [^.;]*", restrictions(course), re.I)
    if standing:
        return f"you have the listed prerequisites, but it is {standing.group()[0].lower()}{standing.group()[1:].strip()}"
    return "you have the listed prerequisites"


def fact_line(catalog: Catalog, course: CourseFacts, done: set[str]) -> str:
    return f"- {named(course)}: {gpa_fact(course)}; {readiness(catalog, course, done)}."
