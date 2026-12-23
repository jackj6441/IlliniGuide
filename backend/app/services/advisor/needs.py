"""Does a course need another course, or a subject such as linear algebra?"""

from __future__ import annotations

import re

from app.services.advisor.catalog import Catalog, CourseFacts
from app.services.tools.prereq_parser import PrereqClause

_SUBJECTS: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("linear algebra", r"linear algebra|lin ?alg", frozenset({"MATH 225", "MATH 227", "MATH 257", "MATH 415", "MATH 416", "MATH 418", "ASRM 406", "BIOE 210"})),
    ("probability", r"probability|stat(?:s|istics)?(?: class| course)?", frozenset({"STAT 100", "STAT 200", "STAT 212", "STAT 400", "STAT 410", "STAT 361", "CS 361", "ECE 313", "MATH 461", "MATH 463", "MATH 362", "IE 300", "BIOE 310"})),
    ("differential equations", r"diff(?:erential)?\s?eq(?:uation)?s?", frozenset({"MATH 284", "MATH 285", "MATH 286", "MATH 441"})),
    ("calculus III", r"calc(?:ulus)?\s?(?:3|iii)|multivariable", frozenset({"MATH 241", "MATH 242"})),
    ("calculus", r"calc(?:ulus)?(?: (?:1|2|i|ii))?", frozenset({"MATH 220", "MATH 221", "MATH 231", "MATH 234", "MATH 241", "MATH 285", "MATH 286"})),
    ("discrete math", r"discrete(?: math\w*| structures)?", frozenset({"CS 173", "MATH 213", "MATH 314", "MATH 347"})),
    ("programming", r"cod(?:e|ing)|programming|cs background", frozenset({"CS 101", "CS 105", "CS 107", "CS 124", "CS 125", "CS 128", "CS 225", "CS 277", "ECE 220"})),
    ("circuits", r"circuits?", frozenset({"ECE 110", "ECE 205", "ECE 210", "ECE 342"})),
    ("signals", r"signals?(?: and systems)?", frozenset({"ECE 210", "ECE 310"})),
)


def subject_in(text: str) -> tuple[str, frozenset[str]] | None:
    """The subject a question names, with the courses that teach it."""
    for name, pattern, ids in _SUBJECTS:
        if re.search(rf"\b(?:{pattern})\b", text, re.IGNORECASE):
            return name, ids
    for name, prefix in (("physics", "PHYS"), ("math", "MATH")):
        if re.search(rf"\b{name}(?:ematics|s)?\b", text, re.IGNORECASE):
            return name, frozenset({prefix})
    return None


def clauses_with(course: CourseFacts, ids: frozenset[str] | set[str]) -> list[PrereqClause]:
    """Clauses that name one of ``ids``; a bare prefix such as MATH matches all."""
    prefixes = {item for item in ids if " " not in item}
    return [
        clause for clause in course.clauses
        if any(item in ids or item.split()[0] in prefixes for item in clause.course_ids())
    ]


def is_strict(clause: PrereqClause, ids: set[str]) -> bool:
    """Whether the clause cannot be met without one of ``ids``."""
    return not clause.has_other_alternative and not clause.expr.satisfied(clause.course_ids() - ids)


def earlier_need(catalog: Catalog, course: CourseFacts, ids: frozenset[str] | set[str]) -> str | None:
    """A listed prerequisite that itself needs one of ``ids``."""
    for clause in course.clauses:
        known = [c for item in sorted(clause.course_ids()) if (c := catalog.get(item))]
        if known and len(known) == len(clause.course_ids()) and all(clauses_with(c, ids) for c in known):
            return max(known, key=lambda c: c.students).course_id
    return None


def recommended(course: CourseFacts) -> str:
    """The catalog's own "Recommended: ..." note, if there is one."""
    text = f"{course.prerequisite_text or ''} {course.description}"
    match = re.search(r"[^.]*\brecommended\b[^.]*\.?", text, re.IGNORECASE)
    return match.group().strip() if match else ""
