"""The whole catalog in memory, with parsed prerequisites and grades by term.

366 courses fit easily, and questions such as "what needs CS 225?" or "plan
two semesters" need every course at once. The result is cached per database
and corpus version, so a request normally does one small query.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any
from weakref import WeakKeyDictionary

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import CorpusState, Course, GPAStat
from app.services.tools.cross_listing import cross_listed_ids
from app.services.tools.prereq_parser import PrereqClause, parse_prerequisites

# Shared numbers and projects are not classes one can simply pick.
_CATCH_ALL = re.compile(
    r"special topics|seminar|(?:individual|independent) study|thesis|orientation|honors|"
    r"senior (?:project|research)|master's project|team project|colloquium|teaching and leadership",
    re.IGNORECASE,
)
_NOT_FOR_MAJORS = re.compile(r"non-?engineer|non-tech$|non-majors|non-science|non-specialists", re.IGNORECASE)
_SCHOLARS = re.compile(r"james scholars?", re.IGNORECASE)
_MATH_HEAVY = re.compile(
    r"\b(?:linear algebra|probability|statistic\w*|calculus|mathematic\w*|optimization|proofs?|"
    r"numerical|stochastic)\b",
    re.IGNORECASE,
)
_MATH_SUBJECTS = ("MATH", "STAT", "ASRM", "PHYS")
_TERM_ORDER = {"wi": 0, "sp": 1, "su": 2, "fa": 3}


@dataclass(frozen=True)
class TermGrades:
    term: str
    gpa: float
    students: int


@dataclass(frozen=True)
class CourseFacts:
    course_id: str
    title: str
    description: str
    credit_hours: str | None
    prerequisite_text: str | None
    tags: tuple[str, ...]
    source_url: str | None
    aliases: tuple[str, ...]
    clauses: tuple[PrereqClause, ...]
    other_requirements: tuple[str, ...]
    terms: tuple[TermGrades, ...] = ()

    @property
    def department(self) -> str:
        return self.course_id.split()[0]

    @property
    def number(self) -> int:
        return int(self.course_id.split()[1])

    @cached_property
    def students(self) -> int:
        return sum(item.students for item in self.terms)

    @cached_property
    def gpa(self) -> float | None:
        if not self.terms:
            return None
        weights = [item.students or 1 for item in self.terms]
        total = sum(item.gpa * weight for item, weight in zip(self.terms, weights))
        return total / sum(weights)

    @property
    def gives_graduate_credit(self) -> bool:
        return self.number >= 500 or (
            "graduate hours" in re.sub(r"undergraduate hours", "", self.description)
            and "No graduate credit" not in self.description
        )

    @cached_property
    def regular_terms(self) -> tuple[TermGrades, ...]:
        """Spring and fall. Summer and winter classes are small and different."""
        return tuple(t for t in self.terms if t.term[-2:] in ("sp", "fa")) or self.terms

    @cached_property
    def is_ordinary(self) -> bool:
        """A class any ECE/CS student could choose."""
        text = f"{self.title} {self.description} {self.prerequisite_text or ''}"
        return not (
            _CATCH_ALL.search(self.title) or _NOT_FOR_MAJORS.search(self.title) or _NOT_FOR_MAJORS.search(text) or
            _SCHOLARS.search(text)
        )

    @cached_property
    def is_math_heavy(self) -> bool:
        needs = {item.split()[0] for clause in self.clauses for item in clause.course_ids()}
        text = f"{self.title} {self.description} {self.prerequisite_text or ''}"
        return bool(needs.intersection(_MATH_SUBJECTS) or _MATH_HEAVY.search(text))


def is_school_level(clause: PrereqClause) -> bool:
    """"Three years of high school mathematics or MATH 112" is met by default."""
    return clause.has_other_alternative and clause.course_ids() <= {"MATH 112", "MATH 115"}


@dataclass
class Catalog:
    courses: dict[str, CourseFacts] = field(default_factory=dict)

    def get(self, course_id: str) -> CourseFacts | None:
        return self.courses.get(course_id)

    def expand(self, course_ids: Iterable[str]) -> set[str]:
        """Add the cross-listed ids of every course."""
        ids = set(course_ids)
        for item in list(ids):
            if facts := self.get(item):
                ids.update(facts.aliases)
        return ids

    def implied(self, course_ids: Iterable[str]) -> set[str]:
        """Earlier courses a student must have taken to finish these ones.

        CS 225 requires CS 128, so its owner should not be sent back to it.
        Where the catalog gives a choice, the ECE/CS option is assumed. The
        answer says so.
        """
        found: set[str] = set()
        queue = list(course_ids)
        while queue:
            course = self.get(queue.pop())
            for clause in course.clauses if course else ():
                if clause.concurrent_ok or clause.has_other_alternative:
                    continue
                options = clause.course_ids()
                if options & found or options & self.expand(course_ids):
                    continue
                known = sorted(
                    (c for item in options if (c := self.get(item)) is not None), key=lambda c: -c.students
                )
                picked = known[0].course_id if known else sorted(options)[0] if len(options) == 1 else None
                if picked is not None:
                    found.add(picked)
                    queue.append(picked)
        return found - set(course_ids)

    def unmet(
        self, course: CourseFacts, done: set[str], alongside: Iterable[str] = ()
    ) -> list[PrereqClause]:
        """Clauses that ``done`` does not cover. ``alongside`` counts only
        where the catalog allows concurrent enrollment."""
        together = done | self.expand(alongside)
        return [
            clause
            for clause in course.clauses
            if not clause.expr.satisfied(together if clause.concurrent_ok else done)
            and not is_school_level(clause)
        ]

    def is_open(self, course: CourseFacts, done: set[str]) -> bool:
        return not self.unmet(course, done)

    def dependents(self, course_id: str) -> list[CourseFacts]:
        """Courses whose prerequisites name this one, largest first."""
        names = self.expand([course_id])
        found = [
            course
            for course in self.courses.values()
            if any(names & clause.course_ids() for clause in course.clauses)
            and course.course_id not in names
        ]
        return self.merge_cross_listed(sorted(found, key=lambda item: -item.students))

    def merge_cross_listed(self, courses: Iterable[CourseFacts]) -> list[CourseFacts]:
        seen: set[str] = set()
        kept = []
        for course in courses:
            if course.course_id not in seen:
                kept.append(course)
                seen.update([course.course_id, *course.aliases])
        return kept


_cache: WeakKeyDictionary[Any, tuple[str, Catalog]] = WeakKeyDictionary()


def load_catalog(session: Session) -> Catalog:
    state = session.get(CorpusState, 1)
    version = state.snapshot_sha256 if state is not None else None
    bind = session.get_bind() if hasattr(session, "get_bind") else None
    if version is None or bind is None:
        return _read(session)
    cached = _cache.get(bind)
    if cached is None or cached[0] != version:
        cached = _cache[bind] = (version, _read(session))
    return cached[1]


def _read(session: Session) -> Catalog:
    grades: dict[str, list[TermGrades]] = {}
    for row in session.scalars(select(GPAStat)).all():
        if row.average_gpa is not None and row.term:
            students = int((row.grade_distribution or {}).get("num_students") or 0)
            grades.setdefault(row.course_id, []).append(
                TermGrades(row.term, row.average_gpa, students)
            )
    catalog = Catalog()
    rows = session.scalars(select(Course).order_by(Course.course_id)).all()
    known = {row.course_id for row in rows}
    for row in rows:
        parsed = parse_prerequisites(row.prerequisites or "")
        catalog.courses[row.course_id] = CourseFacts(
            course_id=row.course_id,
            title=row.title,
            description=" ".join((row.description or "").split()),
            credit_hours=row.credit_hours,
            prerequisite_text=row.prerequisites,
            tags=tuple(row.career_tags or ()),
            source_url=row.source_url,
            aliases=tuple(
                item for item in cross_listed_ids(row.description)
                if item in known and item != row.course_id
            ),
            clauses=tuple(parsed.clauses),
            other_requirements=tuple(parsed.other_requirements),
            terms=tuple(sorted(grades.get(row.course_id, []), key=lambda item: _term_key(item.term))),
        )
    return catalog


def _term_key(term: str) -> tuple[str, int]:
    year, _, season = term.partition("-")
    return year, _TERM_ORDER.get(season, 9)
