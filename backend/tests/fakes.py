"""In-memory stand-ins shared by the tests that do not need PostgreSQL."""

from __future__ import annotations

import re
from typing import Any

from app.db.models import CorpusState, Course, GPAStat


_COURSE_ID = re.compile(r"[A-Z]{2,4} \d{3}")


def make_course(course_id: str, **overrides: Any) -> Course:
    department, number = course_id.split()
    fields: dict[str, Any] = {
        "course_id": course_id,
        "department": department,
        "course_number": number,
        "title": f"{course_id} title",
        "source_url": f"https://example.edu/{department}/{number}",
    }
    return Course(**{**fields, **overrides})


def make_gpa(course_id: str, average_gpa: float, students: int = 100, term: str = "2025-fa"):
    return GPAStat(
        course_id=course_id,
        term=term,
        average_gpa=average_gpa,
        grade_distribution={"num_students": students},
        source_url="https://example.edu/gpa",
    )


SAMPLE_COURSES = [
    make_course(
        "ECE 391",
        title="Computer Systems Engineering",
        description="Systems programming in C. Interrupts and scheduling.",
        prerequisites="ECE 220.",
        credit_hours="4 hours",
        career_tags=["systems", "ai_infra"],
    ),
    make_course(
        "ECE 408",
        title="Applied Parallel Programming",
        description="Parallel programming with GPUs. Same as CS 483.",
        prerequisites="ECE 220.",
        credit_hours="4 hours",
        career_tags=["ai_infra"],
    ),
    make_course(
        "CS 433",
        title="Computer System Organization",
        description="Computer hardware design.",
        prerequisites="CS 233.",
        career_tags=["computer_architecture"],
    ),
]


class _Rows(list):
    def all(self) -> list:
        return list(self)


class FakeCatalogSession:
    """Answers simple course/GPA lookups by the course ids bound in the query.

    It does not evaluate SQL. Tests that depend on real SQL semantics belong
    in ``test_postgres_integration.py``.
    """

    def __init__(
        self,
        courses: list[Course] | None = None,
        gpa: list[GPAStat] | None = None,
        state: CorpusState | None = None,
    ) -> None:
        self.courses = SAMPLE_COURSES if courses is None else courses
        self.gpa = gpa or []
        self.state = state
        self.closed = 0
        self.rolled_back = 0
        self.queries = 0

    def _select(self, statement: Any) -> _Rows:
        self.queries += 1
        entity = statement.column_descriptions[0]["entity"]
        rows = {Course: self.courses, GPAStat: self.gpa}.get(entity, [])
        wanted: set[str] = set()
        for value in statement.compile().params.values():
            for item in value if isinstance(value, (list, tuple, set)) else [value]:
                if isinstance(item, str) and _COURSE_ID.fullmatch(item):
                    wanted.add(item)
        return _Rows(row for row in rows if not wanted or row.course_id in wanted)

    def scalar(self, statement: Any) -> Any:
        return next(iter(self._select(statement)), None)

    def scalars(self, statement: Any) -> _Rows:
        return self._select(statement)

    def execute(self, statement: Any, params: Any = None) -> _Rows:
        self.queries += 1
        return _Rows()

    def get(self, _entity: Any, _key: Any) -> CorpusState | None:
        return self.state

    def rollback(self) -> None:
        self.rolled_back += 1

    def close(self) -> None:
        self.closed += 1
