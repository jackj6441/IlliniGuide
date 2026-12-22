from collections.abc import Iterable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import GPAStat
from app.services.rag.normalize import normalize_course_id
from app.services.tools.schemas import GPAStats, InstructorGPAStat


# "2026-sp" sorts before "2026-fa" chronologically but not alphabetically.
_TERM_ORDER = {"wi": 0, "sp": 1, "su": 2, "fa": 3}


def get_gpa_stats(
    session: Session,
    course_id: str,
    instructor_name: str | None = None,
) -> GPAStats | None:
    normalized_course_id = normalize_course_id(course_id)
    statement = select(GPAStat).where(GPAStat.course_id == normalized_course_id)

    if instructor_name is not None and instructor_name.strip():
        normalized_instructor = instructor_name.strip().lower()
        statement = statement.where(
            func.lower(GPAStat.instructor_name).contains(normalized_instructor)
        )

    rows = list(session.scalars(statement).all())
    if not rows:
        return None

    terms = sorted((row.term for row in rows if row.term), key=_term_sort_key)
    counts = [_student_count(row) for row in rows]
    return GPAStats(
        course_id=normalized_course_id,
        average_gpa=weighted_average_gpa(rows),
        instructor_stats=[
            InstructorGPAStat(
                instructor_name=row.instructor_name,
                term=row.term,
                average_gpa=row.average_gpa,
                grade_distribution=row.grade_distribution,
                source_url=row.source_url,
            )
            for row in rows
        ],
        student_count=int(sum(c for c in counts if c)) or None,
        first_term=terms[0] if terms else None,
        last_term=terms[-1] if terms else None,
        source_url=next((row.source_url for row in rows if row.source_url), None),
    )


def get_average_gpas(session: Session, course_ids: Iterable[str]) -> dict[str, float]:
    """Average GPA per course; courses without grade data are left out."""
    summaries = get_grade_summaries(session, course_ids)
    return {course_id: average for course_id, (average, _) in summaries.items()}


def get_grade_summaries(
    session: Session, course_ids: Iterable[str]
) -> dict[str, tuple[float, int]]:
    """``(average GPA, students)`` for many courses in one query (no N+1)."""
    wanted = list(course_ids)
    if not wanted:
        return {}
    by_course: dict[str, list[GPAStat]] = {}
    for row in session.scalars(select(GPAStat).where(GPAStat.course_id.in_(wanted))).all():
        by_course.setdefault(row.course_id, []).append(row)
    summaries = {}
    for course_id, rows in by_course.items():
        average = weighted_average_gpa(rows)
        if average is not None:
            summaries[course_id] = (average, int(sum(_student_count(row) or 0 for row in rows)))
    return summaries


def weighted_average_gpa(rows: Iterable[GPAStat]) -> float | None:
    """Mean GPA weighted by students, so a 30-seat term cannot outvote a
    900-seat one. Rows without a head count weigh as one student."""
    total = weight_sum = 0.0
    for row in rows:
        if row.average_gpa is None:
            continue
        weight = _student_count(row) or 1.0
        total += row.average_gpa * weight
        weight_sum += weight
    return round(total / weight_sum, 4) if weight_sum else None


def _student_count(row: GPAStat) -> float | None:
    distribution = getattr(row, "grade_distribution", None) or {}
    value = distribution.get("num_students")
    return float(value) if value else None


def _term_sort_key(term: str) -> tuple[str, int]:
    year, _, season = term.partition("-")
    return year, _TERM_ORDER.get(season, 9)
