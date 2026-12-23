"""Filter and order the whole catalog: "easiest 400-level ECE classes",
"I finished CS 124, CS 128 and CS 173, what can I take next?".

These questions need every course, so top-k retrieval cannot answer them.
"""

from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Course
from app.services.rag.normalize import extract_course_ids, normalize_course_id
from app.services.tools.cross_listing import cross_listed_ids, expand_cross_listed
from app.services.tools.gpa_tools import get_grade_summaries
from app.services.tools.prereq_tools import LIKELY_READY, evaluate_prerequisites
from app.services.tools.recommend_tools import direction_match_score
from app.services.tools.schemas import CourseList, ListedCourse


ORDER_GPA_HIGH = "gpa_high"
ORDER_GPA_LOW = "gpa_low"
ORDER_ENROLLMENT = "enrollment"

# An average over a few small seminars says little about a course.
MIN_STUDENTS_FOR_GPA_ORDER = 100
_FIRST_GRADUATE_LEVEL = 5
# Not a class one can simply choose: shared numbers, projects, orientation.
_CATCH_ALL_TITLE = re.compile(
    r"special topics|seminar|(?:individual|independent) study|thesis|orientation|honors", re.I
)


def list_courses(
    session: Session,
    *,
    order: str,
    subject: str | None = None,
    level: int | None = None,
    direction: str | None = None,
    completed_courses: list[str] | None = None,
    unlocked_only: bool = False,
    requires: str | None = None,
    max_results: int = 6,
) -> CourseList:
    """Courses that match every given filter, best first.

    ``unlocked_only`` keeps courses that have prerequisites and whose
    prerequisites the completed courses cover. Without a ``level``, graduate
    courses are left out. ``requires`` keeps courses whose prerequisites name
    that course, alone or as an option.
    """
    completed = [normalize_course_id(item) for item in completed_courses or []]
    done = expand_cross_listed(session, completed)
    courses = session.scalars(select(Course).order_by(Course.course_id)).all()

    matches = [
        course
        for course in courses
        if course.course_id not in done
        and not _CATCH_ALL_TITLE.search(course.title)
        and (subject is None or course.department == subject)
        and _level_matches(course.course_number, level)
        and (direction is None or direction_match_score(course.career_tags or [], direction) > 0)
        and (requires is None or requires in extract_course_ids(course.prerequisites or ""))
        and (not unlocked_only or _is_unlocked(course, completed, done))
    ]
    grades = get_grade_summaries(session, [course.course_id for course in matches])

    listed = []
    for course in matches:
        average, students = grades.get(course.course_id, (None, 0))
        if order != ORDER_ENROLLMENT and (
            average is None or students < MIN_STUDENTS_FOR_GPA_ORDER
        ):
            continue
        listed.append(
            ListedCourse(
                course_id=course.course_id,
                title=course.title,
                average_gpa=average,
                student_count=students,
                description=course.description,
                source_url=course.source_url,
                also_listed_as=cross_listed_ids(course.description),
            )
        )
    listed.sort(key=lambda item: _sort_key(item, order))
    return CourseList(
        order=order,
        subject=subject,
        level=level,
        direction=direction,
        completed_courses=completed,
        unlocked_only=unlocked_only,
        courses=_merge_cross_listed(listed)[:max_results],
        requires=requires,
    )


def _level_matches(course_number: str, level: int | None) -> bool:
    first_digit = int(course_number[0])
    return first_digit < _FIRST_GRADUATE_LEVEL if level is None else first_digit == level // 100


def _is_unlocked(course: Course, completed: list[str], done: set[str]) -> bool:
    check = evaluate_prerequisites(
        course.course_id, course.prerequisites, completed, equivalent_ids=done
    )
    return bool(check.requirements) and check.readiness == LIKELY_READY


def _sort_key(item: ListedCourse, order: str) -> tuple[float, str]:
    if order == ORDER_ENROLLMENT:
        return -item.student_count, item.course_id
    gpa = item.average_gpa or 0.0
    return (-gpa if order == ORDER_GPA_HIGH else gpa), item.course_id


def _merge_cross_listed(items: list[ListedCourse]) -> list[ListedCourse]:
    """Keep one entry per class; the ids it hides are in ``also_listed_as``."""
    seen: set[str] = set()
    kept = []
    for item in items:
        if item.course_id not in seen:
            kept.append(item)
            seen.update([item.course_id, *item.also_listed_as])
    return kept
