"""Cross-listed courses: one class with several ids ("Same as CS 483.").

Without this, a student who took CS 425 would be told they still need
ECE 428, and a recommendation list would show the same class twice.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Course
from app.services.rag.normalize import extract_course_ids


_SAME_AS = re.compile(r"\bSame as ([^.;]*)", re.IGNORECASE)


def cross_listed_ids(description: str | None) -> list[str]:
    return [
        course_id
        for match in _SAME_AS.finditer(description or "")
        for course_id in extract_course_ids(match.group(1))
    ]


def expand_cross_listed(session: Session, course_ids: Iterable[str]) -> set[str]:
    """Add every cross-listed id of the given courses."""
    ids = set(course_ids)
    if not ids:
        return ids
    rows = session.scalars(select(Course).where(Course.course_id.in_(ids))).all()
    for row in rows:
        ids.update(cross_listed_ids(getattr(row, "description", None)))
    return ids
