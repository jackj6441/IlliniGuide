from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Course
from app.services.rag.normalize import normalize_course_id
from app.services.tools.cross_listing import expand_cross_listed
from app.services.tools.prereq_parser import PrereqClause, parse_prerequisites
from app.services.tools.schemas import PrerequisiteCheck


# Readiness values shared with the API and the UI.
LIKELY_READY = "likely_ready"
MISSING = "missing_prerequisites"
UNKNOWN = "unknown"
# The student did not tell us what they have taken, so nothing is "missing".
NOT_EVALUATED = "not_evaluated"


def join_requirements(requirements: list[str]) -> str:
    """"(A or B) and (C)": unambiguous when several OR groups are required."""
    if len(requirements) == 1:
        return requirements[0]
    return " and ".join(f"({item})" if " or " in item else item for item in requirements)


def check_prerequisites(
    session: Session,
    target_course: str,
    completed_courses: list[str] | None = None,
) -> PrerequisiteCheck | None:
    normalized_target = normalize_course_id(target_course)
    course = session.scalar(select(Course).where(Course.course_id == normalized_target))
    if course is None:
        return None
    completed = [normalize_course_id(item) for item in completed_courses or []]
    return evaluate_prerequisites(
        normalized_target,
        course.prerequisites,
        completed,
        equivalent_ids=expand_cross_listed(session, completed),
        source_url=getattr(course, "source_url", None),
    )


def evaluate_prerequisites(
    target_course: str,
    prerequisite_text: str | None,
    completed_courses: list[str] | None = None,
    *,
    equivalent_ids: set[str] | None = None,
    source_url: str | None = None,
) -> PrerequisiteCheck:
    """Compare catalog prerequisite text with completed courses (no I/O).

    ``equivalent_ids`` adds cross-listed ids of the completed courses.
    """
    completed = list(
        dict.fromkeys(normalize_course_id(item) for item in completed_courses or [])
    )
    text = (prerequisite_text or "").strip()

    def result(
        readiness: str,
        notes: list[str],
        *,
        missing: list[str] | None = None,
        requirements: list[str] | None = None,
    ) -> PrerequisiteCheck:
        return PrerequisiteCheck(
            target_course=target_course,
            completed_courses=completed,
            missing_prerequisites=missing or [],
            readiness=readiness,
            notes=notes,
            requirements=requirements or [],
            source_url=source_url,
        )

    if not text:
        return result(LIKELY_READY, ["No prerequisite text is listed for this course."])

    parsed = parse_prerequisites(text)
    raw_note = f"Catalog text: {text}"
    if not parsed.clauses:
        if not parsed.other_requirements:
            return result(LIKELY_READY, ["The catalog only lists recommendations.", raw_note])
        return result(
            UNKNOWN,
            ["Prerequisite text does not contain parseable course IDs.", raw_note],
        )

    requirements = [str(clause) for clause in parsed.clauses]
    notes = ["This is a course-ID prerequisite check, not an official degree audit.", raw_note]
    if parsed.other_requirements:
        notes.append("Also check: " + "; ".join(parsed.other_requirements) + ".")

    if not completed:
        return result(NOT_EVALUATED, notes, requirements=requirements)

    completed_set = set(completed) | (equivalent_ids or set())
    unmet = [clause for clause in parsed.clauses if not _is_met(clause, completed_set)]
    definite = [
        clause for clause in unmet if not (clause.has_other_alternative or clause.ambiguous)
    ]
    if definite:
        readiness = MISSING
    elif unmet:
        readiness = UNKNOWN
        notes.append(
            "The catalog accepts a non-course alternative or is ambiguous; confirm with an advisor."
        )
    else:
        readiness = LIKELY_READY
    return result(
        readiness,
        notes,
        missing=[str(clause) for clause in unmet],
        requirements=requirements,
    )


def _is_met(clause: PrereqClause, completed: set[str]) -> bool:
    if clause.ambiguous:
        return clause.course_ids() <= completed
    return clause.expr.satisfied(completed)
