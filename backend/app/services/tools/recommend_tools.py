from dataclasses import replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Course
from app.services.rag.normalize import normalize_course_id
from app.services.tools.compare_tools import normalize_dimension
from app.services.tools.cross_listing import cross_listed_ids, expand_cross_listed
from app.services.tools.gpa_tools import get_average_gpas
from app.services.tools.prereq_tools import (
    LIKELY_READY,
    MISSING,
    NOT_EVALUATED,
    evaluate_prerequisites,
    join_requirements,
)
from app.services.tools.schemas import (
    CourseRecommendation,
    CourseRecommendations,
    PrerequisiteCheck,
)


def recommend_courses(
    session: Session,
    target_direction: str,
    completed_courses: list[str] | None = None,
    max_results: int = 5,
) -> CourseRecommendations:
    """Rank tagged courses for a direction with an explicit weighted score.

    Three queries in total regardless of corpus size: the course list, the
    completed courses (for cross-listings) and one bulk GPA lookup.
    """
    direction = normalize_dimension(target_direction)
    if direction is None:
        raise ValueError("target_direction is required")
    if max_results < 1:
        raise ValueError("max_results must be at least 1")

    completed = [normalize_course_id(course_id) for course_id in (completed_courses or [])]
    completed_set = expand_cross_listed(session, completed)

    courses = session.scalars(select(Course).order_by(Course.course_id)).all()
    candidates = [
        course
        for course in courses
        if course.course_id not in completed_set
        and direction_match_score(course.career_tags or [], direction) > 0
    ]
    average_gpas = get_average_gpas(session, [course.course_id for course in candidates])

    ranked = sorted(
        (
            _score_course(course, direction, completed, completed_set, average_gpas)
            for course in candidates
        ),
        key=lambda item: (-item.score, item.course_id),
    )
    return CourseRecommendations(
        target_direction=direction,
        completed_courses=completed,
        recommendations=_drop_cross_listed_duplicates(ranked, courses)[:max_results],
        notes=[
            "Scores are internal debug signals and should not be shown in normal UI.",
            "This is a rule-based recommender, not an official advising plan.",
        ],
    )


def _score_course(
    course: Course,
    direction: str,
    completed: list[str],
    completed_set: set[str],
    average_gpas: dict[str, float],
) -> CourseRecommendation:
    prerequisite_check = evaluate_prerequisites(
        course.course_id,
        getattr(course, "prerequisites", None),
        completed,
        equivalent_ids=completed_set,
    )
    average_gpa = average_gpas.get(course.course_id)
    breakdown = {
        "direction_match": direction_match_score(course.career_tags or [], direction),
        "prerequisite_readiness": prerequisite_readiness_score(prerequisite_check),
        "course_level_progression": course_level_progression_score(course.course_number),
        "gpa_risk": gpa_risk_score(average_gpa),
    }
    score = round(
        0.40 * breakdown["direction_match"]
        + 0.25 * breakdown["prerequisite_readiness"]
        + 0.20 * breakdown["course_level_progression"]
        + 0.15 * breakdown["gpa_risk"],
        4,
    )
    return CourseRecommendation(
        course_id=course.course_id,
        title=course.title,
        score=score,
        score_breakdown=breakdown,
        reason_codes=reason_codes(
            career_tags=course.career_tags or [],
            target_direction=direction,
            prerequisite_readiness=prerequisite_check.readiness,
            average_gpa=average_gpa,
        ),
        notes=recommendation_notes(prerequisite_check, average_gpa is not None),
        description=getattr(course, "description", None),
        average_gpa=average_gpa,
        source_url=getattr(course, "source_url", None),
    )


def _drop_cross_listed_duplicates(
    ranked: list[CourseRecommendation], courses: list[Course]
) -> list[CourseRecommendation]:
    aliases = {
        course.course_id: cross_listed_ids(getattr(course, "description", None))
        for course in courses
    }
    seen: set[str] = set()
    kept: list[CourseRecommendation] = []
    for item in ranked:
        if item.course_id in seen:
            continue
        same_class = [alias for alias in aliases.get(item.course_id, []) if alias in aliases]
        if same_class:
            item = replace(item, notes=[f"Same class as {', '.join(same_class)}", *item.notes])
        kept.append(item)
        seen.update([item.course_id, *same_class])
    return kept


def direction_match_score(career_tags: list[str], target_direction: str) -> float:
    return 1.0 if target_direction in {normalize_dimension(tag) for tag in career_tags} else 0.0


def prerequisite_readiness_score(prerequisite_check: PrerequisiteCheck | None) -> float:
    if prerequisite_check is None:
        return 0.5
    # "unknown" and "not_evaluated" are neutral: no evidence for or against.
    return {LIKELY_READY: 1.0, MISSING: 0.0}.get(prerequisite_check.readiness, 0.5)


def course_level_progression_score(course_number: str) -> float:
    try:
        number = int(course_number)
    except ValueError:
        return 0.5
    if number < 300:
        return 0.6
    if number < 500:
        return 1.0
    return 0.7


def gpa_risk_score(average_gpa: float | None) -> float:
    if average_gpa is None:
        return 0.5
    if average_gpa >= 3.5:
        return 1.0
    if average_gpa >= 3.0:
        return 0.75
    if average_gpa >= 2.5:
        return 0.45
    return 0.2


def reason_codes(
    career_tags: list[str],
    target_direction: str,
    prerequisite_readiness: str,
    average_gpa: float | None,
) -> list[str]:
    codes: list[str] = []
    if direction_match_score(career_tags, target_direction) > 0:
        codes.append(f"{target_direction}_match")
    if prerequisite_readiness == LIKELY_READY:
        codes.append("prerequisites_satisfied")
    elif prerequisite_readiness == MISSING:
        codes.append("missing_prerequisites")
    if average_gpa is not None:
        codes.append("has_gpa_evidence")
    return codes


def recommendation_notes(
    prerequisite_check: PrerequisiteCheck, has_gpa_evidence: bool
) -> list[str]:
    notes: list[str] = []
    if prerequisite_check.readiness == NOT_EVALUATED:
        notes.append("Prerequisites: " + join_requirements(prerequisite_check.requirements))
    elif prerequisite_check.missing_prerequisites:
        prefix = (
            "Missing prerequisites: "
            if prerequisite_check.readiness == MISSING
            else "Confirm prerequisites: "
        )
        notes.append(prefix + "; ".join(prerequisite_check.missing_prerequisites))
    elif prerequisite_check.readiness != LIKELY_READY:
        notes.extend(prerequisite_check.notes)
    if not has_gpa_evidence:
        notes.append("No GPA evidence is currently available.")
    return notes
