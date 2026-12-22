"""Deterministic answers written directly from tool results.

Used when no LLM is configured (``evidence_only``), when the LLM fails, and
when there is no evidence at all, where asking an LLM could only invite an
invented answer. The text is user-facing: no internal codes, scores or TODOs.
"""

from __future__ import annotations

from app.services.tools.dispatcher import DispatchedResults
from app.services.tools.directions import direction_label
from app.services.tools.prereq_tools import LIKELY_READY, MISSING, NOT_EVALUATED
from app.services.tools.schemas import (
    CourseComparisonItem,
    CourseProfile,
    CourseRecommendation,
    GPAStats,
    PrerequisiteCheck,
)


OUT_OF_SCOPE = (
    "I couldn't find anything about that in the UIUC ECE/CS course data, so I won't guess. "
    "I can describe a course, check prerequisites, compare courses, or suggest courses for a "
    "direction such as AI infrastructure or security."
)
ASK_DIRECTION = (
    "Which direction are you interested in? For example: AI & machine learning, "
    "AI infrastructure, systems, security, robotics, or circuits & chip design."
)
_SEASONS = {"sp": "Spring", "su": "Summer", "fa": "Fall", "wi": "Winter"}


def no_evidence_answer(intent: str, results: DispatchedResults) -> str | None:
    """Return the final answer when the tools found nothing, else ``None``."""
    if intent == "recommendation":
        if results.recommendations is None:
            return ASK_DIRECTION
        return None
    if intent == "prereq_check":
        missing = [key for key, check in results.prereq_checks.items() if check is None]
        return _not_found(missing) if len(missing) == len(results.prereq_checks) else None
    if intent == "comparison":
        if results.comparison is None or results.comparison.courses:
            return None
        return _not_found(results.comparison.course_ids)

    has_profile = any(results.course_profiles.values())
    has_docs = bool(results.search_result and results.search_result.docs)
    if has_profile or has_docs:
        return None
    if results.course_profiles:
        return _not_found(list(results.course_profiles))
    return OUT_OF_SCOPE


def render_evidence_answer(intent: str, results: DispatchedResults) -> str:
    nothing = no_evidence_answer(intent, results)
    if nothing is not None:
        return nothing
    if intent == "comparison" and results.comparison is not None:
        return _comparison(results)
    if intent == "recommendation" and results.recommendations is not None:
        return _recommendation(results)
    if intent == "prereq_check" and results.prereq_checks:
        return "\n\n".join(
            _prereq(target, check) for target, check in results.prereq_checks.items()
        )
    return _course_qa(results)


def _course_qa(results: DispatchedResults) -> str:
    parts = [
        _profile(profile, results.gpa_stats.get(course_id), course_id in results.gpa_stats)
        if profile is not None
        else _not_found([course_id])
        for course_id, profile in results.course_profiles.items()
    ]
    if parts:
        return "\n\n".join(parts)

    docs = results.search_result.docs if results.search_result else []
    best_by_course = {doc.course_id: doc for doc in reversed(docs)}
    lines = [
        f"- {_flatten(best_by_course[course_id].snippet)}"
        for course_id in dict.fromkeys(doc.course_id for doc in docs)
    ]
    return "The closest matches in the course catalog are:\n" + "\n".join(lines[:4])


def _profile(profile: CourseProfile, gpa: GPAStats | None, gpa_requested: bool) -> str:
    lines = [f"**{profile.course_id}: {profile.title}**"]
    if gpa_requested:
        lines.append(gpa_sentence(gpa))
    if profile.description:
        lines.append(profile.description)
    if profile.credit_hours:
        lines.append(f"- Credit: {profile.credit_hours}")
    lines.append(f"- Prerequisites: {profile.prerequisites or 'none listed'}")
    return "\n".join(lines)


def gpa_sentence(gpa: GPAStats | None) -> str:
    if gpa is None or gpa.average_gpa is None:
        return (
            "No grade data is published for this course. Small sections are withheld for "
            "student privacy."
        )
    details = []
    if gpa.student_count:
        details.append(f"{gpa.student_count:,} students")
    if gpa.first_term and gpa.last_term:
        details.append(f"{term_label(gpa.first_term)} to {term_label(gpa.last_term)}")
    suffix = f" ({', '.join(details)})" if details else ""
    return f"Average GPA: {gpa.average_gpa:.2f}{suffix}."


def term_label(term: str) -> str:
    year, _, season = term.partition("-")
    return f"{_SEASONS[season]} {year}" if season in _SEASONS else term


def _comparison(results: DispatchedResults) -> str:
    comparison = results.comparison
    assert comparison is not None
    parts = [_comparison_item(item, comparison.dimension) for item in comparison.courses]
    found = {item.course_id for item in comparison.courses}
    missing = [course_id for course_id in comparison.course_ids if course_id not in found]
    if missing:
        parts.append(_not_found(missing))
    return "\n\n".join(parts)


def _comparison_item(item: CourseComparisonItem, direction: str | None) -> str:
    lines = [f"**{item.course_id}: {item.title}**"]
    if item.description:
        lines.append(_first_sentence(item.description))
    if direction:
        fits = "yes" if item.direction_match == "match" else "not tagged for it"
        lines.append(f"- Fits {direction_label(direction)}: {fits}")
    gpa = f"{item.average_gpa:.2f}" if item.average_gpa is not None else "no published data"
    lines.append(f"- Average GPA: {gpa}")
    if item.credit_hours:
        lines.append(f"- Credit: {item.credit_hours}")
    if item.prerequisite_readiness == MISSING:
        lines.append(f"- Still needed: {'; '.join(item.missing_prerequisites)}")
    else:
        lines.append(f"- Prerequisites: {'; '.join(item.requirements) or 'none listed'}")
    return "\n".join(lines)


def _recommendation(results: DispatchedResults) -> str:
    recs = results.recommendations
    assert recs is not None
    label = direction_label(recs.target_direction)
    if not recs.recommendations:
        return f"I don't have courses tagged for {label} that you haven't already taken."
    lines = [f"Courses to consider for **{label}**:"]
    lines += [recommendation_line(item) for item in recs.recommendations]
    if not recs.completed_courses:
        lines.append("\nTell me which courses you've completed and I can check prerequisites.")
    return "\n".join(lines)


def recommendation_line(item: CourseRecommendation) -> str:
    facts = [*item.notes]
    if item.average_gpa is not None:
        facts.append(f"Average GPA {item.average_gpa:.2f}")
    if "prerequisites_satisfied" in item.reason_codes:
        facts.insert(0, "No unmet prerequisites found")
    return f"- **{item.course_id}: {item.title}** — {'. '.join(f.rstrip('.') for f in facts)}."


def _prereq(target: str, check: PrerequisiteCheck | None) -> str:
    if check is None:
        return _not_found([target])
    needs = "\n".join(f"- {item}" for item in check.requirements)
    if check.readiness == LIKELY_READY and not check.requirements:
        return f"**{target}** lists no required courses."
    if check.readiness == LIKELY_READY:
        headline = f"**{target}**: your completed courses cover the listed prerequisites."
    elif check.readiness == MISSING:
        missing = "\n".join(f"- {item}" for item in check.missing_prerequisites)
        return f"**{target}**: you're still missing:\n{missing}\n{_advisory(check)}"
    elif check.readiness == NOT_EVALUATED:
        return (
            f"**{target}** requires all of:\n{needs}\n"
            "Tell me which courses you've completed and I can check them for you.\n"
            f"{_advisory(check)}"
        )
    else:
        headline = f"**{target}**: I can't confirm this from course ids alone."
    return f"{headline}\n{_advisory(check)}"


def _advisory(check: PrerequisiteCheck) -> str:
    # The raw catalog sentence lets the student verify the parsed result.
    quoted = next((note for note in check.notes if note.startswith("Catalog text:")), "")
    also = next((note for note in check.notes if note.startswith("Also check:")), "")
    return "\n".join(part for part in (also, quoted, "Confirm with an advisor.") if part)


def _not_found(course_ids: list[str]) -> str:
    names = ", ".join(course_ids)
    return (
        f"I couldn't find {names} in the current UIUC ECE/CS catalog data, so I can't say "
        "anything reliable about it."
    )


def _flatten(text: str) -> str:
    return " ".join(text.split())


def _first_sentence(text: str) -> str:
    head, separator, _ = text.partition(". ")
    return head + ("." if separator else "")
