"""Deterministic answers written directly from tool results.

Used when no LLM is configured (``evidence_only``), when the LLM fails, and
when there is no evidence at all, where asking an LLM could only invite an
invented answer. The text is user-facing: no internal codes, scores or TODOs.
"""

from __future__ import annotations

from app.services.rag.normalize import extract_course_ids
from app.services.tools import question_focus as focus_kinds
from app.services.tools.cross_listing import cross_listed_ids
from app.services.tools.dispatcher import DispatchedResults
from app.services.tools.directions import direction_label
from app.services.tools.list_tools import (
    MIN_STUDENTS_FOR_GPA_ORDER,
    ORDER_GPA_HIGH,
    ORDER_GPA_LOW,
)
from app.services.tools.prereq_tools import (
    LIKELY_READY,
    MISSING,
    NOT_EVALUATED,
    join_requirements,
)
from app.services.tools.schemas import (
    CourseComparisonItem,
    CourseList,
    CourseProfile,
    CourseRecommendation,
    GPAStats,
    ListedCourse,
    PrerequisiteCheck,
    RetrievedDoc,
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
CAPABILITIES = (
    "I answer questions about UIUC ECE and CS courses from the official catalog and published "
    "grade data. For example:\n"
    "- What is ECE 391 about?\n"
    "- I've taken ECE 220. Can I take ECE 391?\n"
    "- Which is harder, ECE 391 or CS 341?\n"
    "- What are the easiest 400-level CS classes?\n"
    "- Which courses are good for AI infrastructure?"
)
SMALL_TALK_ANSWERS = {
    focus_kinds.GREETING: f"Hi! {CAPABILITIES}",
    focus_kinds.THANKS: "You're welcome! Ask me about another course any time.",
    focus_kinds.CAPABILITIES: CAPABILITIES,
    focus_kinds.UNCLEAR_COURSE: (
        "Which course do you mean? Please give its number, such as ECE 391."
    ),
    focus_kinds.NOT_ENGLISH: (
        "Sorry, I only understand questions in English for now.\n"
        "抱歉，目前只支持英文提问。例如：What is ECE 391 about?"
    ),
}
MAX_SENTENCE_CHARS = 220
GPA_CAVEAT = (
    "GPA is only a rough sign of difficulty: it also depends on the term, the instructor and "
    "who takes the course."
)
_NOT_IN_DATA_ANSWERS = {
    focus_kinds.INSTRUCTOR: (
        "My data doesn't say who teaches it. Current instructors and sections are in the "
        "UIUC Course Explorer (see the source link)."
    ),
    focus_kinds.WORKLOAD: "I have no workload data, so I can't estimate hours per week.",
    focus_kinds.SYLLABUS: (
        "I don't have syllabus details such as exams, homework or grading policy. Check the course "
        "website or ask the instructor."
    ),
    focus_kinds.DEGREE_REQUIREMENT: (
        "I don't have degree requirements, so I can't tell whether it counts. Check your "
        "program's requirements or your degree audit, or ask an advisor."
    ),
}
_SEASONS = {"sp": "Spring", "su": "Summer", "fa": "Fall", "wi": "Winter"}


def answer_without_llm(intent: str, results: DispatchedResults) -> str | None:
    """The final answer when an LLM could add nothing but mistakes, else ``None``.

    That is: small talk, lists (already complete), facts we have no data for,
    and questions for which the tools found nothing.
    """
    if intent == "small_talk":
        return SMALL_TALK_ANSWERS[results.focus or focus_kinds.CAPABILITIES]
    if intent == "course_list" and results.course_list is not None:
        return _course_list(results.course_list)
    if intent == "course_qa" and results.focus in focus_kinds.NOT_IN_DATA:
        return _course_qa(results)
    return _nothing_found(intent, results)


def _nothing_found(intent: str, results: DispatchedResults) -> str | None:
    if intent == "recommendation":
        if results.recommendations is not None:
            return None
        found = results.search_result is not None and results.search_result.docs
        return None if found else ASK_DIRECTION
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
    final = answer_without_llm(intent, results)
    if final is not None:
        return final
    if intent == "comparison" and results.comparison is not None:
        return _comparison(results)
    if intent == "recommendation" and results.recommendations is not None:
        return _recommendation(results)
    if intent == "prereq_check" and results.prereq_checks:
        return "\n\n".join(
            _prereq(target, check, results.asked_prerequisite)
            for target, check in results.prereq_checks.items()
        )
    return _course_qa(results)


def _course_qa(results: DispatchedResults) -> str:
    parts = [
        _profile(profile, results.gpa_stats.get(course_id), results.focus)
        if profile is not None
        else _not_found([course_id])
        for course_id, profile in results.course_profiles.items()
    ]
    if parts:
        return "\n\n".join(parts)

    docs = results.search_result.docs if results.search_result else []
    return "The closest matches in the course catalog are:\n" + "\n".join(_doc_lines(docs)[:5])


def _doc_lines(docs: list[RetrievedDoc]) -> list[str]:
    """One line per class. Cross-listed ids share a title, so they merge."""
    ids: dict[str, list[str]] = {}
    summaries: dict[str, str] = {}
    for doc in docs:
        heading, _, body = doc.snippet.partition("\n\n")
        title = heading.partition(" — ")[2] or doc.course_id
        course_ids = ids.setdefault(title, [])
        if doc.course_id not in course_ids:
            course_ids.append(doc.course_id)
        if doc.section_type == "overview":
            summaries.setdefault(title, _first_sentence(_flatten(body).removeprefix("Overview: ")))
    return [
        f"- **{' / '.join(course_ids)}: {title}**"
        + (f" — {summaries[title]}" if title in summaries else "")
        for title, course_ids in ids.items()
    ]


def _profile(profile: CourseProfile, gpa: GPAStats | None, focus: str | None) -> str:
    lines = [f"**{profile.course_id}: {profile.title}**"]
    if focus == focus_kinds.CREDITS and profile.credit_hours:
        return "\n".join([*lines, f"Credit: {profile.credit_hours}."])
    if focus == focus_kinds.OFFERED:
        return "\n".join([*lines, _offered_sentence(gpa)])
    if focus in _NOT_IN_DATA_ANSWERS:
        return "\n".join([*lines, _NOT_IN_DATA_ANSWERS[focus]])
    if focus == focus_kinds.DIFFICULTY:
        lines.append(gpa_sentence(gpa))
        if gpa is not None and gpa.average_gpa is not None:
            lines.append(GPA_CAVEAT)
    elif profile.description:
        lines.append(profile.description)
    if focus is None and gpa is not None and gpa.average_gpa is not None:
        lines.append(f"- {gpa_sentence(gpa).rstrip('.')}")
    if profile.credit_hours:
        lines.append(f"- Credit: {profile.credit_hours}")
    lines.append(f"- Prerequisites: {profile.prerequisites or 'none listed'}")
    return "\n".join(lines)


def _offered_sentence(gpa: GPAStats | None) -> str:
    """We have no schedule, but grade records show when a course has run."""
    schedule = "I don't have the class schedule; check the UIUC Course Explorer (see the source link)."
    terms = [row.term for row in gpa.instructor_stats if row.term] if gpa else []
    if not terms:
        return schedule
    recent = sorted(set(terms), key=lambda term: (term[:4], "wi sp su fa".find(term[5:])))[-4:]
    names = ", ".join(term_label(term) for term in reversed(recent))
    return f"Grade records show it ran in {names}. {schedule}"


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
    headline = _comparison_headline(comparison.courses, results.focus)
    parts = [headline] if headline else []
    parts += [_comparison_item(item, comparison.dimension) for item in comparison.courses]
    found = {item.course_id for item in comparison.courses}
    missing = [course_id for course_id in comparison.course_ids if course_id not in found]
    if missing:
        parts.append(_not_found(missing))
    return "\n\n".join(parts)


def _comparison_headline(items: list[CourseComparisonItem], focus: str | None) -> str | None:
    if len(items) != 2:
        return None
    first, second = items
    if second.course_id in cross_listed_ids(first.description):
        return (
            f"**{first.course_id}** and **{second.course_id}** are the same class listed under "
            "two numbers, so you can only take one of them."
        )
    if focus == focus_kinds.SAME_COURSE:
        return "The catalog lists these as two different courses."
    if focus != focus_kinds.DIFFICULTY or first.average_gpa is None or second.average_gpa is None:
        return None
    low, high = sorted(items, key=lambda item: item.average_gpa or 0.0)
    if high.average_gpa - low.average_gpa < 0.1:
        return f"Their average GPAs are about the same. {GPA_CAVEAT}"
    return (
        f"Students got lower grades in **{low.course_id}** ({low.average_gpa:.2f}) than in "
        f"**{high.course_id}** ({high.average_gpa:.2f}). {GPA_CAVEAT}"
    )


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
        lines.append(f"- Still needed: {join_requirements(item.missing_prerequisites)}")
    else:
        needed = join_requirements(item.requirements) if item.requirements else "none listed"
        lines.append(f"- Prerequisites: {needed}")
    return "\n".join(lines)


def _course_list(result: CourseList) -> str:
    kind = " ".join(
        part
        for part in (
            f"{result.level}-level" if result.level else "",
            result.subject or "ECE/CS",
            "courses",
            f"for {direction_label(result.direction)}" if result.direction else "",
        )
        if part
    )
    if not result.courses:
        return f"I couldn't find {kind} that match what you asked for."
    lines = [_listed_line(item) for item in result.courses]
    if result.requires:
        header = f"These {kind} list **{result.requires}** as a prerequisite, largest first:"
        footer = "Most of them need other courses too. Ask me about one to see its full list."
    elif result.unlocked_only:
        done = ", ".join(result.completed_courses)
        first = "highest average GPA" if result.order == ORDER_GPA_HIGH else "largest"
        header = f"With {done}, your prerequisites are covered for these {kind}, {first} first:"
        footer = "Tell me a direction, such as security or AI infrastructure, to narrow this down."
    elif result.order in (ORDER_GPA_HIGH, ORDER_GPA_LOW):
        extreme = "highest" if result.order == ORDER_GPA_HIGH else "lowest"
        header = f"{kind[0].upper()}{kind[1:]} with the {extreme} average GPA:"
        footer = f"Only courses with at least {MIN_STUDENTS_FOR_GPA_ORDER} graded students. {GPA_CAVEAT}"
    else:
        header = f"{kind[0].upper()}{kind[1:]} with the most students:"
        footer = "Tell me a direction, such as security or AI infrastructure, to narrow this down."
        if result.direction:
            return "\n".join([header, *lines])
    return "\n".join([header, *lines, f"\n{footer}"])


def _listed_line(item: ListedCourse) -> str:
    ids = " / ".join([item.course_id, *item.also_listed_as])
    gpa = f" — average GPA {item.average_gpa:.2f}" if item.average_gpa is not None else ""
    return f"- **{ids}: {item.title}**{gpa}"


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


def _prereq(target: str, check: PrerequisiteCheck | None, asked: str | None = None) -> str:
    if check is None:
        return _not_found([target])
    if asked is not None:
        return f"{_is_prerequisite(asked, check)}\n{_advisory(check)}"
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


def _is_prerequisite(asked: str, check: PrerequisiteCheck) -> str:
    """Answer "Do I need ECE 313 for CS 446?" for one course.

    No "yes" or "no": they would mean the opposite for "Can I take CS 446
    without ECE 313?".
    """
    target = check.target_course
    group = next((item for item in check.requirements if asked in extract_course_ids(item)), None)
    if group is None:
        return f"**{asked}** is not in the listed prerequisites of **{target}**."
    if len(extract_course_ids(group)) == 1:
        return f"**{target}** requires **{asked}**."
    return f"**{asked}** is one of the options, not the only one. **{target}** needs: {group}."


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
    if len(head) > MAX_SENTENCE_CHARS:
        return head[:MAX_SENTENCE_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return head + ("." if separator else "")
