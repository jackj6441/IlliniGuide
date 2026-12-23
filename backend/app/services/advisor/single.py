"""Questions about one course: grades by term, what needs it, yes/no facts."""

from __future__ import annotations

import re

from app.services.advisor.catalog import CourseFacts, TermGrades
from app.services.advisor.context import Selection
from app.services.advisor.language import Turn, read_limits
from app.services.advisor.phrases import (
    GPA_NOTE,
    Reply,
    about_courses,
    bold,
    fact_line,
    gpa,
    gpa_fact,
    listing,
    named,
    readiness,
    requirements,
    restrictions,
    summary,
    term_name,
)
from app.services.advisor.planning import is_hard
from app.services.advisor.needs import is_strict
from app.services.advisor.topics import topic_label, topic_score
from app.services.tools.directions import find_direction

_TERM = re.compile(r"\b(spring|summer|fall|winter)\s*(?:of\s*)?(20\d\d)\b|\b(20\d\d)\s*(spring|summer|fall|winter)\b", re.I)
_SEASON = re.compile(r"\b(spring|summer|fall|winter)\b", re.I)
_CODES = {"spring": "sp", "summer": "su", "fall": "fa", "winter": "wi"}


def _reply(kind: str, course: CourseFacts, *lines: str) -> Reply:
    return about_courses(kind, "\n".join(line for line in lines if line), [course.course_id])


# --- grades and enrollment by term ----------------------------------------


# --- what needs this course ------------------------------------------------


def unlocked_by(turn: Turn, known: list[str], skipped: bool = False) -> Reply:
    """What the courses lead to, narrowed by the limits in the question."""
    limits, _ = read_limits(turn)
    direction = find_direction(turn.text)
    done = turn.catalog.expand([*turn.done, *known])
    if alone := turn.has("on its own|by itself|alone|just that|only that|only needs?|nothing else"):
        done |= turn.catalog.expand(turn.catalog.implied(known))
    after = turn.has("next|after") and not skipped and not alone
    found: dict[str, CourseFacts] = {}
    for item in known:
        for course in turn.catalog.dependents(item):
            if not course.is_ordinary or course.course_id in done:
                continue
            if limits.level and not limits.level <= course.number // 100 <= (limits.max_level or limits.level):
                continue
            if alone and not turn.catalog.is_open(course, done):
                continue
            if limits.min_gpa is None or (course.gpa or 0) >= limits.min_gpa:
                found.setdefault(course.course_id, course)
    courses = sorted(found.values(), key=lambda c: (c.number >= 500, after and not turn.catalog.is_open(c, done), -c.students))
    if after:
        courses = [c for c in courses if c.number < 500]
    names = bold(known)
    matching = [c for c in courses if direction in c.tags or any(topic_score(c, t) > 0 for t in turn.topics)]
    if matching:
        courses = matching
    if not courses:
        others = [i for i in turn.context.courses if i not in done][:4]
        rest = f" So nothing depends on it. From the courses we discussed, {bold(others)} could come next." if others and after else ""
        reply = about_courses("unlocks", f"No{' undergraduate' if after else ''} ECE/CS course in the catalog lists {names} as a prerequisite.{rest}", known, known)
        if others:
            reply.context = turn.context
        return reply
    shown = courses[:8]
    goal = f" for {topic_label(turn.topics[0] if turn.topics else direction or '')}" if matching else ""
    if skipped:
        only = [c for c in courses if any(is_strict(k, turn.catalog.expand(known)) for k in c.clauses)]
        lead = f"Skipping {names} closes {len(only)} of the {len(courses)} courses that mention it; the others accept an alternative."
        lines = [f"- {named(c)}: closed without it" for c in only[:5]]
        lines += [f"- {named(c)}: {requirements([k for k in c.clauses if k.course_ids() & set(known)])}" for c in courses if c not in only][:5]
    elif alone:
        lead = f"With only {names}{' and what it requires' if len(known) == 1 else ''}, you could take {len(courses)}{f' {limits.level}00-level' if limits.level else ''} ECE/CS courses. The largest:"
        lines = [f"- {named(c)}: {gpa_fact(c)}" for c in shown]
    elif after:
        lead = f"After {names}, these come next. The first ones only need what you'd have by then:"
        lines = [fact_line(turn.catalog, c, done) for c in shown[:6]]
    else:
        lead = f"{len(courses)} ECE/CS courses{goal} list {names} as a prerequisite or one of the options{'. The largest:' if len(courses) > 1 else ':'}"
        lines = [f"- {named(c)}: {gpa_fact(c)}" for c in shown]
    rest = len(courses) - len(shown)
    more = f"Also: {', '.join(c.course_id for c in courses[len(shown):len(shown) + 12])}." if rest > 0 and not after else ""
    reply = about_courses("unlocks", "\n".join([lead, *lines, more]).strip(), [c.course_id for c in shown], known[:1])
    reply.context.kind = "list"
    reply.context.selection = Selection(requires=known[0], order="enrollment", limit=8)
    return reply


# --- one fact, or a judgement ----------------------------------------------


def credit_text(course: CourseFacts) -> str:
    under = re.search(r"([\w ]+?) undergraduate hours", course.description)
    grad = re.search(r"([\w ]+?) graduate hours", course.description)
    if not under and not grad:
        return ""
    parts = []
    if under:
        parts.append(f"{under.group(1).strip()} hours for undergraduates")
    parts.append(f"{grad.group(1).strip()} hours for graduate students" if grad else "no graduate credit")
    return ", ".join(parts) + "."


def eligibility(turn: Turn, course: CourseFacts) -> Reply:
    missing = turn.catalog.unmet(course, turn.done_set)
    name = f"**{course.course_id}**"
    other = restrictions(course)
    if not course.clauses:
        lead = f"Yes, {name} lists no required courses."
    elif not missing:
        lead = f"Yes, you have the listed prerequisites for {name}: {requirements(course.clauses)}."
    elif turn.done:
        lead = f"Not yet. For {name} you still need {requirements(missing)}."
    else:
        lead = f"{name} needs {requirements(course.clauses)}. Tell me what you've completed and I'll check."
    reply = _reply(
        "eligibility", course, lead, f"Also check: {other}." if other else "",
        f"Catalog text: {course.prerequisite_text}" if course.clauses else "", "Confirm with an advisor.",
    )
    if turn.done:
        reply.readiness = "missing_prerequisites" if missing else "likely_ready"
    else:
        reply.readiness = "not_evaluated"
    return reply


def why_it_matters(turn: Turn, course: CourseFacts) -> str:
    after = [item for item in turn.catalog.dependents(course.course_id) if item.is_ordinary and item.number < 500]
    if not after:
        return "No other undergraduate ECE/CS course lists it as a prerequisite."
    top = [f"{item.course_id} ({item.title})" for item in after[:4]]
    rest = f", and {len(after) - 4} more" if len(after) > 4 else ""
    return f"It leads to {listing(top) if not rest else ', '.join(top) + rest}."


