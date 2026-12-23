"""Lookups with several conditions: a term table, one term of two courses,
"if it counts, what is open to me", "which courses accept MATH 461"."""

from __future__ import annotations

import re
from collections.abc import Callable

from sqlalchemy.orm import Session

from app.services.advisor import answers
from app.services.advisor.catalog import CourseFacts
from app.services.advisor.goals import find_goal
from app.services.advisor.language import Turn
from app.services.advisor.phrases import Reply, bold, gpa, listing, named, readiness, requirements, term_name
from app.services.advisor.planning import courses_needed
from app.services.advisor.situations import known_courses, say
from app.services.advisor.topics import find_topics, topic_score

_POINTS = {"A+": 4.0, "A": 4.0, "A-": 3.67, "B+": 3.33, "B": 3.0, "B-": 2.67, "C+": 2.33, "C": 2.0, "C-": 1.67, "D": 1.0}


def _subjects(turn: Turn, limit: int = 1) -> list[CourseFacts]:
    """The courses a short question is about, one per class."""
    ids = turn.named or turn.context.focus or turn.context.courses[:limit]
    return turn.catalog.merge_cross_listed(known_courses(turn, ids))[:limit]


def term_table(session: Session, turn: Turn) -> Reply | None:
    """"Its average GPA each term since 2023, with how many students"."""
    shown = _subjects(turn)
    if not shown or len(turn.named) > 1 or turn.context.kind == "plan":
        return None
    course = shown[0]
    since = re.search(r"\b(?:since|from|after) (?:\w+ )?(20\d\d)\b", turn.text)
    season = re.search(r"\b(?:each|every|per|by) (spring|fall|summer)\b", turn.text, re.I)
    code = {"spring": "sp", "fall": "fa", "summer": "su"}[season.group(1).lower()] if season else ""
    rows = [t for t in course.terms if (since is None or t.term[:4] >= since.group(1)) and t.term.endswith(code)]
    if not rows:
        return None
    lines = [f"**{course.course_id}** by term{f' since {since.group(1)}' if since else ''}, average GPA and graded students:",
             *(f"- {term_name(t.term)}: {t.gpa:.2f}, {t.students:,} students" for t in rows), f"Overall it averages {gpa(course)}. Very small sections are not published."]
    return say(turn, "grades_by_term", lines, [course], course.course_id)


def same_term(session: Session, turn: Turn) -> Reply | None:
    """"Which has a lower average, that or ECE 391, in the latest spring"."""
    ids = list(turn.named)
    if len(ids) == 1:
        ids = [i for i in [*turn.context.focus, *turn.context.courses] if i not in turn.catalog.expand(ids)][:1] + ids
    pair = turn.catalog.merge_cross_listed(known_courses(turn, ids))
    season = re.search(r"\b(spring|fall)\b", turn.text, re.I)
    if len(pair) != 2 or season is None:
        return None
    code = "sp" if season.group(1).lower() == "spring" else "fa"
    shared = sorted({t.term for t in pair[0].terms} & {t.term for t in pair[1].terms})
    shared = [t for t in shared if t.endswith(code)]
    if not shared:
        return None
    rows = sorted(((next(t for t in c.terms if t.term == shared[-1]), c) for c in pair), key=lambda r: r[0].gpa)
    low, high = rows
    lead = f"In {term_name(shared[-1])}, **{low[1].course_id}** had the lower average GPA: {low[0].gpa:.2f}, against {high[0].gpa:.2f} for **{high[1].course_id}**."
    if turn.has("higher|better|easier"):
        lead = f"In {term_name(shared[-1])}, **{high[1].course_id}** had the higher average GPA: {high[0].gpa:.2f}, against {low[0].gpa:.2f} for **{low[1].course_id}**."
    return say(turn, "grades_by_term", [lead, *(f"- {c.course_id}: {t.students:,} graded students" for t, c in rows)], pair)


def from_the_one_before(session: Session, turn: Turn) -> Reply | None:
    """"Did it go up or down from the fall before?" after one term."""
    shown = _subjects(turn)
    match = next((m for text in turn.history[:-4:-1] if (m := re.search(r"\b(spring|summer|fall)\s*(?:of )?(20\d\d)\b", text, re.I))), None)
    if match is None or not shown:
        return None
    code = {"spring": "sp", "summer": "su", "fall": "fa"}[match.group(1).lower()]
    year, rows = int(match.group(2)), {t.term: t for t in shown[0].terms}
    now, old = rows.get(f"{year}-{code}"), rows.get(f"{year - 1}-{code}")
    if now is None or old is None:
        return None
    gap = now.gpa - old.gpa
    word = "It stayed about the same" if abs(gap) < 0.02 else "Up" if gap > 0 else "Down"
    return say(turn, "grades_by_term", [f"{word}: **{shown[0].course_id}** went from {old.gpa:.2f} in {term_name(old.term)} ({old.students:,} students) to {now.gpa:.2f} in {term_name(now.term)} ({now.students:,} students)."], shown, shown[0].course_id)


def against_average(session: Session, turn: Turn) -> Reply | None:
    """"Would a B be below the class average?"."""
    grade = re.search(r"\b(?:a|an) ([A-D][+-]?)(?![\w+-])", turn.raw, re.I)
    shown = _subjects(turn)
    if grade is None or not shown or shown[0].gpa is None:
        return None
    course, points = shown[0], _POINTS.get(grade.group(1).upper(), 0.0)
    gap = points - (course.gpa or 0)
    side = "about the same as" if abs(gap) < 0.1 else "above" if gap > 0 else "below"
    last = course.regular_terms[-1] if course.regular_terms else None
    letter = grade.group(1).upper()
    lines = [f"{'An' if letter.startswith('A') else 'A'} {letter} is {side} the average: it is worth {points:.2f}, and **{course.course_id}** averages {gpa(course)}{f' ({last.gpa:.2f} in {term_name(last.term)})' if last else ''}.",
             "That is an average of all published terms, not a median, and I don't have letter-by-letter counts."]
    return say(turn, "difficulty", lines, [course], course.course_id)


def if_it_counts(session: Session, turn: Turn) -> Reply | None:
    """"Assuming it does count, what 400-level classes are open to me?"."""
    shown = _subjects(turn)
    if not shown or turn.named:
        return None
    course = shown[0]
    done = turn.catalog.expand([*turn.done_set, course.course_id])
    level = re.search(r"\b([2-5])00\b", turn.text)
    subject = re.search(r"\b(ECE|CS)\b", re.sub(r"\b(?:ECE|CS) \d{3}\b", "", turn.text))
    pool = [c for c in turn.catalog.courses.values() if c.is_ordinary and not c.is_dormant and c.clauses and c.course_id not in done
            and (level is None or c.number // 100 == int(level.group(1))) and (subject is None or c.department == subject.group(1))]
    ready = turn.catalog.merge_cross_listed(sorted((c for c in pool if turn.catalog.is_open(c, done)), key=lambda c: -c.students))
    gained = [c for c in ready if any(course.course_id in clause.course_ids() for clause in c.clauses)] or ready
    if not gained:
        return None
    lines = [f"If it counts as **{course.course_id}**, these open up with nothing else missing:", *(f"- {named(c)}: average GPA {gpa(c)}." for c in gained[:8])]
    if len(gained) > 8:
        lines.append(f"Also {listing(c.course_id for c in gained[8:16])}.")
    near = [c for c in sorted(pool, key=lambda c: -c.students) if c not in ready and any(course.course_id in k.course_ids() for k in c.clauses) and len(turn.catalog.unmet(c, done)) == 1][:3]
    if near:
        lines.append(f"One step further: {'; '.join(f'{c.course_id} also needs {requirements(turn.catalog.unmet(c, done))}' for c in near)}.")
    return say(turn, "course_search", lines, gained[:8])


def accepts(session: Session, turn: Turn) -> Reply | None:
    """"Which ECE or CS classes accept MATH 461?"."""
    codes = re.findall(r"\b[A-Z]{2,4} \d{3}\b", turn.text)
    if len(codes) != 1:
        return None
    found = [c for c in turn.catalog.courses.values() if any(codes[0] in clause.course_ids() for clause in c.clauses)]
    found = turn.catalog.merge_cross_listed(sorted(found, key=lambda c: -c.students))
    if not found:
        return None
    rest = [c.course_id for c in found[6:]]
    lines = [f"{len(found)} ECE/CS course{'s list' if len(found) != 1 else ' lists'} **{codes[0]}** as an accepted prerequisite:", *(f"- {named(c)}" for c in found[:6])]
    if rest:
        lines.append(f"Also {listing(rest)}.")
    return say(turn, "unlocks", lines, found[:8])


def skip_on_the_way(session: Session, turn: Turn) -> Reply | None:
    """"Can I skip 374 somehow?" on the way to another course."""
    if len(turn.named) != 1 or turn.context.kind == "plan" or not turn.context.focus:
        return None
    goal = turn.catalog.get(turn.context.focus[0])
    skipped = turn.catalog.expand(turn.named)
    if goal is None or goal.course_id in skipped:
        return None
    clauses = [c for c in goal.clauses if skipped & c.course_ids()]
    if not clauses:
        return None
    strict = [c for c in clauses if not c.course_ids() - skipped]
    if strict:
        lead = f"No: **{goal.course_id}** requires {requirements(strict)}, and the catalog gives no other way in."
    else:
        lead = f"Yes: for **{goal.course_id}** the catalog also accepts {listing(sorted(set().union(*(c.course_ids() for c in clauses)) - skipped), 'or')} in place of **{turn.named[0]}**."
    course = turn.catalog.get(turn.named[0])
    tail = f"**{turn.named[0]}** averages {gpa(course)}, so give it a lighter semester." if strict and course and (course.gpa or 4) < 3.3 else ""
    return say(turn, "requires", [lead, tail], [goal], goal.course_id)


def goes_deeper(session: Session, turn: Turn) -> Reply | None:
    """"Which one goes deeper into approximation algorithms?"."""
    match = re.search(r"\b(?:deeper|further|more depth|more detail)\b\s*(?:into|on|in|with)\s+(.+?)\W*$", turn.text, re.I)
    shown = known_courses(turn, turn.named or turn.context.courses[:4])
    if match is None or not shown:
        return None
    subject = match.group(1).strip()
    stem = re.compile(rf"\b{re.escape(subject.rstrip('s'))}", re.I)
    absent = [i for i in turn.named if turn.catalog.get(i) is None]
    fits = [c for c in shown if stem.search(f"{c.title}. {c.description}")]
    elsewhere = [c for c in turn.catalog.courses.values() if c.is_ordinary and c not in shown and stem.search(c.title)][:2]
    if not fits and not elsewhere:
        return None
    lines = [f"**{fits[0].course_id}** is the best match I can see: its catalog text names {subject}." if fits else f"None of their catalog texts names {subject}."]
    lines += [f"- {named(c)}: {answers.overview(c, 220)}" for c in shown]
    if elsewhere:
        lines.append(f"For a whole course on it, look at {listing(f'**{c.course_id}** ({c.title})' for c in elsewhere)}.")
    if absent:
        lines.append(f"{listing(absent)} {'is' if len(absent) == 1 else 'are'} not in my data, so I can't compare {'it' if len(absent) == 1 else 'them'}.")
    return say(turn, "covers", lines, shown, fits[0].course_id if fits else "")


def for_other_subject(session: Session, turn: Turn) -> Reply | None:
    """"Same thing but for CS": the last list with the other department."""
    side = re.search(r"\b(ece|cs)\b", turn.text, re.I)
    if side is None or not turn.context.selection or turn.context.kind != "list" or turn.named:
        return None
    turn.context.selection.subject = side.group(1).upper()  # type: ignore[assignment]
    turn.context.selection.excluded, turn.context.courses = [], []
    from app.services.advisor import lists  # the list module also imports helpers above

    found = lists.select(session, turn, turn.context.selection)
    return lists.show(turn, turn.context.selection, found) if found else lists.nothing(session, turn, turn.context.selection)


def needed_for_goal(session: Session, turn: Turn) -> Reply | None:
    """"Do I really need CS 225 for web dev jobs?"."""
    goal = find_goal(turn.text)
    course = turn.catalog.get(turn.named[0]) if len(turn.named) == 1 else None
    if goal is None or course is None:
        return None
    core = known_courses(turn, list(goal.core))
    leads = [c for c in core if c != course and course.course_id in courses_needed(turn.catalog, c.course_id, turn.done_set - {course.course_id}, course.department)]
    if course in core or leads:
        lead = f"I'd take it. No employer checks for **{course.course_id}**, but for {goal.label} it matters here"
        lead += f": {listing(f'{c.course_id} ({c.title})' for c in leads[:3])} {'needs' if len(leads) == 1 else 'need'} it first." if leads else ": it is one of the closest courses to that work."
    else:
        lead = f"Not that I can see: none of the courses I'd pick for {goal.label} ({listing(c.course_id for c in core[:3])}) builds on **{course.course_id}**."
    return say(turn, "advice", [lead, f"It covers: {answers.overview(course, 220)}", "I only have course data, so ask people in that job what they use day to day."], [course], course.course_id)


def weak_at(session: Session, turn: Turn) -> Reply | None:
    """"Is CS 418 a good idea if I'm bad at linear algebra?"."""
    match = re.search(r"\b(?:bad|weak|terrible|awful|not (?:good|great)|suck|rusty) (?:at|in|on|with) (.+?)(?=[?.!,]|$)", turn.text, re.I)
    course = turn.catalog.get(turn.named[0]) if len(turn.named) == 1 else None
    topics = find_topics(match.group(1)) if match else []
    if match is None or course is None:
        return None
    subject = match.group(1).strip()
    listed = subject.lower() in (requirements(course.clauses) or "").lower() or any(topic_score(course, t) for t in topics)
    if not listed:
        return None
    lines = [f"I'd wait: **{course.course_id}** builds on {subject}, so being weak there would hurt from the start."]
    lines.append(f"Prerequisites: {readiness(turn.catalog, course, turn.done_set)}. It averages {gpa(course)}.")
    others = [c for i in turn.context.courses if (c := turn.catalog.get(i)) and c != course and subject.lower() not in requirements(c.clauses).lower() and not any(topic_score(c, t) for t in topics)]
    ready = [c for c in others if turn.catalog.is_open(c, turn.done_set)] or others
    if ready:
        lines.append(f"From what we looked at, **{ready[0].course_id}** ({ready[0].title}) doesn't list it, so start there and refresh {subject} meanwhile.")
    return say(turn, "advice", lines, [course, *ready[:1]], course.course_id)


def already_took_topic(session: Session, turn: Turn) -> Reply | None:
    """"I already took databases": that course on screen is done."""
    match = re.search(r"\balready (?:took|taken|did|done|had) ([a-z ]+?)(?= actually| too| though|[.,!?]|$)", turn.text, re.I)
    topics = find_topics(match.group(1)) if match else []
    if turn.named or not topics or turn.context.kind != "list" or turn.context.selection is None:
        return None
    pool = known_courses(turn, turn.context.courses) + sorted(turn.catalog.courses.values(), key=lambda c: -c.students)
    course = next((c for c in pool if match and match.group(1).strip().lower().rstrip("s") in c.title.lower()), None)
    if course is None:
        return None
    from app.services.advisor import lists

    turn.done_set |= turn.catalog.expand([course.course_id])
    limits = turn.context.selection
    limits.excluded = [*dict.fromkeys([*limits.excluded, *turn.context.courses, *turn.catalog.expand([course.course_id])])][-60:]
    found = lists.select(session, turn, limits)
    reply = lists.show(turn, limits, found, f"I'll count **{course.course_id}** ({course.title}) as done. What else fits:") if found else lists.nothing(session, turn, limits)
    return reply


_SHAPES: tuple[tuple[str, Callable[[Session, Turn], Reply | None]], ...] = (
    (r"\b(?:gpa|average|grades?|students|enrollment)\b.*\b(?:each|every|per|by) (?:term|semester|spring|fall|summer)\b", term_table),
    (r"\b(?:lower|higher|better|worse|easier|harder)\b.*\bor\b.*\b(?:most recent|latest|last) (?:spring|fall)\b", same_term),
    (r"\bfrom the (?:fall|spring|summer|year|one) before\b|\b(?:up|down) from the (?:year|fall|spring) before\b", from_the_one_before),
    (r"\b(?:below|above|under|over|beat)\b.*\b(?:class |the )?average\b", against_average),
    (r"\b(?:assum\w+|suppos\w+|if|say) (?:it|that|they) (?:does |do |did )?counts?\b", if_it_counts),
    (r"\b(?:which|what)\b.*\b(?:classes|courses)\b.*\b(?:accepts?|takes?|allows?)\b.*\b[A-Z]{2,4} \d{3}\b.*\b(?:as|for|prereq\w*|requirement)\b", accepts),
    (r"\b(?:which|what|any) (?:ece|cs)\b.*\b(?:course|class)(?:es|s)?\b.*\b(?:needs?|requires?|lists?) (?:it|that|this|(?:MATH|STAT|PHYS|IE) \d{3})\b", accepts),
    (r"\b(?:skip|avoid|get around|dodge)\b", skip_on_the_way),
    (r"\b(?:deeper|more depth|more detail)\b", goes_deeper),
    (r"\bsame (?:thing|question|list|search)?\b.{0,12}\b(?:for|with|in) (?:ece|cs)\b|^\W*(?:and |now )?for (?:ece|cs)\W*$", for_other_subject),
    (r"\b(?:do|would) i (?:really |actually |even )?need\b.*\bfor\b", needed_for_goal),
    (r"\bif i(?:'?m| am) (?:really |kinda |pretty )?(?:bad|weak|terrible|awful|not good|not great|rusty)\b", weak_at),
    (r"\balready (?:took|taken|did|done|had)\b", already_took_topic),
)


def answer(session: Session, turn: Turn) -> Reply | None:
    for pattern, function in _SHAPES:
        if re.search(pattern, turn.text, re.I) and (reply := function(session, turn)):
            return reply
    return None
