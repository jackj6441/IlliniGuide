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


def _subject(turn: Turn) -> CourseFacts | None:
    """The course the question is about, if there is exactly one."""
    if len(turn.named) > 1:
        return None
    course_id = turn.one()
    if course_id is None and turn.just_taken and not (find_direction(turn.text) or turn.has("next|what|which")):
        course_id = turn.just_taken[-1]
    return turn.catalog.get(course_id) if course_id else None


def _reply(kind: str, course: CourseFacts, *lines: str) -> Reply:
    return about_courses(kind, "\n".join(line for line in lines if line), [course.course_id])


# --- grades and enrollment by term ----------------------------------------


def by_term(turn: Turn) -> Reply | None:
    course = _subject(turn)
    if course is None:
        return None
    asks_size = turn.has("how many (?:students|people)|enrollment|enrolled|class sizes?|how big|how large")
    term = _TERM.search(turn.text)
    if term and (asks_size or turn.has("gpas?|grades?|average")):
        season, year = (term.group(1), term.group(2)) if term.group(1) else (term.group(4), term.group(3))
        code = f"{year}-{_CODES[season.lower()]}"
        found = next((item for item in course.terms if item.term == code), None)
        if found is None:
            return _reply("grades_by_term", course, f"I have no grade records for **{course.course_id}** in {term_name(code)}.", _range(course))
        return _reply(
            "grades_by_term", course,
            f"In {term_name(code)}, **{course.course_id}** had {found.students:,} graded students and an average GPA of {found.gpa:.2f}.",
        )
    trend = turn.has(
        r"over time|over the years|trend\w*|changed?|chang(?:es|ing)|go(?:ing|ne)? (?:up|down)|"
        r"(?:up or down)|since 20\d\d|each (?:term|semester|year)|per (?:term|semester|year)|every (?:term|semester|year)|"
        r"by (?:term|semester|year)|history|improv\w+|getting (?:harder|easier)"
    )
    extreme = turn.has("which (?:semester|term|year)|what (?:semester|term|year)|when was") and turn.has(
        "highest|lowest|best|worst|easiest|hardest|most|fewest|biggest"
    )
    if not (trend or extreme or asks_size):
        return None
    if not course.terms:
        return _reply("grades_by_term", course, f"No grade data is published for **{course.course_id}**.")
    regular = list(course.regular_terms)
    if extreme:
        return _extreme(turn, course, regular, asks_size)
    if asks_size and not trend:
        recent = regular[-4:]
        return _reply(
            "grades_by_term", course,
            f"**{course.course_id}** had {recent[-1].students:,} graded students in {term_name(recent[-1].term)}, "
            f"and {course.students:,} in total since {term_name(course.terms[0].term)}.",
            *(f"- {term_name(item.term)}: {item.students:,}" for item in reversed(recent)),
            "Graded students are close to, but not exactly, enrollment.",
        )
    first, last = regular[0], regular[-1]
    if asks_size or (turn.has("students|people") and not turn.has("gpas?|grades?")):
        change = last.students - first.students
        lead = f"**{course.course_id}** went from {first.students:,} graded students in {term_name(first.term)} to {last.students:,} in {term_name(last.term)}"
        lead += " (up)." if change > 0 else " (down)." if change < 0 else "."
    else:
        low, high = min(regular, key=lambda i: i.gpa), max(regular, key=lambda i: i.gpa)
        change = last.gpa - first.gpa
        word = "Up" if change >= 0.1 else "Down" if change <= -0.1 else "About the same"
        lead = (
            f"{word} overall: the average GPA of **{course.course_id}** was {first.gpa:.2f} in {term_name(first.term)} "
            f"and {last.gpa:.2f} in {term_name(last.term)}. The lowest was {low.gpa:.2f} ({term_name(low.term)}) and the "
            f"highest {high.gpa:.2f} ({term_name(high.term)})."
        )
    rows = [f"- {term_name(i.term)}: GPA {i.gpa:.2f}, {i.students:,} students" for i in regular]
    return _reply("grades_by_term", course, lead, *rows, "Summer and winter terms are left out." if len(regular) < len(course.terms) else "")


def _extreme(turn: Turn, course: CourseFacts, regular: list[TermGrades], size: bool) -> Reply:
    lowest = turn.has("lowest|worst|hardest|fewest")
    by_size = size or turn.has("biggest|most students|fewest students")
    ranked = sorted(regular, key=lambda i: i.students if by_size else i.gpa, reverse=not lowest)
    top = ranked[0]
    what = "the most students" if by_size else "the highest average GPA"
    if lowest:
        what = "the fewest students" if by_size else "the lowest average GPA"
    value = f"{top.students:,} students" if by_size else f"{top.gpa:.2f}, {top.students:,} students"
    rest = ", ".join(
        f"{term_name(i.term)} ({i.students:,})" if by_size else f"{term_name(i.term)} ({i.gpa:.2f})" for i in ranked[1:3]
    )
    return _reply(
        "grades_by_term", course,
        f"**{term_name(top.term)}** had {what} in **{course.course_id}**: {value}.",
        f"Next: {rest}." if rest else "",
    )


def _range(course: CourseFacts) -> str:
    if not course.terms:
        return "No grade data is published for it."
    return f"My records run from {term_name(course.terms[0].term)} to {term_name(course.terms[-1].term)}."


def offered(turn: Turn) -> Reply | None:
    course = _subject(turn)
    season = _SEASON.search(turn.text)
    asks = turn.has("offered|available|run|runs|usually|taught|being cancell?ed|cancell?ed|discontinued|when (?:can|is)|going away|removed")
    if course is None or not asks or turn.has("eligible|credits?"):
        return None
    terms = [item.term for item in course.terms]
    cancelled = turn.has("cancell?ed|discontinued|going away|removed")
    schedule = "I don't have the class schedule; check the UIUC Course Explorer (see the source link)."
    if cancelled:
        ran = f"It has grade records up to {term_name(terms[-1])}." if terms else ""
        return _reply("offered", course, f"I can't confirm that: I have no information about future schedules for **{course.course_id}**.",
                      f"{ran} It is in the current catalog. Check Course Explorer or ask the department.")
    if season is None or not terms:
        return None
    code = _CODES[season.group(1).lower()]
    ran = [item[:4] for item in terms if item.endswith(code)]
    years = sorted({item[:4] for item in terms})
    name = season.group(1).capitalize()
    if not ran:
        lead = f"Probably not: no {name} term of **{course.course_id}** appears in grade records since {years[0]}."
    elif len(ran) >= len(years) - 1:
        lead = f"Very likely: **{course.course_id}** has grade records for {name} in {listing(ran)}."
    else:
        lead = f"Sometimes: **{course.course_id}** has grade records for {name} in {listing(ran)}, but not every year."
    extra = "My data doesn't say who teaches it." if turn.has("who|professor|instructor|teaches") else ""
    return _reply("offered", course, lead, extra, schedule)


# --- what needs this course ------------------------------------------------


def unlocks(turn: Turn) -> Reply | None:
    """"What even needs it later?", "which courses use CS 341 as a prerequisite?"."""
    if not turn.has(
        r"needs? (?:it|this|that)|(?:what|which)(?: \w+){0,4} (?:need|needs|require|requires|use|uses)(?: \w+ \d+)? |"
        r"unlocks?|open(?:s)? up|leads? to|as a prerequisites?|comes? (?:next|after)|(?:what|which)(?: \w+){0,6} after|"
        r"after (?:that|those|them) what|(?:is|are) (?:it|this|that) needed|for later"
    ) or turn.has("what do i (?:still )?need|what does .* need"):
        return None
    if find_direction(turn.text) and not turn.points_back:
        return None  # "what's next for AI infrastructure?" is a recommendation
    group = turn.context.courses if turn.context.kind == "courses" or turn.has("those|these|them") else []
    ids = turn.named[:1] or turn.just_taken or (group if turn.has("those|these|them") else turn.context.focus or group)
    known = [item for item in ids if turn.catalog.get(item)]
    return unlocked_by(turn, known) if known else None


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

_JUDGE = r"hard|difficult|tough|bad|easy|scary|brutal|impossible|suicide|going to (?:die|fail)|cooked|worth it|manageable|survive|worry|worried|struggl\w+"


def one_fact(turn: Turn) -> Reply | None:
    course = _subject(turn)
    if course is None:
        return None
    name = f"**{course.course_id}**"
    done = turn.done_set
    if turn.has("cross-?listed|(?:ece|cs) version|version of it|same (?:class|course) (?:as|in)|have a version"):
        if course.aliases:
            return _reply("cross_listing", course, f"Yes: {name} is the same class as {bold(course.aliases)}. You can only take one of them.")
        return _reply("cross_listing", course, f"No, the catalog doesn't list {name} under another ECE or CS number.")
    if turn.has("credits?|credit hours?") and turn.has("grad\\w*|undergrad\\w*|extra|3|4|4th|fourth"):
        hours = re.search(r"\d[^.]*undergraduate hours?\.?[^.]*(?:graduate hours?\.?|No graduate credit\.?)?", course.description, re.I)
        text = credit_text(course) or (hours.group().strip() if hours else course.credit_hours or "not listed")
        extra = "What the extra hour requires isn't in my data; the instructor or syllabus will say." if turn.has("extra|4th|fourth") else ""
        return _reply("credits", course, f"{name}: {text}", extra)
    if turn.has("(?:need|require|have to know|know|without|any) (?:any )?(?:physics|calculus|math|programming|coding|circuits?|experience|prerequisites?)|do i need .* (?:for|before) (?:it|that|this|\\w+ \\d+)"):
        return _background(turn, course)
    if turn.has("skip|test out|waive|waiver|proficiency|place out|ap credit"):
        return _reply(
            "advice", course,
            f"I can't tell: placement and waiver rules for {name} aren't in my data. Ask your department's advising office before you skip it.",
            f"To judge what you'd miss, it covers: {summary(course)}",
            why_it_matters(turn, course),
        )
    if turn.has("drop (?:it|this|that|the class)|should i drop|withdraw"):
        return _reply(
            "advice", course,
            f"I can't decide that for you, but here is what depends on {name}.",
            why_it_matters(turn, course),
            _difficulty(course),
            "Before dropping, talk to the instructor and your advisor, and check the drop deadline and your credit load.",
        )
    if turn.has("(?:do|did|doing|done) (?:bad|badly|poorly)|fail(?:ed)?|bombed|got (?:a|an) [b-f][+-]?|minimum grade|grade (?:do i need|requirement)|with (?:a|an) [b-f]"):
        return _after_bad_grade(turn, course)
    if turn.has("hours (?:a|per|each) week|how many hours|workload|time consuming|how much (?:time|work)|homework"):
        return _reply(
            "workload", course,
            f"I have no workload data for {name}, so I can't give hours per week.",
            f"What I do know: it is {course.credit_hours or 'of unlisted credit'}. {_difficulty(course)}",
            "Students who took it, or the course website, can tell you about weekly work.",
        )
    if turn.has("why|what (?:is|even is) .{0,20}for|what is the point|do i (?:really |actually |even )?need (?:it|to (?:take|know))|what .{0,12}learn|useful"):
        return _reply("purpose", course, f"{name} ({course.title}): {summary(course)}", why_it_matters(turn, course))
    if turn.has(_JUDGE):
        return _judge(turn, course)
    if turn.has("(?:do|am|will) i (?:have|meet|ready|be ready)|can i take|am i (?:ready|eligible)|meet|qualify") and (not turn.named or turn.done) and not turn.has("what|which|classes|courses"):
        return eligibility(turn, course)
    return None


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


def _background(turn: Turn, course: CourseFacts) -> Reply | None:
    name = f"**{course.course_id}**"
    word = re.search(r"physics|calculus|math|programming|coding|circuits?|experience", turn.text, re.I)
    if word is None:
        return None
    wanted = word.group().lower()
    subjects = {"physics": ("PHYS",), "calculus": ("MATH",), "math": ("MATH", "STAT")}.get(wanted, ("ECE", "CS"))
    needs = [c for c in course.clauses if any(item.split()[0] in subjects for item in c.course_ids())]
    if needs:
        have = "you still need it" if turn.done and turn.catalog.unmet(course, turn.done_set) else "it is listed"
        lead = f"Yes. {name} lists {requirements(needs)} as a prerequisite, and {have}." if turn.done else f"Yes. {name} lists {requirements(needs)} as a prerequisite."
    elif not course.clauses:
        lead = f"No. {name} lists no required courses, so no {wanted} course is needed first."
    else:
        lead = f"No {wanted} course is listed for {name}. It needs {requirements(course.clauses)}."
    return _reply("background", course, lead, f"What it covers: {summary(course)}")


def _after_bad_grade(turn: Turn, course: CourseFacts) -> Reply:
    target = next((item for item in turn.named if item != course.course_id), course.course_id)
    earlier = [item for item in [*turn.just_taken, *turn.context.focus] if item != target]
    facts = turn.catalog.get(target) or course
    before = next((i for i in earlier if any(i in c.course_ids() for c in facts.clauses)), None)
    lead = (
        f"**{facts.course_id}** lists **{before}** as a prerequisite, but the catalog text gives no minimum grade."
        if before
        else f"The catalog text for **{facts.course_id}** gives no minimum grade for its prerequisites."
    )
    return _reply(
        "advice", facts, lead + " Your program may have its own rule, so ask an advisor.",
        _difficulty(facts),
        f"A weak grade isn't the end: review the topics {facts.course_id} builds on before it starts, and use office hours early.",
    )


def why_it_matters(turn: Turn, course: CourseFacts) -> str:
    after = [item for item in turn.catalog.dependents(course.course_id) if item.is_ordinary and item.number < 500]
    if not after:
        return "No other undergraduate ECE/CS course lists it as a prerequisite."
    top = [f"{item.course_id} ({item.title})" for item in after[:4]]
    rest = f", and {len(after) - 4} more" if len(after) > 4 else ""
    return f"It leads to {listing(top) if not rest else ', '.join(top) + rest}."


def _difficulty(course: CourseFacts) -> str:
    if course.gpa is None:
        return "No grades are published for it."
    level = "low" if is_hard(course) else "fairly high" if course.gpa >= 3.6 else "moderate"
    return f"Its average GPA is {course.gpa:.2f} over {course.students:,} students, which is {level}."


def _judge(turn: Turn, course: CourseFacts) -> Reply:
    name = f"**{course.course_id}**"
    if course.gpa is None:
        verdict = f"I can't say: no grades are published for {name}."
    elif course.gpa < 2.9:
        verdict = f"It is one of the tougher ones: {name} averages {gpa(course)} over {course.students:,} students."
    elif is_hard(course):
        verdict = f"Harder than most, but not extreme: {name} averages {gpa(course)} over {course.students:,} students."
    elif course.gpa < 3.6:
        verdict = f"By grades it is about average: {name} averages {gpa(course)} over {course.students:,} students."
    else:
        verdict = f"By grades it is on the easier side: {name} averages {gpa(course)} over {course.students:,} students."
    regular = course.regular_terms
    recent = ""
    if len(regular) >= 4 and course.gpa is not None:
        last = regular[-1]
        if last.gpa - course.gpa >= 0.08:
            recent = f"It has been kinder lately ({last.gpa:.2f} in {term_name(last.term)})."
        elif course.gpa - last.gpa >= 0.08:
            recent = f"It was lower recently ({last.gpa:.2f} in {term_name(last.term)})."
    worth = why_it_matters(turn, course) if turn.has("worth|cooked|bad|scared|worr\\w+") else ""
    comfort = "You're not alone in finding it hard." if turn.has("cooked|always this|struggl\\w+|dying|drowning|failing") else ""
    enrolled = turn.has("cooked|i'm (?:in|taking)|currently|dying in|struggling in|failing")
    ready = "" if enrolled else f"- Prerequisites: {readiness(turn.catalog, course, turn.done_set)}."
    return _reply(
        "difficulty", course, " ".join(p for p in (verdict, recent, comfort) if p), worth,
        f"- Covers: {summary(course)}", ready,
        GPA_NOTE,
    )
