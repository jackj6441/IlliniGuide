"""Answers that weigh options, look at terms, or are not in the data."""

from __future__ import annotations

import re

from sqlalchemy.orm import Session

from app.services.advisor import answers, compare, lists, plan_edits, plans, single
from app.services.advisor.catalog import CourseFacts
from app.services.advisor.context import ConversationContext, Selection
from app.services.advisor.goals import find_goal, goal_by_key, goal_of
from app.services.advisor.language import Turn, read_limits, without_dislikes
from app.services.advisor.needs import subject_in
from app.services.advisor.phrases import (
    GPA_NOTE, Reply, about_courses, bold, fact_line, gpa, listing, named, readiness, requirements, term_name,
)
from app.services.advisor.planning import HARD_GPA, is_hard
from app.services.advisor.targets import courses_of, described, flagship, main_course, options_of
from app.services.advisor.topics import TOPICS, find_topics, topic_label, topic_score
from app.services.tools.directions import find_direction

_CODES = {"spring": "sp", "summer": "su", "fall": "fa", "autumn": "fa", "winter": "wi"}
_TERM = re.compile(r"\b(spring|summer|fall|autumn|winter)\b(?:\s*(?:of\s*)?(20\d\d))?|\b(20\d\d)\s*(spring|summer|fall|autumn|winter)\b", re.I)


def _reply(turn: Turn, kind: str, lines: list[str], ids: list[str], focus: list[str] | None = None) -> Reply:
    reply = about_courses(kind, "\n".join(line for line in lines if line), ids, focus)
    return answers.keep_context(turn, reply, focus)


# --- weighing options ------------------------------------------------------


def _options(turn: Turn) -> list[CourseFacts]:
    """Courses to weigh, or the courses that satisfy "a stats class"."""
    subject = subject_in(turn.text)
    if subject and not turn.named and turn.has(r"class|course|one"):
        focus = main_course(turn)
        accepted = {i for clause in (focus.clauses if focus else ()) for i in clause.course_ids()} & subject[1]
        found = [c for i in sorted(accepted) if (c := turn.catalog.get(i)) and c.is_ordinary]
        if found:
            return turn.catalog.merge_cross_listed(found)
    return options_of(turn)


def rank(session: Session, turn: Turn) -> Reply | None:
    if turn.has("math\\w*|theor\\w*|coding|programming|proofs?"):
        return answers.covers(session, turn)
    shown = _options(turn)
    if turn.context.kind != "courses" and not turn.named:
        shown = [c for i in turn.context.courses if (c := turn.catalog.get(i))]
    if len(shown) < 2:
        return difficulty_or_none(session, turn)
    if turn.has("recent(?:ly)?|latest|last (?:offered|taught)"):
        dated = sorted((c for c in shown if c.terms), key=lambda c: (c.terms[-1].term[:4], "wi sp su fa".index(c.terms[-1].term[-2:])), reverse=True)
        if not dated:
            return None
        last = dated[0].terms[-1].term
        top = [c for c in dated if c.terms[-1].term == last]
        lines = [f"{bold(c.course_id for c in top)}: grade records up to {term_name(last)}."]
        lines += [f"- {named(c)}: last record {term_name(c.terms[-1].term)}" for c in dated]
        none = [c.course_id for c in shown if not c.terms]
        lines.append(f"No records at all for {listing(none)}." if none else "")
        lines.append("Small sections are left out of the grade data, so a class can run without a record.")
        return _reply(turn, "pick_course", lines, [c.course_id for c in shown], [top[0].course_id])
    if turn.has("credits?|hours") and not turn.has("workload|week"):
        ranked = sorted(shown, key=lambda c: c.credits or (9, 9), reverse=turn.has("most|highest"))
        lines = [f"**{ranked[0].course_id}** ({ranked[0].credit_hours})."] + [f"- {named(c)}: {c.credit_hours or 'not listed'}" for c in ranked]
        return _reply(turn, "pick_course", lines, [c.course_id for c in ranked])
    term = term_of(turn, shown)
    if term:
        return term_stats(session, turn)
    # "Which of those has 50+ students and the best GPA": filter, then rank.
    limits, _ = read_limits(turn)
    if limits.min_students:
        shown = [c for c in shown if c.students >= (limits.min_students or 0)] or shown
    low = turn.has("low\\w*|worst|hard\\w*|least|smallest|toughest")
    return lists.rank_shown(turn, shown, False, "low" if low else "high") if len(shown) > 1 else None


def difficulty_or_none(session: Session, turn: Turn) -> Reply | None:
    return answers.difficulty(session, turn) if main_course(turn) else None


def harder(session: Session, turn: Turn) -> Reply | None:
    shown = _options(turn)
    if len(shown) < 2:
        return difficulty_or_none(session, turn)
    if turn.has("math"):
        return answers.covers(session, turn)
    if len(turn.named) == 1 and turn.has("hardest|easiest|toughest|worst"):
        return answers.difficulty(session, turn)  # "is 391 the hardest class here?"
    easy = turn.has("eas\\w+|light\\w*|chill\\w*|safe\\w*|best|better|gentl\\w+|simpl\\w+|least")
    if turn.done and easy and not turn.named:
        # An easy course the student cannot take is no help.
        ready = [c for c in shown if turn.catalog.is_open(c, turn.done_set)]
        if len(ready) >= 2:
            shown = ready
    return lists.rank_shown(turn, shown, False, "high" if easy else "low")


def choose(session: Session, turn: Turn) -> Reply | None:
    if turn.has("swap|replace") and turn.context.courses:
        return plan_edit(session, turn)
    if turn.has("both|together|same time|same semester|at once") and not turn.has("either|which|or just"):
        return together(session, turn)
    shown = _options(turn)[:4]
    if len(shown) > 2 and not turn.named and len(turn.mentioned) >= 2 and turn.has("which (?:one|should|do)|either"):
        shown = [c for i in turn.mentioned[-2:] if (c := turn.catalog.get(i))]
    if not turn.named and turn.has("instead|else") and (turn.topics or goal_of(turn)):
        turn.context = turn.context.model_copy(update={"kind": "courses"})
        return find(session, turn)
    if len(shown) < 2 and (turn.topics or find_direction(turn.text) or goal_of(turn)):
        return find(session, turn)
    if len(shown) < 2:
        return answers.about(session, turn) if turn.has("worth") else None
    outside = [i for i in turn.named if turn.catalog.get(i) is None]
    if outside:
        return answers.difference(session, turn)
    if turn.has("order|first|before") and any(answers.clauses_with(b, {a.course_id}) for a in shown for b in shown if a is not b):
        return plans.order_of(turn, [c.course_id for c in shown])
    return compare.choose_from(turn, shown)


def _pair(turn: Turn) -> list[str]:
    """"Both": the two on screen, or the two the student named last."""
    if len(turn.context.courses) == 2:
        return turn.context.courses
    named = [i for i in turn.mentioned if turn.catalog.get(i)]
    return named[-2:] if len(named) >= 2 else turn.context.courses[-2:]


def together(session: Session, turn: Turn) -> Reply | None:
    if turn.has("(?:each|every|per) (?:term|semester)|schedule look") and turn.context.courses and not turn.named:
        return plan(session, turn)
    ids = list(dict.fromkeys(turn.named))
    if len(ids) == 1:
        beside = turn.mentioned[::-1] if turn.context.kind == "list" and turn.has("with (?:it|that|them)|too|also") else []
        ids = [*[i for i in [*beside, *turn.context.focus, *turn.context.courses] if i not in ids and i not in turn.done_set][:1], *ids]
    elif not ids:
        picked = turn.ordinal
        ids = picked if len(picked) > 1 else _pair(turn) if turn.has("both|2") else turn.context.courses[:4]
    chosen = [c for i in ids if (c := turn.catalog.get(i))][:5]
    if len(chosen) < 2:
        return difficulty_or_none(session, turn)
    return compare.share_a_semester(turn, chosen)


def alongside(session: Session, turn: Turn) -> Reply | None:
    """What to pair with a course: open now, and easier when it is hard."""
    if turn.has("unlocks?|opens? up|leads? to"):
        return answers.unlocks(session, turn)
    main = main_course(turn)
    if main is None:
        return None
    if turn.has("instead") and turn.catalog.unmet(main, turn.done_set) and not turn.named:
        turn.context = ConversationContext()  # not with it, but in its place
        return next_steps(session, turn)
    selection, _ = read_limits(turn)
    selection.open_only, selection.excluded = True, [main.course_id]
    direction = find_direction(turn.text)
    selection.direction = direction
    selection.order, selection.limit = "enrollment" if not direction else "fit", 60
    found = [c for c in lists.select(session, turn, selection) if c.number < 500 and c.gpa is not None]
    # Not a step back: someone with CS 225 does not want an entry course.
    top = max((c.number // 100 for i in turn.done if (c := turn.catalog.get(i))), default=1)
    most = max(top, main.number // 100) + 1
    found = [c for c in found if (c.number // 100 >= top - 1 or not turn.done) and c.number // 100 <= most]
    if is_hard(main):
        found = [c for c in found if not is_hard(c)] or found
    found.sort(key=lambda c: (c.department != main.department, -c.students))
    found = found[:4]
    if not found:
        return _reply(turn, "pick_course", [f"Nothing else in ECE/CS is open to you yet besides what you'd take with **{main.course_id}**. A math, physics or general education course is a good partner."], [main.course_id])
    why = "it is a hard one, so pair it with something that grades higher" if is_hard(main) else "these balance well with it"
    lines = [f"With **{main.course_id}** (average GPA {gpa(main)}), {why}. Open to you:"]
    lines += [fact_line(turn.catalog, c, turn.done_set) for c in found]
    ids = [c.course_id for c in found]
    selection.limit = 5
    return Reply("pick_course", "\n".join(lines), ids, lists.list_context(ids, selection))


# --- terms -----------------------------------------------------------------


def term_of(turn: Turn, courses: list[CourseFacts]) -> str | None:
    """The term asked about, as "2024-sp"."""
    match = _TERM.search(turn.text)
    if match is None:
        if turn.has("last (?:semester|term)|most recent|latest|this year|last year"):
            terms = [c.regular_terms[-1].term for c in courses if c.terms]
            return max(terms, key=lambda t: (t[:4], t[-2:] == "fa")) if terms else None
        return None
    season = (match.group(1) or match.group(4)).lower()
    year = match.group(2) or match.group(3)
    code = _CODES[season]
    if year is None:
        years = [t.term[:4] for c in courses for t in c.terms if t.term.endswith(code)]
        year = max(years) if years else None
    return f"{year}-{code}" if year else None


def term_stats(session: Session, turn: Turn) -> Reply | None:
    courses = courses_of(turn)
    if not courses:
        return answers.other_department(session, turn)
    terms = [f"{b or c}-{_CODES[(a or d).lower()]}" for a, b, c, d in _TERM.findall(turn.text) if b or c]
    if len(dict.fromkeys(terms)) >= 2 and len(courses) <= 2:  # "fall 2024 versus fall 2025"
        lines = []
        for course in courses:
            rows = {t.term: t for t in course.terms}
            got = [rows[t] for t in dict.fromkeys(terms) if t in rows]
            if len(got) >= 2:
                got.sort(key=lambda t: (t.term[:4], ("sp", "su", "fa").index(t.term[-2:])))
                gap, more = got[-1].gpa - got[0].gpa, got[-1].students - got[0].students
                if turn.has("students?|people|enrollment|how many"):
                    lines.append(f"**{course.course_id}** had {got[-1].students:,} graded students in {term_name(got[-1].term)} and {got[0].students:,} in {term_name(got[0].term)}: {abs(more):,} {'more' if more >= 0 else 'fewer'} in the later term.")
                lines.append(f"**{course.course_id}**: average GPA {got[0].gpa:.2f} in {term_name(got[0].term)} and {got[-1].gpa:.2f} in {term_name(got[-1].term)}, so {'about the same' if abs(gap) < 0.05 else 'it went up' if gap > 0 else 'it went down'}.")
            lines += [f"- {term_name(t)}, {course.course_id}: {f'{rows[t].gpa:.2f}, {rows[t].students:,} graded students' if t in rows else 'no grade record'}" for t in dict.fromkeys(terms)]
            if len(got) < 2 and course.terms:
                last = course.terms[-1]
                lines.append(f"The latest record of {course.course_id} is {term_name(last.term)}: {last.gpa:.2f}, {last.students:,} students. It averages {gpa(course)} overall.")
        return _reply(turn, "grades_by_term", lines, [c.course_id for c in courses])
    extreme = turn.has("highest|lowest|best|worst|easiest|hardest|most|fewest|biggest|smallest|max|min|peak")
    term = term_of(turn, courses)
    if len(courses) == 1:
        course = courses[0]
        if not course.terms:
            return _reply(turn, "grades_by_term", [f"No grade data is published for **{course.course_id}**. Small sections are withheld for student privacy."], [course.course_id])
        if extreme and not (term and re.search(r"20\d\d", turn.text)):
            return _extreme(turn, course)
        if term is None:
            return trend(session, turn)
        row = next((t for t in course.terms if t.term == term), None)
        if row:
            compared = f" That is {'above' if row.gpa > (course.gpa or 0) else 'below'} its overall average of {gpa(course)}." if abs(row.gpa - (course.gpa or 0)) >= 0.05 else ""
            return _reply(turn, "grades_by_term", [f"In {term_name(term)}, **{course.course_id}** had {row.students:,} graded students and an average GPA of {row.gpa:.2f}.{compared}"], [course.course_id])
        near = sorted(course.terms, key=lambda t: (abs(int(t.term[:4]) - int(term[:4])), t.term[-2:] != term[-2:]))[:2]
        early = " My grade data starts in 2021." if term[:4] < "2021" else ""
        return _reply(turn, "grades_by_term", [
            f"I have no grade record for **{course.course_id}** in {term_name(term)}.{early}",
            f"The closest: {listing(f'{term_name(t.term)} ({t.gpa:.2f}, {t.students:,} students)' for t in near)}. Overall it averages {gpa(course)}.",
        ], [course.course_id])
    ids = [c.course_id for c in courses]
    if term is None:
        return lists.rank_shown(turn, courses, False, "high")
    rows = {c.course_id: next((t for t in c.terms if t.term == term), None) for c in courses}
    ranked = sorted((c for c in courses if rows[c.course_id]), key=lambda c: -rows[c.course_id].gpa)  # type: ignore[union-attr]
    lead = f"In {term_name(term)}, **{ranked[0].course_id}** had the higher average GPA:" if len(ranked) > 1 else f"Grades in {term_name(term)}:"
    return _reply(turn, "grades_by_term", [lead, *answers.compare_terms([*ranked, *(c for c in courses if c not in ranked)], term)], ids, ids[:1] if not ranked else [ranked[0].course_id])


def _extreme(turn: Turn, course: CourseFacts) -> Reply:
    by_size = turn.has("students|people|biggest|smallest|enrollment|size|big|small|crowded|popular")
    low = turn.has("lowest|worst|hardest|fewest|smallest|min")
    ranked = sorted(course.regular_terms, key=lambda t: t.students if by_size else t.gpa, reverse=not low)
    top = ranked[0]
    what = {(True, False): "the most students", (True, True): "the fewest students", (False, False): "the highest average GPA", (False, True): "the lowest average GPA"}[(by_size, low)]
    lines = [f"**{term_name(top.term)}** had {what} in **{course.course_id}**: {top.gpa:.2f} average GPA, {top.students:,} students."]
    if len(ranked) > 1:
        lines.append(f"Next: {listing(f'{term_name(t.term)} ({t.gpa:.2f}, {t.students:,} students)' for t in ranked[1:3])}.")
    return _reply(turn, "grades_by_term", lines, [course.course_id])


def trend(session: Session, turn: Turn) -> Reply | None:
    if re.search(r"\b20\d\d\b", turn.text) and len(_TERM.findall(turn.text)) == 1 and not turn.has("since|from|over|changed?"):
        return term_stats(session, turn)
    courses = courses_of(turn)
    graded = [c for c in courses if c.terms]
    if not graded:
        return term_stats(session, turn) if courses else answers.other_department(session, turn)
    if len(graded) == 1 and turn.has("(?:highest|lowest|best|worst|biggest|smallest|most|fewest)"):
        return _extreme(turn, graded[0])
    if turn.has("summers?"):
        return _summer(turn, graded[0])
    lines = []
    size = turn.has("students|people|enrollment|bigger|smaller|size|popular|grow\\w*") and not turn.has("gpas?|grades?|easier|harder")
    for course in graded[:3]:
        regular = course.regular_terms
        first, last = regular[0], regular[-1]
        if size:
            word = "Up" if last.students > first.students * 1.1 else "Down" if last.students < first.students * 0.9 else "About the same"
            lines.append(f"{word}: **{course.course_id}** went from {first.students:,} graded students in {term_name(first.term)} to {last.students:,} in {term_name(last.term)}.")
        else:
            change = last.gpa - first.gpa
            word = "Up overall" if change >= 0.1 else "Down overall" if change <= -0.1 else "About the same overall"
            low, high = min(regular, key=lambda i: i.gpa), max(regular, key=lambda i: i.gpa)
            lines.append(
                f"{word}: the average GPA of **{course.course_id}** was {first.gpa:.2f} in {term_name(first.term)} and {last.gpa:.2f} in "
                f"{term_name(last.term)}. The lowest was {low.gpa:.2f} ({term_name(low.term)}), the highest {high.gpa:.2f} ({term_name(high.term)})."
            )
    if len(graded) == 1:
        lines += [f"- {term_name(t.term)}: GPA {t.gpa:.2f}, {t.students:,} students" for t in graded[0].regular_terms]
        if len(graded[0].regular_terms) < len(graded[0].terms):
            lines.append("Summer and winter terms are left out.")
    return _reply(turn, "grades_by_term", lines, [c.course_id for c in graded[:3]])


def _summer(turn: Turn, course: CourseFacts) -> Reply:
    summer = [t for t in course.terms if t.term.endswith("su")]
    name = f"**{course.course_id}**"
    if not summer:
        return _reply(turn, "grades_by_term", [f"I have no summer grade records for {name}, so I can't compare. Spring and fall average {gpa(course)}."], [course.course_id])
    mean = lambda rows: sum(t.gpa * t.students for t in rows) / max(1, sum(t.students for t in rows))  # noqa: E731
    warm, regular = mean(summer), mean(course.regular_terms)
    if turn.has("worse|harder|lower|tougher"):
        word = "By grades, yes" if regular - warm >= 0.1 else "By grades, no" if warm - regular >= 0.1 else "Not really"
    else:
        word = "Yes, a bit" if warm - regular >= 0.1 else "No, lower" if regular - warm >= 0.1 else "Not really"
    return _reply(turn, "grades_by_term", [
        f"{word}: summer sections of {name} average {warm:.2f}, against {regular:.2f} in spring and fall.",
        *(f"- {term_name(t.term)}: {t.gpa:.2f}, {t.students:,} students" for t in summer),
        "Summer classes are small and a different group of students takes them, so read this with care.",
    ], [course.course_id])


def offered(session: Session, turn: Turn) -> Reply | None:
    courses = courses_of(turn)
    if not courses:
        return answers.other_department(session, turn)
    match = _TERM.search(turn.text)
    if match is None and turn.has("good time|when (?:should|do|would|can|could) i|whens? (?:a|the) (?:good|best)|what about"):
        return _when_to_take(turn, courses[0])
    lines = []
    for course in courses[:4]:
        name = f"**{course.course_id}**"
        years: dict[str, list[str]] = {}
        for item in course.terms:
            years.setdefault(item.term[-2:], []).append(item.term[:4])
        if not years:
            lines.append(f"I can't tell for {name}: it has no grade records, which are my only sign of when a course ran.")
            continue
        span = sorted({t.term[:4] for t in course.terms})
        usual = listing(f"{word} ({', '.join(years[code])})" for word, code in (("spring", "sp"), ("summer", "su"), ("fall", "fa")) if code in years)
        if match:
            season = (match.group(1) or match.group(4)).lower()
            ran = years.get(_CODES[season], [])
            recent = [y for y in ran if int(y) >= int(span[-1]) - 1]
            word = "Probably not" if not ran else "Very likely" if len(ran) >= len(span) - 1 else "Probably" if recent else "Not lately"
            lines.append(f"{word}. {name} has {'no ' if not ran else ''}{season} grade records{f' in {listing(ran)}' if ran else ''}. All records: {usual}.")
        else:
            lines.append(f"{name} has run in {usual}, going by grade records.")
    lines.append("That is past data, not the schedule. Check the UIUC Course Explorer for the coming term.")
    return _reply(turn, "offered", lines, [c.course_id for c in courses[:4]], [courses[0].course_id])


def _when_to_take(turn: Turn, course: CourseFacts) -> Reply:
    """"When is a good time for CS 225?" asks about the student's own path."""
    name = f"**{course.course_id}**"
    planned = [i for i in turn.mentioned if i not in turn.done_set and i != course.course_id and turn.catalog.get(i)][-1:]
    done = turn.done_set | turn.catalog.expand(planned if turn.has("then|after") or re.search(r"\btaking\b", " ".join(turn.history)) else [])
    missing = turn.catalog.unmet(course, done)
    if not missing:
        after = f" after {listing(planned)}" if turn.catalog.unmet(course, turn.done_set) else ""
        lines = [f"Right{after or ' now'}: then you have everything {name} lists ({requirements(course.clauses)})." if course.clauses else f"Any time: {name} lists no required courses."]
    else:
        steps = answers.steps_to(turn, course)
        lines = [f"After {requirements(missing)}. In order: {answers.steps_text(steps)}, so {len(steps) - 1} semester{'s' if len(steps) != 2 else ''} before it."]
    if is_hard(course):
        lines.append(f"It averages {gpa(course)}, so keep the rest of that semester light.")
    return _reply(turn, "path", lines, [course.course_id])


# --- what next -------------------------------------------------------------


def next_steps(session: Session, turn: Turn) -> Reply | None:
    """No goal given: the next common courses after what is done or shown."""
    if turn.has("(?:out )?of (?:those|these|them)|which one") and len(turn.context.courses) > 1:
        return choose(session, turn)
    if turn.has("easiest|easy|highest gpa"):
        return find(session, turn)
    if turn.named and re.search(r"\b(?:after|once|finish(?:ing|ed)?|done with|following)\b(?: \w+){0,3}? [A-Z]{2,4} \d{3}", turn.text):
        turn.just_taken, turn.named = turn.named, []
    if turn.named and not turn.just_taken:  # "what about CS 574 after that?"
        turn.done_set |= turn.catalog.expand([i for i in turn.context.focus if i not in turn.named])
        return answers.eligibility(session, turn)
    target = next((c for i in turn.context.focus if (c := turn.catalog.get(i))), None)
    if target and turn.context.kind == "list" and turn.catalog.unmet(target, turn.done_set) and not turn.topics:
        return plans.path_to(turn, target)
    if find_direction(turn.text) or turn.topics:
        return find(session, turn)
    if turn.has("never coded|never programm\\w+|no (?:coding|programming|cs) experience") and not turn.just_taken:
        return plans.first_courses(session, turn)
    # "And after that" follows a suggestion; "what's next" starts from the record.
    follows = turn.has("after|then|those|these|that|them|it") and not (turn.just_taken and not turn.done)
    shown = [i for i in turn.context.courses if turn.context.kind != "list"] if follows or not turn.done else []
    if follows and turn.done and turn.has("it|that one") and turn.mentioned and turn.mentioned[-1] in turn.done_set:
        shown = []
    if turn.context.kind == "plan":
        options = (turn.context.options or plans.PlanOptions()).model_copy()
        return Reply("plan", "After this plan I'd look at what you enjoyed most and go deeper there. Tell me a direction, such as systems, AI or circuits, or say “make it "
                     f"{min(6, options.terms + 1)} semesters” and I'll extend it.", turn.context.courses, turn.context)
    if turn.context.kind == "list" and not turn.context.selection:
        shown = turn.context.courses
    homes = {i.split()[0] for i in shown}
    if len(homes) == 2 and turn.context.focus and not turn.just_taken:
        shown = turn.context.focus  # one start from each side: follow the one we advised
    if not turn.done and not shown and not turn.just_taken:
        return None
    later = [*shown, *turn.just_taken]
    done = turn.catalog.expand([*turn.done_set, *later, *turn.catalog.implied(later)])
    focus = main_course(turn) if shown and not turn.just_taken else None
    if focus and focus.number >= 400:  # past the common early courses
        builds = [c for c in turn.catalog.dependents(focus.course_id) if c.is_ordinary]
        if builds:
            return answers.unlocks(session, turn)
        topic = max((t.key for t in TOPICS), key=lambda key: topic_score(focus, key))
        return lists.show(turn, Selection(topics=[topic], excluded=shown[:8]), found, f"Nothing lists **{focus.course_id}** as a prerequisite. More on {topic_label(topic)}:") if (
            found := lists.select(session, turn, Selection(topics=[topic], excluded=shown[:8]))
        ) else None
    lead_subject = shown[0].split()[0] if len(homes) == 2 else ""
    subject = lead_subject if lead_subject in plans.FOUNDATIONS else plans.subject_of(turn)
    if (wish := turn.context.selection) and wish.goal and turn.context.kind != "plan" and turn.done:
        # The goal was given a few turns ago; it still counts.
        wish = wish.model_copy(update={"excluded": list(dict.fromkeys([*shown, *turn.just_taken]))[-60:], "open_only": False, "order": "fit"})
        turn.done_set = done
        if found := [c for c in lists.select(session, turn, wish) if turn.catalog.is_open(c, done)]:
            return lists.show(turn, wish, found, f"After {bold(list(dict.fromkeys([*turn.just_taken, *shown]))[:4])}, these fit {goal_by_key(wish.goal).label} and are open to you:")
    ladder = [c for i in plans.FOUNDATIONS[subject] if i not in done and not plans.passed_by(turn, i) and (c := turn.catalog.get(i))]
    ready = [c for c in ladder if not turn.catalog.unmet(c, done)][:2]
    waiting = [c for c in ladder if turn.catalog.unmet(c, done)][:3]
    if not ready and not waiting:
        return None
    base = ([i for i in turn.just_taken if turn.catalog.get(i)] or [i for i in shown if turn.catalog.get(i)]) or turn.done[-2:]
    lines = [f"After {bold(base[:4])}, the usual next step is {bold(c.course_id for c in ready)}:" if ready else f"After {bold(base[:4])}, every usual next step first needs {requirements(turn.catalog.unmet(waiting[0], done)[:1])}, which is outside ECE/CS. With that done:"]
    lines += [f"- {named(c)}: average GPA {gpa(c)}; you'd have the prerequisites. {single.why_it_matters(turn, c)}" for c in ready]
    if waiting:
        lines.append("Then:" if ready else "")
        lines += [f"- {named(c)}: average GPA {gpa(c)}; needs {requirements(turn.catalog.unmet(c, done))} first." for c in waiting]
    lines.append("Tell me a goal, such as AI, chips or systems, and I'll point further ahead. I don't have degree requirements.")
    ids = [c.course_id for c in [*ready, *waiting]]
    return Reply("path", "\n".join(lines), ids, ConversationContext(courses=ids, focus=ids[:1]))


def _instead(turn: Turn) -> Reply | None:
    """"What if I just take 173 first instead?"."""
    course = turn.catalog.get(turn.named[0])
    if course is None:
        return None
    name = f"**{course.course_id}**"
    others = [i for i in [*turn.context.focus, *turn.mentioned[::-1], *turn.context.courses] if i != course.course_id and i not in turn.done_set and turn.catalog.get(i)][:1]
    missing = turn.catalog.unmet(course, turn.done_set)
    needs_other = bool(others) and any(c.course_ids() & turn.catalog.expand(others) for c in missing)
    lead = f"No, {name} needs **{others[0]}** first." if needs_other else f"You can: {name} is open to you." if not missing and turn.done else f"That order is fine, but {name} needs {requirements(missing)} first." if missing else f"Yes, {name} lists no required courses."
    lines = [lead]
    if others and not needs_other:
        other = turn.catalog.courses[others[0]]
        back = any(c.course_ids() & turn.catalog.expand([course.course_id]) for c in other.clauses)
        lines.append(f"**{other.course_id}** {'builds on it, so this is the natural order' if back else 'and it do not need each other, so either order works'}.")
        lines.append(f"By grades {name} averages {gpa(course)} and {other.course_id} {gpa(other)}.")
    lines.append(f"{name} covers: {answers.overview(course, 160)}")
    return _reply(turn, "eligibility", lines, [*others, course.course_id], [course.course_id])


def what_if(session: Session, turn: Turn) -> Reply | None:
    if turn.has("one of them first|1 of them first|one at a time|split|separately|one first") and len(turn.context.courses) > 1:
        return plans.order_of(turn, turn.context.courses[:4])
    if turn.has("fail(?:ed)?|flunk\\w*|bomb\\w*|do bad|do badly|poorly"):
        return answers.bad_grade(session, turn)
    target = main_course(turn) if not turn.named else next((c for i in turn.context.focus if (c := turn.catalog.get(i))), None)
    extra = [i for i in turn.named if target is None or i not in turn.catalog.expand([target.course_id])]
    if turn.has("skip|don't take|without"):
        return answers.unlocks(session, turn)
    if turn.has("summer") and (course := main_course(turn)):
        years = [t.term[:4] for t in course.terms if t.term.endswith("su")]
        later = [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500
                 and not turn.catalog.unmet(c, turn.done_set | turn.catalog.expand([course.course_id]))][:4]
        lines = [f"That works on paper: **{course.course_id}** has summer grade records in {listing(years)}." if years
                 else f"Careful: I see no summer grade records for **{course.course_id}**, so it may not run then."]
        if later:
            lines.append(f"Then {bold(c.course_id for c in later)} would be open to you in fall.")
        lines.append("Summer terms are shorter, so the pace is faster. Check Course Explorer for the schedule.")
        return _reply(turn, "eligibility", lines, [course.course_id, *(c.course_id for c in later)], [course.course_id])
    if turn.has("swap|replace|instead|switch|first") and len(turn.named) == 1 and turn.context.kind == "courses":
        return _instead(turn)
    if turn.has("swap|replace|instead|switch"):
        return refine(session, turn)
    if turn.has("rough|heavy|busy|hard semester|already (?:have|taking)|load|job|work(?:ing)? (?:part|\\d)|research"):
        shown = [c for i in turn.context.courses if (c := turn.catalog.get(i)) and c.gpa is not None][:4]
        shown = [c for c in shown if not turn.catalog.unmet(c, turn.done_set)] or shown
        if shown and len(shown) == 1 and turn.catalog.unmet(shown[0], turn.done_set) and turn.done:
            return answers.eligibility(session, turn)
        if shown and not any(not turn.catalog.unmet(c, turn.done_set) for c in shown) and turn.done:
            return _reply(turn, "eligibility", ["You can't take these yet, so the job isn't the first problem.", *(f"- {named(c)}: {readiness(turn.catalog, c, turn.done_set)}; average GPA {gpa(c)}." for c in shown), "Take what is missing first, one demanding course at a time next to a job. I have no workload data."], [c.course_id for c in shown])
        if shown:
            easy = max(shown, key=lambda c: c.gpa or 0)
            with_it = f" next to {listing(extra)}" if extra else ""
            lines = [f"Yes, that matters. In a heavy semester{with_it} I'd take **{easy.course_id}**, which has the higher average GPA ({gpa(easy)}), and leave the rest for later." if len(shown) > 1
                     else f"Then be careful: **{easy.course_id}** averages {gpa(easy)}{', which is on the hard side' if is_hard(easy) else ', which is moderate'}."]
            lines += [f"- {named(c)}: average GPA {gpa(c)}" for c in shown if c is not easy]
            lines.append("I have no workload data, so ask someone who took it about weekly hours.")
            return _reply(turn, "choose_course", lines, [c.course_id for c in shown], [easy.course_id])
    if len(turn.named) > 1 and turn.has("same (?:time|semester|term)|together|at once|both"):
        return together(session, turn)
    if turn.has("credit") and turn.has("don't|not|no|without") and (course := main_course(turn)):  # "what if I don't get the credit"
        reply = plans.path_to(turn, course)
        reply.text = f"Then you'd take the regular way.\n{reply.text}"
        return reply
    if target is None or not extra:
        return together(session, turn) if len(turn.named) > 1 else None
    before = turn.catalog.unmet(target, turn.done_set)
    after = turn.catalog.unmet(target, turn.done_set | turn.catalog.expand([*extra, *turn.catalog.implied(extra)]))
    name = f"**{target.course_id}**"
    if not after:
        lead = f"Then you'd have the listed prerequisites for {name}." if before else f"It changes nothing for {name}: you already have its listed prerequisites."
    elif len(after) < len(before):
        lead = f"That helps: with {listing(extra)}, {name} would still need {requirements(after)}."
    else:
        lead = f"{listing(extra)} doesn't change it. {name} still needs {requirements(after)}."
    opened = [c for i in turn.context.courses if (c := turn.catalog.get(i)) and c is not target and turn.catalog.unmet(c, turn.done_set)
              and not turn.catalog.unmet(c, turn.done_set | turn.catalog.expand(extra))]
    more = f"It would also open {bold(c.course_id for c in opened)}." if opened else ""
    return _reply(turn, "eligibility", [lead, more, "Confirm with an advisor."], [target.course_id])


# --- finding courses -------------------------------------------------------

def _one_of_each(session: Session, turn: Turn) -> Reply | None:
    """"I want one systems class and one ML class"."""
    if len(re.findall(r"\b(?:one|1|a|an)\b (?:[\w-]+ ){1,3}?(?:class|course|one)", turn.text, re.I)) < 2:
        return None
    limits, _ = read_limits(turn)
    lines, ids = ["One of each:"], []
    for part in re.split(r"\band\b|,", turn.text):
        direction, topics = find_direction(part), find_topics(part)[:1]
        if direction is None and not topics:
            continue
        wish = limits.model_copy(update={"direction": direction, "topics": [] if direction else topics, "open_only": bool(turn.done), "order": "fit"})
        found = [c for c in lists.select(session, turn, wish) if c.course_id not in ids]
        if found:
            ids.append(found[0].course_id)
            lines.append(f"{fact_line(turn.catalog, found[0], turn.done_set)} This is the {topic_label(direction or topics[0])} one.")
    if len(ids) < 2:
        return None
    return Reply("pick_course", "\n".join(lines), ids, lists.list_context(ids, None))


def find(session: Session, turn: Turn) -> Reply | None:
    """A new list from a goal, subjects and limits."""
    if turn.has("without|need") and described(turn) and subject_in(turn.text):
        return answers.requires(session, turn)
    if reply := _one_of_each(session, turn):
        return reply
    fresh = turn.has("freshm[ae]n|first[- ]year|incoming|never coded|no experience")
    if fresh and not turn.done and find_direction(turn.text) and not turn.has("easy|credits?"):
        return plans.first_courses(session, turn)
    if turn.has("undeclared|undecided|(?:cs|ece) or (?:ece|cs)") and not turn.topics and not goal_of(turn) and not any(turn.catalog.get(i) for i in turn.done):
        return plans.first_courses(session, turn)
    selection, limited = read_limits(turn)
    selection.excluded = []
    note = ""
    goal = find_goal(without_dislikes(turn.text))
    direction = find_direction(without_dislikes(turn.text))
    beyond = [t for t in turn.topics if goal and t not in goal.topics]
    if goal and beyond and len(turn.topics) > 1:  # "reinforcement learning for robotics" is both
        goal = None
    if goal and not (turn.topics and goal.key == "backend"):
        selection.goal, selection.topics, selection.any_topic, note = goal.key, list(dict.fromkeys([*turn.topics, *goal.topics]))[:4], True, goal.note
    elif turn.topics:
        selection.topics = turn.topics[:4]
        wants_both = turn.has("both|intersection|combin\\w+|as well as|overlap|at the same time")
        selection.any_topic = len(selection.topics) > 1 and not wants_both
        if direction and len(turn.topics) == 1 and lists.names_an_area(turn):
            selection.topics, selection.direction, selection.any_topic = [], direction, False
    elif direction:
        selection.direction = direction
    rare = lists.rare_words(turn)
    if rare and turn.topics and not goal:
        selection.words = rare
        if len(turn.topics) > 1 and "hardware" in turn.topics:
            turn.topics = [t for t in turn.topics if t != "hardware"]  # "quantum hardware" is about quantum
        selection.topics, selection.direction, selection.any_topic = turn.topics[:4], None, selection.any_topic or len(turn.topics) > 1
    subject_known = bool(selection.topics or selection.direction)
    if not subject_known:
        if words := lists.words_in(turn):
            by_word = selection.model_copy(update={"words": words})
            if found := lists.select(session, turn, by_word):
                return lists.show(turn, by_word, found)
            if not limited:
                return Reply("course_search", f"I found no ECE/CS course about {' '.join(words)} in the catalog text. Try another word for it, or a broader area such as AI, systems, circuits or security.", [], turn.context)
        if not limited:
            if turn.done and not turn.has("easiest|easy"):
                return next_steps(session, turn)
            return plans.first_courses(session, turn) if turn.has("start|first|freshm[ae]n|new|class|classes|courses?") else None
        if selection.order == "fit":
            selection.order = "gpa_high" if selection.min_gpa else "enrollment"
    if turn.has("right now|now|next semester|next sem|can take|eligible") or (selection.order != "fit" and not subject_known and turn.done) or (selection.limit < 5 and turn.done):
        selection.open_only = bool(turn.done)
    beginner = not turn.done and (turn.has("freshm[ae]n|first[- ]year|beginner|intro\\w*|now") or (selection.credits == 1))
    if beginner:
        selection.max_level, selection.level = max(selection.max_level or 2, 2), selection.level or 1
    found = lists.select(session, turn, selection)
    if beginner:
        found = [c for c in found if not turn.catalog.unmet(c, set())] or found
    if not found:
        return lists.nothing(session, turn, selection)
    reply = lists.show(turn, selection, found)
    if goal:
        reply.text = reply.text.replace(f"Here are {lists.describe(selection)}:", f"For {goal.label}, these fit best:", 1)
    if note:
        reply.text += f"\n{note}"
    if turn.has("exams?|homework|attendance|projects?|group work"):
        reply.text += "\nI can't filter by exams, homework or projects: my data has no syllabus details."
    blocked = [c for c in found[: selection.limit] if turn.done and turn.catalog.unmet(c, turn.done_set)]
    if subject_known and blocked and len(blocked) == len(found[: selection.limit]):
        way = min((answers.steps_to(turn, c) for c in blocked), key=len)
        reply.text += f"\nNone is open to you yet. The shortest way in: {answers.steps_text(way)}."
    return reply


def refine(session: Session, turn: Turn) -> Reply | None:
    """"Anything else?", "only 400-level", "not those", "swap the first"."""
    context = turn.context
    if turn.has(r"(?:could|can) i (?:\w+ )?(?:take|do|start)|eligible|allowed") and len(context.courses) > 1:
        return answers.eligibility(session, turn)
    if not context.courses or context.kind == "plan":
        return find(session, turn)
    if context.selection is None:
        if not turn.topics and not turn.named and not read_limits(turn)[1] and not turn.has("more (?:\\w+ )?(?:courses?|classes|options)|else|others?|another|different|similar|swap|replace|instead"):
            return None  # nothing here says which list to continue
        tags = [t for i in context.courses if (c := turn.catalog.get(i)) for t in c.tags]
        selection = Selection(direction=max(tags, key=tags.count) if tags else None)
        turn.context = context = context.model_copy(update={"kind": "list", "selection": selection})
    if turn.has("swap|replace|instead|switch|trade") or (turn.ordinal and turn.has("something|another|different")):
        if reply := lists.exchange(session, turn):
            return reply
    if reply := lists.change_list(session, turn):
        return reply
    limits, changed = read_limits(turn, context.selection)
    known = re.search(r"\b(?:already know|know (?:the )?basic\w*|not into|bored of|done with)\b([^.?!,]*)", turn.text, re.I)
    if known and (old := find_topics(known.group(1))):  # "I already know basic crypto"
        turn.topics = [t for t in turn.topics if t not in old]
    rare = lists.rare_words(turn)
    if rare and not turn.has("more|else|other"):
        limits.words, limits.excluded = rare, []
        limits.topics = turn.topics[:4] or limits.topics
        if limits.topics:
            limits.direction, limits.any_topic = None, len(limits.topics) > 1
        if found := lists.select(session, turn, limits):
            best = [c for c in found if any(lists.word_score(c, [w]) for w in rare)]
            if best:
                return lists.show(turn, limits, best)
        return Reply("course_search", f"No ECE/CS catalog text mentions {listing(rare, 'or')}. The courses above are still the closest.", [], context)
    if turn.topics and turn.has("only|just") and context.kind == "list" and not goal_of(turn):
        # "Only the ones about X" keeps the level, hours and GPA asked before.
        narrow = limits.model_copy(update={"topics": turn.topics[:4], "direction": None, "any_topic": len(turn.topics) > 1})
        if found := lists.select(session, turn, narrow):
            return lists.show(turn, narrow, found)
    if turn.topics or find_direction(turn.text):
        return find(session, turn)
    limits.excluded = [*limits.excluded, *context.courses][-60:] if not changed else limits.excluded
    found = lists.select(session, turn, limits)
    if not found:
        return lists.nothing(session, turn, limits)
    return lists.show(turn, limits, found, "" if changed else f"More {lists.describe(limits).removeprefix('the ')}:")


# --- plans -----------------------------------------------------------------


def path(session: Session, turn: Turn) -> Reply | None:
    if turn.context.kind == "plan" and not turn.named and not described(turn):
        return plan_why(session, turn)
    targets = [c for c in courses_of(turn, 6) if c.course_id not in turn.done_set]
    if not targets and turn.topics:
        targets = flagship(turn, turn.topics[-1])[:1]
    if not targets:
        return answers.other_department(session, turn) or next_steps(session, turn)
    if len(targets) > 1 and turn.has("order|sequence|them|these|those|all|both"):
        return plans.order_of(turn, [c.course_id for c in targets])
    # "How do I get there": the course in focus, or the last one of a chain.
    target = targets[0] if turn.named or turn.context.focus or turn.ordinal or described(turn) else targets[-1]
    return plans.path_to(turn, target)


def plan(session: Session, turn: Turn) -> Reply | None:
    if turn.context.kind == "plan" and not find_direction(turn.text) and not turn.topics and turn.has("it|this|that"):
        return plan_edit(session, turn)
    keep: list[str] = []
    if turn.context.courses and (turn.has("those|these|them|it|that|there|with") or turn.named):
        keep = [i for i in [*turn.named, *turn.context.courses] if turn.catalog.get(i)][:6]
        if turn.has("until|till|so (?:that )?i can|get to") and (target := main_course(turn)):
            if reply := plans.plan_until(turn, target):
                return reply
    if not keep and turn.has("easy|gpa|chill|light"):
        turn.text = turn.text.replace("easy", "highest gpa")
    reply = plans.make_plan(session, turn, keep or None)
    if reply.context.plan and turn.has("(?:with|of|for|from) (?:those|these|them)"):
        placed = turn.catalog.expand(i for term in reply.context.plan for i in term)
        left_out = [c for i in keep if i not in placed | turn.done_set and (c := turn.catalog.get(i))]
        if left_out:
            reasons = "; ".join(f"**{c.course_id}** needs {requirements(gap)}" if (gap := turn.catalog.unmet(c, turn.done_set)) else f"**{c.course_id}** found no room" for c in left_out)
            reply.text += f"\nNot in the plan: {reasons}. Say “add {left_out[0].course_id}” or ask for more semesters to fit {'it' if len(left_out) == 1 else 'them'} in."
    return reply


def plan_edit(session: Session, turn: Turn) -> Reply | None:
    context = turn.context
    if context.kind != "plan":
        if context.kind == "list" or turn.has("swap|replace"):
            return refine(session, turn)
        return plan(session, turn) if context.courses else None
    direction = find_direction(turn.text)
    if turn.has("theor\\w+|proofs?|abstract") and turn.has("replace|swap|drop|remove|less|instead|cut|get rid") and (reply := plan_edits.edit(session, turn)):
        return reply
    if goal_of(turn) and not turn.has("[1-6] (?:semesters?|terms?)") and context.plan and turn.has("redo|start over|instead|rather|actually|switch\\w*|change\\w*") and not turn.named and not turn.ordinal:
        turn.text += f", {max(len(context.plan), (context.options or plans.PlanOptions()).terms)} semesters"
    if goal_of(turn) and turn.has("redo|start over|instead|rather|actually|switch\\w*|change\\w*|forget|focus|now") and not turn.named and not turn.ordinal:
        return plans.make_plan(session, turn, None, f"Switched the goal to {goal_of(turn).label}. The new plan:")
    if turn.has("redo|start over|instead|change\\w* (?:my mind|it)|rather|switch(?:ed)? to|focus|more|mostly") and (direction or turn.topics) and not turn.named and not turn.ordinal:
        turn.context = context.model_copy(update={"selection": None})
        return plans.make_plan(session, turn)
    if reply := plan_edits.edit(session, turn):
        return reply
    if reply := plans.edit_plan(session, turn):
        return reply
    if turn.has("easier|lighter|less|fewer|hard|chill"):
        options = (context.options or plans.PlanOptions()).model_copy()
        options.max_hard = max(0, options.max_hard - 1)
        return plans.show_plan(session, turn, (context.selection or Selection()).model_copy(deep=True), options, "A lighter version:")
    return None


def plan_why(session: Session, turn: Turn) -> Reply | None:
    if turn.context.kind != "plan":
        return why(session, turn)
    picked = turn.named or turn.ordinal or described(turn) or (turn.context.focus[:1] if turn.has("that one|this one|that course|it") else [])
    number = re.search(r"\b(?:semester|sem|term) ([1-6])\b|\b(first|second|third|last) (?:semester|term)\b", turn.text, re.I)
    if number and not turn.named:
        index = int(number.group(1)) - 1 if number.group(1) else {"first": 0, "second": 1, "third": 2, "last": -1}[number.group(2).lower()]
        if index < len(turn.context.plan):
            picked = turn.context.plan[index]
    return plans.explain_plan(turn, picked)


def plan_load(session: Session, turn: Turn) -> Reply | None:
    context = turn.context
    if context.kind != "plan" or not context.plan:
        return together(session, turn) if len(turn.named) > 1 or context.courses else None
    rows = []
    for number, term in enumerate(context.plan, 1):
        known = [c for i in term if (c := turn.catalog.get(i))]
        # Weighted by credit hours, as a transcript does it.
        graded = [(c.gpa, (c.credits or (3, 3))[0] or 1) for c in known if c.gpa is not None]
        rows.append((sum(is_hard(c) for c in known), -(sum(g * h for g, h in graded) / sum(h for _, h in graded) if graded else 4.0), number, term, known))
    worst = max(rows, key=lambda r: r[:2])
    hard = [c for c in worst[4] if is_hard(c)]
    if turn.has("which|worst|hardest|heaviest"):
        lead = f"Semester {worst[2]} looks the hardest: {listing(f'{c.course_id} averages {gpa(c)}' for c in (hard or worst[4]))}."
    elif worst[0] >= 2:
        lead = f"Semester {worst[2]} is heavy: {listing(f'{c.course_id} averages {gpa(c)}' for c in hard)} in one term. I'd move one."
    elif hard:
        worst_course = min(hard, key=lambda c: c.gpa or 4)
        lead = f"It looks manageable: no semester has more than one course with an average GPA under {HARD_GPA}. The hardest is **{worst_course.course_id}** ({gpa(worst_course)}) in semester {worst[2]}."
    else:
        lead = f"It doesn't look too heavy: every course averages at least {HARD_GPA}."
    if floor := re.search(r"\b(?:above|over|at least|keep|maintain|need)\b[^.?!]{0,15}\b([2-3]\.\d+)\b", turn.text, re.I):
        limit = float(floor.group(1))
        below = [r for r in rows if -r[1] < limit]
        risky = min((c for r in rows for c in r[4] if c.gpa is not None), key=lambda c: c.gpa or 4, default=None)
        if below and risky:
            lead = f"Yes, there is a risk. Weighted by credits, {listing(f'semester {r[2]} averages {-r[1]:.2f}' for r in below)}, below your {limit}. The biggest risk is **{risky.course_id}** ({gpa(risky)})."
        else:
            lead = f"By past averages, no: every semester is at or above {limit}. Your own grades can still differ."
    lines = [lead]
    for _, average, number, term, known in rows:
        outside = [i for i in term if turn.catalog.get(i) is None]
        extra = f", plus {listing(outside)}" if outside else ""
        lines.append(f"- Semester {number}: {listing(term)}; {answers.hours_text(known) or 'credits not listed'}{extra}; {f'mean GPA {-average:.2f}' if any(c.gpa is not None for c in known) else 'no grade data'}")
    lines.append("This counts only these courses; add your other classes. I have no data on weekly hours.")
    if worst[0] >= 2:
        lines.append("Say “keep the hard ones apart” or “make it lighter” and I'll change it.")
    return Reply("plan", "\n".join(lines), context.courses, context)


def why(session: Session, turn: Turn) -> Reply | None:
    context = turn.context
    if len(turn.named) >= 2:
        return answers.difference(session, turn)
    if context.kind == "plan":
        return plan_why(session, turn)
    course = main_course(turn)
    if course is None:
        return Reply("explain", "My answers come from the UIUC course catalog (Fall 2026) and published grade data since 2021. I compute them; I don't guess.", [], context)
    if turn.has("high|low|hard|brutal|easy|difficult|bad|gpa|average|tough|good"):
        return answers.why_grades(turn, course)
    reasons = lists.reasons_for(turn, course) if course.course_id in turn.context.courses else []
    lines = [f"I suggested **{course.course_id}** because {listing(reasons)}." if reasons else f"Here is what I based it on for **{course.course_id}**:"]
    lines.append(f"It covers: {answers.overview(course, 200)}")
    lines.append(f"Average GPA {gpa(course)} over {course.students:,} students; {readiness(turn.catalog, course, turn.done_set)}. The numbers come from the catalog and published grades since 2021.")
    return _reply(turn, "explain", lines, [course.course_id])


# --- about the student, or not in the data ---------------------------------


def career(session: Session, turn: Turn) -> Reply | None:
    """"I'm applying for SWE internships, does that matter?" about courses on screen."""
    pair = [i for i in turn.mentioned if turn.catalog.get(i)][-2:] if len(turn.context.courses) > 3 else turn.context.courses
    shown = [c for i in pair if (c := turn.catalog.get(i))][:4]
    if len(shown) < 2:
        return None
    goal = goal_of(turn) or goal_by_key("backend")
    assert goal is not None
    rank_of = {i: n for n, i in enumerate(goal.core)}
    best = min(shown, key=lambda c: (rank_of.get(c.course_id, 9), -sum(topic_score(c, t) for t in goal.topics)))
    lines = [f"Yes, somewhat. For {goal.label} I'd put **{best.course_id}** first: it is the closest to that work."]
    lines += [f"- {named(c)}: {answers.overview(c, 160)}" for c in shown]
    if goal.key == "backend":
        lines.append("Coding interviews mostly test data structures and algorithms: **CS 225** is the base, and **CS 374** goes deeper.")
    lines.append("I have no data on hiring, so take this as a judgement from the course contents.")
    return _reply(turn, "choose_course", lines, [c.course_id for c in shown], [best.course_id])


def major(session: Session, turn: Turn) -> Reply | None:
    stays = turn.has("without (?:switching|changing)|not switching|(?:don't|not) (?:want|have) to (?:switch|change)")
    if stays and turn.has("cod\\w+|programming|cs|software"):
        return Reply("advice", "Yes. The usual way in is **CS 124** → **CS 128** → **CS 173** and **CS 225**, and the catalog lists no CS-major restriction on them.\n"
                     "**CS 225** (Data Structures) is the one that opens most other CS courses. Registration may still favor majors, and I don't have degree rules, so ask your advisor whether they count for you.",
                     ["CS 124", "CS 128", "CS 173", "CS 225"], ConversationContext(courses=["CS 124", "CS 128", "CS 173", "CS 225"], focus=["CS 124"]))
    must = turn.has("(?:do|must|should) i (?:really |even |actually )?(?:have|need)? ?(?:to )?(?:take|need)|have to take|mandatory|required")
    if must and (course := main_course(turn)):
        later = [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]
        lines = [f"I don't have degree requirements, so your program's course list decides whether **{course.course_id}** is required."]
        lines.append(f"What it does for you: {len(later)} undergraduate ECE/CS courses build on it, such as {listing(f'{c.course_id} ({c.title})' for c in later[:3])}." if later else "No other undergraduate ECE/CS course builds on it.")
        lines.append(f"Prerequisites: {readiness(turn.catalog, course, turn.done_set)}.")
        return _reply(turn, "advice", lines, [course.course_id])
    if turn.has("requirements?|count|counts|elective|degree|graduate|required|minor|gen ?ed|technical"):
        course = main_course(turn)
        about = f" What I can say about **{course.course_id}**: {course.title}, {course.credit_hours}, {readiness(turn.catalog, course, turn.done_set)}." if course else ""
        return _reply(turn, "advice", [f"I don't have degree requirements, so I can't tell whether something counts.{about}", (f"In the catalog, {len(turn.catalog.dependents(course.course_id))} ECE/CS courses list it as a prerequisite or option." if course else ""), "Your degree audit or the department's advising office can confirm it."], [course.course_id] if course else [], None)
    if turn.has("comp ?e|computer engineering") and turn.has("hate\\w*|circuits?|wrong major"):
        after = [i for i in ("CS 225", "ECE 391", "CS 341") if i not in turn.done_set]
        return Reply("advice", "Probably not. Computer Engineering leans to computing, and only a few of its courses are mainly circuits.\n"
                     f"The big circuits and signals hurdle is **ECE 210** ({gpa(turn.catalog.get('ECE 210'))} average GPA). {'You have that behind you.' if 'ECE 210' in turn.done_set else 'Check with your advisor whether you need it.'}\n"
                     f"To lean toward software, aim for {bold(after)}. If that is the part you enjoy, you are in a fine place; if you want no hardware at all, CS fits better.",
                     after, ConversationContext(courses=after, focus=after[:1]))
    if turn.has("hate\\w*|circuits?|screwed|cooked|for me|wrong major|dumb") and (turn.done or turn.named or turn.mentioned):
        return Reply("advice", "No, one course you didn't enjoy doesn't settle it.\n"
                     f"ECE is wider than circuits: **ECE 120** and **ECE 220** are digital logic and programming, while **ECE 210** ({gpa(turn.catalog.get('ECE 210'))} average GPA) is the circuits- and signals-heavy one.\n"
                     "If the programming side turns out to be the part you like, Computer Engineering or CS may suit you better. **CS 124** is an easy way to find out.",
                     ["ECE 120", "ECE 220", "ECE 210"], ConversationContext(courses=["ECE 120", "ECE 220", "ECE 210"]))
    lines = ["By grades, the early ECE core is harsher than the early CS core:"]
    for subject, ids in (("ECE", ("ECE 110", "ECE 120", "ECE 210", "ECE 220")), ("CS", ("CS 124", "CS 128", "CS 173", "CS 225"))):
        lines.append(f"- {subject}: {', '.join(f'{i} {gpa(turn.catalog.get(i))}' for i in ids)}")
    lines.append("ECE leans toward circuits, signals and hardware; CS toward software, algorithms and AI. Computer Engineering sits between them.")
    lines.append("You can try the other side before deciding: **CS 124** is the first CS course and lists only high-school math; **ECE 110** and **ECE 120** are the first ECE courses, and ECE 120 is restricted to ECE majors.")
    if turn.has("switch\\w*|transfer\\w*|change|chang\\w+|drop") and not turn.has("without (?:switching|changing)|not switching"):
        lines.insert(0, "It's normal to wonder about that, and one hard class isn't a reason on its own.")
        lines.append("I don't have the rules for changing major. Ask both departments' advisors early, because they limit places.")
    ids = [i for i in ("ECE 110", "ECE 120", "CS 124") if i not in turn.done_set]
    return Reply("advice", "\n".join(lines), ids, ConversationContext(courses=turn.context.courses or ids, focus=turn.context.focus))


def profile(session: Session, turn: Turn) -> Reply | None:
    """New facts about the student. The engine then repeats the last question."""
    if turn.not_taken and not turn.just_taken:
        return answers.requires(session, turn)
    if turn.just_taken or turn.named and turn.has("done|have|had|took|taken|passed|finished|already"):
        ids = turn.just_taken or turn.named
        if turn.context.kind == "list" and turn.context.selection is not None and (reply := lists.change_list(session, turn)):
            return reply
        turn.done_set |= turn.catalog.expand(ids)
        if turn.context.selection is not None and turn.has("(?:take|leave|cross) (?:it|that|them) (?:out|off)|remove|drop|without"):
            # The list was a turn or two ago: show it again without them.
            selection = turn.context.selection.model_copy(deep=True)
            selection.excluded = list(dict.fromkeys([*selection.excluded, *ids]))
            if found := lists.select(session, turn, selection):
                return lists.show(turn, selection, found, f"Noted that you've taken {bold(ids)}. The list without {'it' if len(ids) == 1 else 'them'}:")
        if turn.context.kind == "plan":
            selection = (turn.context.selection or Selection()).model_copy(deep=True)
            return plans.show_plan(session, turn, selection, (turn.context.options or plans.PlanOptions()).model_copy(), f"Noted, {bold(ids)} is done. The plan becomes:",
                                   [i for i in turn.context.courses if i not in turn.done_set])
        turn.just_taken = ids
        reply = next_steps(session, turn)
        if reply:
            reply.text = f"Noted, {bold(ids)} {'is' if len(ids) == 1 else 'are'} done. {reply.text}"
        return reply
    if turn.not_taken:
        return answers.requires(session, turn)
    if turn.has("never coded|never programm\\w+|no (?:coding|programming|cs) experience|beginner|never"):
        return plans.first_courses(session, turn)
    if turn.has("switch\\w*|should|maybe|drop\\w*"):
        return major(session, turn)
    return None


_NOT_IN_DATA = {
    "no_instructor": "My data doesn't say who teaches it. Course Explorer lists the instructor of each section once the schedule is out.",
    "no_workload": "I have no workload data, so I can't give hours per week. Students who took it, or the course website, can tell you.",
    "no_exam": "I don't have syllabus details such as exams, homework, curves or attendance. Check the course website or ask the instructor.",
    "no_letter": "I only have averages, not how many students got each letter grade.",
    "no_seats": "I don't have seats, waitlists, sections, class times or registration dates. Those are in Course Explorer and Self-Service.",
    "no_transfer": "I don't have transfer, AP or proficiency rules, so I can't tell whether your credit counts. Check UIUC's transfer equivalency tools, or ask admissions or the department, and keep your syllabus.",
}


def not_in_data(kind: str):
    """Say plainly what is missing, then give the nearest fact we do have."""

    def answer(session: Session, turn: Turn) -> Reply | None:
        lines = [_NOT_IN_DATA[kind]]
        if kind == "no_instructor" and turn.has("exams?|midterms?|finals?"):
            lines.append("Nor do I have exam dates or formats; the syllabus has those.")
        courses = courses_of(turn)[:3]
        for course in courses:
            if kind == "no_letter" and course.gpa is not None:
                lines.append(f"**{course.course_id}** averages {gpa(course)} over {course.students:,} students, so {_letter(course.gpa)} is typical.")
            elif kind in ("no_workload", "no_exam", "no_letter"):
                lines.append(f"What I do know about **{course.course_id}**: average GPA {gpa(course)}, {course.credit_hours or 'credit not listed'}.")
            if turn.has("topics?") and not course.is_ordinary:
                lines.append(f"**{course.course_id}** is {course.title}: the topics change by section and term, so the Class Schedule is the place to look.")
            if kind == "no_letter" and course.gpa is None:
                continue
            if kind == "no_seats" and course.regular_terms:
                last = course.regular_terms[-1]
                lines.append(f"For a sense of size, **{course.course_id}** had {last.students:,} graded students in {term_name(last.term)}.")
            elif kind == "no_instructor" and course.terms:
                lines.append(f"**{course.course_id}** last has grade records in {listing(term_name(t.term) for t in course.terms[-3:])}.")
            elif kind == "no_transfer" and course.clauses and turn.has("skip|ap|high school|test out|placement|straight|directly"):
                lines.append(f"**{course.course_id}** needs {requirements(course.clauses)}, so you can start there only if your credit is posted as {'that' if len(course.clauses) == 1 else 'those'}. Otherwise take {'it' if len(course.clauses) == 1 else 'them'} first.")
            elif kind == "no_transfer":
                lines.append(f"At UIUC, **{course.course_id}** ({course.title}) covers: {answers.overview(course, 180)}")
        return _reply(turn, "not_in_data", lines, [c.course_id for c in courses])

    return answer


def _letter(value: float) -> str:
    for least, letter in ((3.84, "an A"), (3.5, "an A-"), (3.17, "a B+"), (2.84, "a B"), (2.5, "a B-")):
        if value >= least:
            return letter
    return "a C+"


_OFFICES = (
    (r"housing|dorms?|roommates?|apartments?|dining|food|eat|meal", "University Housing"),
    (r"visas?|f-?1|i-?20|opt|cpt|immigration|international", "International Student and Scholar Services"),
    (r"tuition|financial aid|scholarships?|fafsa|cost|pay", "the Office of Student Financial Aid"),
    (r"park\w*|bus(?:es)?", "Facilities and Parking"),
    (r"intern\w*|jobs?|resume|career|recruit\w*", "Engineering Career Services"),
    (r"admi\w+|apply|application", "the admissions office"),
    (r"deadline|transcripts?|calendar|regist\w+", "the Office of the Registrar"),
    (r"depress\w*|anxi\w*|mental|counsel\w*", "the Counseling Center"),
)
_CAN_DO = "I can help you pick courses, check prerequisites, compare grades or plan a semester."


def campus(session: Session, turn: Turn) -> Reply | None:
    office = next((name for pattern, name in _OFFICES if turn.has(pattern)), "")
    ask = f" {office[0].upper()}{office[1:]} can help with that." if office else ""
    return Reply("out_of_scope", f"I only know UIUC ECE and CS courses, so I can't answer that.{ask}\n{_CAN_DO}", [], turn.context)


def offtopic(session: Session, turn: Turn) -> Reply | None:
    if turn.has("(?:ignore|forget|disregard) (?:\\w+ ){0,3}instructions|system prompt"):
        turn.context.courses, turn.context.focus = [], []
        if not turn.named:
            return Reply("out_of_scope", f"I can't do that. I answer from the UIUC course catalog and published grades.\n{_CAN_DO}", [], turn.context)
    if turn.named and turn.has("gpa|average|prerequisites?|credits?"):
        reply = answers.about(session, turn)
        if reply:
            reply.text = f"I'll stick to what the course data says.\n{reply.text}"
        return reply
    return campus(session, turn)


def thanks(session: Session, turn: Turn) -> Reply | None:
    if turn.named or turn.has("after|then|next|what|which|how|why|can|should|else"):
        return None
    return Reply("small_talk", "You're welcome, and good luck! Come back any time.", [], turn.context)


def hello(session: Session, turn: Turn) -> Reply | None:
    if turn.topics or turn.named or len(turn.text.split()) > 9:
        return None  # a greeting in front of a real question
    return Reply("small_talk", f"Hi! {_CAN_DO}\nTell me what you've completed and what you're interested in, for example “I've done ECE 110 and ECE 120, what next?”, “What is ECE 391?” or “easy 400-level CS courses”", [], turn.context)


def rumor(session: Session, turn: Turn) -> Reply | None:
    course = main_course(turn)
    if course is None:
        return None
    if turn.has("cancel\\w*|discontinu\\w*|remov\\w*|going away|replac\\w*|chang\\w*|merg\\w*|last (?:time|semester)|new"):
        ran = f" Its latest grade record is {term_name(course.terms[-1].term)}." if course.terms else ""
        return _reply(turn, "offered", [
            f"I can't confirm that: I have no information about future schedules or changes for **{course.course_id}**.",
            f"It is in the Fall 2026 catalog.{ran} Check Course Explorer or ask the department.",
        ], [course.course_id])
    if re.search(r"(?<![\d.])[1-4]\.\d", turn.text) and (wrong := answers.wrong_average(turn, course)):
        claimed = re.search(r"\b([1-6]) (?:credits?|hours)\b", turn.text)
        hours = course.credits
        if claimed and hours and not hours[0] <= int(claimed.group(1)) <= hours[1]:
            wrong += f" It is also {course.credit_hours}, not {claimed.group(1)}."
        best = max(course.regular_terms, key=lambda t: t.gpa)
        return _reply(turn, "difficulty", [f"No. {wrong}", f"Its best regular term was {term_name(best.term)}, with {best.gpa:.2f}."], [course.course_id])
    if len(turn.named) > 1 and turn.has("easier|harder|tougher"):
        reply = harder(session, turn)
        claim = re.search(r"([A-Z]{2,4} \d{3}) (?:is|was) (?:way |much |a lot )?(easier|harder|tougher)", turn.text)
        if reply and claim and (one := turn.catalog.get(claim.group(1))) and (two := next((c for i in turn.named if i != one.course_id and (c := turn.catalog.get(i))), None)) and one.gpa and two.gpa:
            easier = one.gpa > two.gpa
            lead = "Right, by grades" if easier == (claim.group(2) == "easier") else "No, by grades it is the other way round"
            reply.text = f"{lead}: {one.course_id} averages {gpa(one)}, {two.course_id} {gpa(two)}.\n" + "\n".join(reply.text.splitlines()[1:])
            if turn.has("everyone|every one|all|nobody|easy a|gets? an a"):
                reply.text += f"\nAnd not everyone gets an A: a {gpa(one)} average means a typical grade is near {_letter(one.gpa)}."
        return reply
    if len(turn.named) > 1 or turn.has("require\\w*|need\\w*|prerequisites?"):
        return answers.requires(session, turn)
    reply = answers.difficulty(session, turn)
    if reply and course.gpa is not None and turn.has("true|weed\\w*|really|hear|heard|says?|said|right"):
        word = "Going by grades, yes" if is_hard(course) else "Not by grades"
        reply.text = f"{word}: **{course.course_id}** averages {gpa(course)} over {course.students:,} students.\n" + "\n".join(reply.text.splitlines()[1:])
    return reply
