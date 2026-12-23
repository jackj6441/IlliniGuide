"""Question shapes whose answer needs its own calculation.

The intent model names the general topic. Some questions share a topic but ask
for something else: "should I retake it" is not "should I drop it", and "what
is the total" is not "how many credits is ECE 411". ``answer`` checks these
shapes first. Each one needs clear wording and the right context, else None.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from statistics import mean

from sqlalchemy.orm import Session

from app.services.advisor import advice, answers, compare, lists, plan_edits, plans
from app.services.advisor.catalog import CourseFacts
from app.services.advisor.context import Selection
from app.services.advisor.goals import goal_of
from app.services.advisor.language import Turn, read_limits
from app.services.advisor.needs import clauses_with
from app.services.advisor.phrases import Reply, bold, fact_line, gpa, listing, named, readiness, requirements, term_name
from app.services.advisor.planning import courses_needed, is_hard
from app.services.advisor.targets import main_course
from app.services.rag.normalize import extract_course_ids
from app.services.advisor.topics import find_topics, topic_label, topic_score

_CRS = r"(?:ECE|CS|MATH|STAT|PHYS|BADM|IE|SE|TAM) \d{3}"


def known_courses(turn: Turn, ids: list[str]) -> list[CourseFacts]:
    return [c for i in dict.fromkeys(ids) if (c := turn.catalog.get(i))]


def say(turn: Turn, kind: str, lines: list[str], courses: list[CourseFacts], focus: str = "") -> Reply:
    ids = [c.course_id for c in courses]
    reply = answers.about_courses(kind, "\n".join(line for line in lines if line), ids, [focus] if focus else None)
    return answers.keep_context(turn, reply, [focus] if focus else None)


# --- plans -----------------------------------------------------------------


def plan_total(session: Session, turn: Turn) -> Reply | None:
    """"How many credits is that total, and the average GPA?"."""
    if turn.context.kind != "plan":
        shown = turn.catalog.merge_cross_listed(known_courses(turn, [*turn.context.courses, *turn.named]))
        hours = [c.credits for c in shown if c.credits]
        if not 2 <= len(shown) <= 6 or len(hours) < len(shown):
            return None
        low, high = sum(a for a, _ in hours), sum(b for _, b in hours)
        inside = [i for i in turn.named if i in turn.context.courses]
        lead = f"{bold(inside)} is already in there. " if inside else ""
        return say(turn, "credits", [f"{lead}Together {bold(c.course_id for c in shown)} are {low if low == high else f'{low}–{high}'} credit hours.", *(f"- {named(c)}: {c.credit_hours}" for c in shown),
                                      "Where a course lists 3 or 4 hours, undergraduates usually take the lower number." if low != high else ""], shown)
    if turn.named:
        return None
    lines, low, high, points, weight = [], 0, 0, 0.0, 0
    outside: list[str] = []
    for number, term in enumerate(turn.context.plan, 1):
        courses = known_courses(turn, term)
        outside += [i for i in term if turn.catalog.get(i) is None]
        for course in courses:
            a, b = course.credits or (3, 3)
            low, high = low + a, high + b
            if course.gpa is not None:
                points, weight = points + course.gpa * a, weight + a
        lines.append(f"- Semester {number}: {listing(term)}; {answers.hours_text(courses) or 'no ECE/CS courses'}")
    if not weight:
        return None
    total = f"{low}" if low == high else f"{low}–{high}"
    lead = f"The plan has {total} credit hours of ECE/CS courses, and their average GPA is {points / weight:.2f}, weighted by credits."
    if outside:
        lead += f" That is without {listing(outside)}, which I have no data on."
    lines.append("That is what past students averaged, not a forecast of your own GPA.")
    return Reply("plan", "\n".join([lead, *lines]), turn.context.courses, turn.context)


# --- one course ------------------------------------------------------------


def retake(session: Session, turn: Turn) -> Reply | None:
    """"Should I retake it or just go on?" is about the course already taken."""
    if re.search(r"\b(?:didn't|did not|never|don't) (?:actually )?pass|\bfailed\b", turn.text, re.I) and turn.context.kind == "plan":
        return None  # personal.did_not_pass checks the plan
    said = [*turn.named, *turn.just_taken, *turn.mentioned[::-1]]
    taken = [*(i for i in said if i in turn.done_set), *turn.named, *turn.done[::-1]]
    course = next(iter(known_courses(turn, taken)), None) or main_course(turn)
    if course is None:
        return None
    later = [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]
    lines = [f"The catalog doesn't make you retake **{course.course_id}** after a pass: it lists no minimum grade for what builds on it. Your program may have its own rule, so check that first."]
    if later:
        lines.append(f"If the main ideas feel solid, review them and go on. If you were lost, a retake can pay off, because {listing(c.course_id for c in later[:3])} build{'s' if len(later) == 1 else ''} on it.")
    lines.append(f"It covers: {answers.overview(course, 220)}")
    for target in known_courses(turn, [i for i in turn.named if i != course.course_id])[:1]:  # "or go to 225"
        lines.append(f"For **{target.course_id}**: {readiness(turn.catalog, target, turn.done_set)}.")
    lines.append("I don't know the rules for replacing a grade; ask your advisor before you register.")
    return say(turn, "bad_grade", lines, [course], course.course_id)


def postpone(session: Session, turn: Turn) -> Reply | None:
    """"What if I push 210 to later?"."""
    if turn.context.kind == "plan":
        return None
    course = main_course(turn)
    if course is None or course.course_id in turn.done_set:
        return None
    missing = turn.catalog.unmet(course, turn.done_set) if turn.done else []
    later = [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]
    lines = [f"That works, and you can't take **{course.course_id}** yet anyway: it needs {requirements(missing)} first." if missing else f"You can. **{course.course_id}** will still be there next term, but waiting has a cost."]
    if later:
        lines.append(f"The cost: {listing(c.course_id for c in later[:5])}{f' and {len(later) - 5} more' if len(later) > 5 else ''} wait for it, so take it as soon as you can.")
    else:
        lines.append("No other undergraduate ECE/CS course waits for it, so the delay costs you little.")
    if is_hard(course):
        lines.append(f"It averages {gpa(course)}, so a lighter semester around it helps.")
    return say(turn, "path", lines, [course], course.course_id)


def usual_size(session: Session, turn: Turn) -> Reply | None:
    """"How many people usually take it?": a typical number, not a table."""
    course = main_course(turn)
    if course is None or not course.regular_terms:
        return None
    sizes = [t.students for t in course.regular_terms]
    if len(sizes) < 2:
        return None
    most = max(course.regular_terms, key=lambda t: t.students)
    last = course.regular_terms[-1]
    return say(turn, "grades_by_term", [
        f"About {round(mean(sizes) / 5) * 5:.0f} graded students in a normal semester. It ranged from {min(sizes):,} to {max(sizes):,} (most in {term_name(most.term)}).",
        f"The latest, {term_name(last.term)}, had {last.students:,}.",
        "That counts students with a published letter grade in spring and fall, so real enrollment can be a bit higher.",
    ], [course], course.course_id)


def after_taking(session: Session, turn: Turn) -> Reply | None:
    """"If I take CS 361 this spring, what can I do next fall?"."""
    taken = [i for i in [*turn.named, *turn.just_taken] if turn.catalog.get(i)]
    if not taken:
        return None
    done = turn.done_set | turn.catalog.expand(taken) | turn.catalog.implied(taken)
    direct = {c.course_id: c for i in taken for c in turn.catalog.dependents(i) if c.is_ordinary and c.course_id not in done}
    wish = turn.context.selection
    aims = [*turn.topics, *(wish.topics if wish else [])]
    shown = set(turn.context.courses)

    def key(course: CourseFacts) -> tuple[bool, bool, float, int]:
        return (course.number >= 500, course.course_id not in shown, -sum(topic_score(course, t) for t in aims), -course.students)

    ready = sorted((c for c in direct.values() if turn.catalog.is_open(c, done)), key=key)
    waiting = sorted((c for c in direct.values() if not turn.catalog.is_open(c, done)), key=lambda c: (len(turn.catalog.unmet(c, done)), key(c)))
    if not direct:
        return None
    lines = [f"After {bold(taken)} you could take {bold(c.course_id for c in ready[:5])}:" if ready else f"{bold(taken)} alone doesn't open a new course, because each one needs something more:"]
    lines += [f"- {named(c)}: average GPA {gpa(c)}" for c in ready[:5]]
    if waiting and ready:
        lines.append("One more step away:")
    lines += [f"- {named(c)}: average GPA {gpa(c)}; you'd still need {requirements(turn.catalog.unmet(c, done))}" for c in waiting[: 3 if ready else 5]]
    first = [c for c in known_courses(turn, taken) if turn.catalog.unmet(c, turn.done_set)]
    if turn.done and first:
        lines.append(f"First, **{first[0].course_id}** itself needs {requirements(turn.catalog.unmet(first[0], turn.done_set))}.")
    return say(turn, "unlocks", lines, [*ready[:5], *waiting[:3]])


def needed_for(session: Session, turn: Turn) -> Reply | None:
    """"Do I need 385 for either?": the named course against those on screen."""
    if len(turn.named) != 1:
        return None
    asked = turn.named[0]
    pool = [i for i in [*turn.context.courses, *turn.mentioned] if i not in turn.catalog.expand([asked])]
    goals = known_courses(turn, pool)[:2 if turn.has("either|both") else 4]
    if len(goals) < 2:
        return None
    yes = [c for c in goals if clauses_with(c, turn.catalog.expand([asked]))]
    lead = f"No, neither lists **{asked}**." if not yes and len(goals) == 2 else f"No, none of them lists **{asked}**." if not yes else f"Yes, for {bold(c.course_id for c in yes)}."
    lines = [lead, *(f"- {named(c)}: needs {requirements(c.clauses) or 'no courses'}." for c in goals)]
    return say(turn, "requires", lines, goals)


def retired(session: Session, turn: Turn) -> Reply | None:
    """An old number such as CS 241 is gone, but courses still accept it."""
    old = [i for i in turn.named if turn.catalog.get(i) is None and i.split()[0] in ("ECE", "CS")]
    if not old:
        return None
    uses = sorted((c for c in turn.catalog.dependents(old[0]) if c.is_ordinary), key=lambda c: (c.number >= 500, -c.students))
    if len(uses) < 2:
        return None
    ready = [c for c in uses if turn.catalog.is_open(c, turn.done_set | set(old))]
    return say(turn, "unlocks", [
        f"**{old[0]}** is an old number: it isn't in the Fall 2026 catalog, but {len(uses)} courses still accept it as a prerequisite.",
        f"With it alone you would qualify for {bold(c.course_id for c in ready[:8])}." if ready else "",
        *(f"- {named(c)}: average GPA {gpa(c)}; needs {requirements(c.clauses)}" for c in (ready or uses)[:5]),
        "Confirm with the department that your old credit is still posted under that number.",
    ], (ready or uses)[:8])


def instead_of_other(session: Session, turn: Turn) -> Reply | None:
    """"Is STAT 410 a good alternative to ECE 313?"."""
    if len(turn.named) != 2:
        return None
    one, two = turn.named
    if turn.catalog.get(two) is None:
        one, two = two, one
    if turn.catalog.get(two) is None:
        return None
    uses = [c for c in turn.catalog.dependents(two) if c.is_ordinary]
    both = answers.accepts_either(turn, two, one)
    if not uses:
        return None
    if len(both) >= 0.8 * len(uses):
        lead = f"As a prerequisite, mostly yes: {len(both)} of the {len(uses)} ECE/CS courses that list **{two}** also accept **{one}**."
    elif both:
        lead = f"Only partly: {len(both)} of the {len(uses)} ECE/CS courses that list **{two}** also accept **{one}** ({listing(both[:5])})."
    else:
        lead = f"Not as a prerequisite: none of the {len(uses)} ECE/CS courses that list **{two}** accepts **{one}** instead."
    other = [c.course_id for c in uses if c.course_id not in both][:5]
    lines = [lead, f"These want **{two}** or something else: {listing(other)}." if other and both else ""]
    if turn.catalog.get(one) is None:
        lines.append(f"**{one}** isn't an ECE or CS course, so I can't compare the contents.")
    lines.append("Whether it counts for your degree is a question for your advisor.")
    return say(turn, "cross_listing", lines, known_courses(turn, [one, two]), two)


# --- several courses -------------------------------------------------------


def opinion(session: Session, turn: Turn) -> Reply | None:
    """"Which one do people like more?": no reviews here, only grades."""
    courses = known_courses(turn, turn.named if len(turn.named) > 1 else turn.context.courses)[:4]
    if len(courses) < 2 or goal_of(turn):
        return None
    graded = sorted((c for c in courses if c.gpa is not None), key=lambda c: -(c.gpa or 0))
    lines = ["I have no reviews or ratings, so I can't say which one people like."]
    if len(graded) > 1:
        lines.append(f"By grades, **{graded[0].course_id}** is kinder: {listing(f'{gpa(c)} ({c.course_id})' for c in graded)}.")
    if turn.done:
        ready = [c for c in courses if turn.catalog.is_open(c, turn.done_set)]
        if ready and len(ready) < len(courses):
            lines.append(f"Right now you have the prerequisites only for {bold(c.course_id for c in ready)}.")
    lines.append("Course reviews from other students are the place for opinions.")
    return say(turn, "choose_course", lines, courses)


_CODE = re.compile(r"\b(?:programming|implement\w*|coding|code|software|projects?|develop\w*|build\w*)\b", re.I)


def least_coding(session: Session, turn: Turn) -> Reply | None:
    if turn.has("next|take|classes|courses") and not turn.has("of (?:those|these|them)|which"):
        return None
    courses = known_courses(turn, turn.named if len(turn.named) > 1 else turn.context.courses)[:6]
    if len(courses) < 2:
        return None
    counts = {c.course_id: len(_CODE.findall(f"{c.title} {c.description}")) for c in courses}
    more = turn.has("most|more") and not turn.has("least|less")
    order = sorted(courses, key=lambda c: (-counts[c.course_id] if more else counts[c.course_id], -(c.gpa or 0)))
    best = [c for c in order if counts[c.course_id] == counts[order[0].course_id]][:2]
    if len(best) == len(courses):
        lead = "The catalog text doesn't separate them by coding."
    else:
        lead = f"Probably {bold((c.course_id for c in best), 'or')}: {'its' if len(best) == 1 else 'their'} catalog text talks the {'most' if more else 'least'} about programming. That is a guess from the wording; the catalog doesn't state how much code you write."
    return say(turn, "covers", [lead, *(f"- {named(c)}: {answers.overview(c, 170)}" for c in order)], order, best[0].course_id)


def unlike(session: Session, turn: Turn) -> Reply | None:
    """"I hated ECE 210, which 300-levels won't feel like that?"."""
    ids = [*turn.named, *turn.just_taken] or turn.mentioned[-1:]
    disliked = next(iter(known_courses(turn, ids)), None)
    if disliked is None:
        return None
    follows = {c.course_id for c in turn.catalog.dependents(disliked.course_id)}
    limits, _ = read_limits(turn)
    limits.topics, limits.direction, limits.subject = [], None, limits.subject or disliked.department
    limits.level = limits.level or min(4, max(3, disliked.number // 100 + 1))
    limits.order, limits.open_only = "enrollment", False
    found = lists.select(session, turn, limits)
    away = [c for c in found if c.course_id not in follows and not set(c.aliases) & follows]
    near = [c for c in found if c.course_id in follows][:5]
    if not away:
        return None
    away.sort(key=lambda c: (bool(turn.done) and not turn.catalog.is_open(c, turn.done_set), -c.students))
    lines = [f"The ones furthest from **{disliked.course_id}** are those that don't build on it:"]
    lines += [fact_line(turn.catalog, c, turn.done_set) for c in away[:4]]
    if near:
        lines.append(f"These build on it directly, so expect more of the same: {listing(c.course_id for c in near)}. Your degree may still require some of them; check with an advisor.")
    limits.excluded = [disliked.course_id, *(c.course_id for c in near)]
    return Reply("course_search", "\n".join(lines), [c.course_id for c in away[:4]], lists.list_context([c.course_id for c in away[:4]], limits))


def all_together(session: Session, turn: Turn) -> Reply | None:
    """"And if I took both with CS 438?" is about three courses."""
    named = extract_course_ids(turn.text)
    if len(named) != 1 or turn.context.kind == "plan" or not 2 <= len(turn.context.courses) <= 4:
        return None
    ids = [i for i in turn.context.courses if i not in turn.catalog.expand(named)]
    turn.done_set -= turn.catalog.expand([*ids, *named]) if not turn.has("already") else set()
    return compare.share_a_semester(turn, known_courses(turn, [*ids, *named])[:5])


def two_areas(session: Session, turn: Turn) -> Reply | None:
    """"Power or RF, which has better grades and fewer prerequisites?"."""
    if turn.named or len(turn.topics) != 2 or not turn.has("which|vs|versus|deciding|between|torn|compare"):
        return None
    subject = plans.subject_of(turn)
    lines, facts = [], []
    ids: list[CourseFacts] = []
    for topic in turn.topics:
        found = [c for c in lists.select(session, turn, Selection(topics=[topic])) if 300 <= c.number < 500 and c.gpa is not None][:4]
        if not found:
            return None
        upper = [c for c in found if c.number >= 400] or found
        near = min(upper, key=lambda c: len(courses_needed(turn.catalog, c.course_id, turn.done_set, subject)))
        steps = answers.steps_to(turn, near)
        average = mean(c.gpa or 0 for c in found)
        facts.append((topic, average, len(steps) - 1))
        lines.append(f"- **{topic_label(topic).capitalize()}**: {listing(f'{c.course_id} ({gpa(c)})' for c in found)}. Nearest 400-level course: {answers.steps_text(steps)}.")
        ids += found
    (one, a, m), (two, b, n) = facts
    grades = f"{topic_label(one if a > b else two)} has the better grades ({max(a, b):.2f} against {min(a, b):.2f} on average)" if abs(a - b) >= 0.05 else "grades are about the same"
    way = f"{topic_label(one if m < n else two)} is fewer semesters away" if m != n else "both are equally far away"
    lead = f"{grades[0].upper()}{grades[1:]}, and {way}."
    return say(turn, "choose_course", [lead, *lines, "That compares the main courses in the catalog; which work you'd enjoy matters more."], ids)


def which_does(session: Session, turn: Turn) -> Reply | None:
    """"Which course does, then?" after "does ECE 470 cover Kalman filtering?"."""
    if turn.named or not turn.history:
        return None
    match = re.search(r"\b(?:cover|teach|include|mention|discuss|do|have)s?\s+(.+?)(?:\?|\.|$)", turn.history[-1], re.I)
    if match is None:
        return None
    items = [i.strip() for i in re.split(r",|\band\b|\bor\b", match.group(1)) if 3 <= len(i.strip()) <= 40]
    topics = find_topics(match.group(1))
    if topics:
        found = lists.select(session, turn, Selection(topics=topics[:1]))[:5]
    else:
        found = []
    for item in items:
        words = [re.escape(w[: max(4, len(w) - 3)]) for w in re.findall(r"[a-z]{3,}", item.lower())]
        if words:
            pattern = re.compile(r"\b" + r"\w*[\s,-]+(?:and \w+ )?".join(words), re.I)
            first = re.compile(rf"\b{words[0]}", re.I)
            hits = [c for c in turn.catalog.courses.values() if pattern.search(f"{c.title}. {c.description}")] or [c for c in turn.catalog.courses.values() if len(words[0]) >= 5 and first.search(f"{c.title}. {c.description}")]
            found = [*hits, *found]
    found = [c for c in turn.catalog.merge_cross_listed(found) if c.course_id not in turn.context.courses][:5]
    what = listing(items[:2], "or") or "that"
    if not found:
        return Reply("course_search", f"No ECE/CS catalog text mentions {what}. Some course may still teach it, so ask the department.", [], turn.context)
    lines = [f"These mention {what} in the catalog text:", *(fact_line(turn.catalog, c, turn.done_set) for c in found)]
    ids = [c.course_id for c in found]
    return Reply("course_search", "\n".join(lines), ids, lists.list_context(ids, None))


def still_your_pick(session: Session, turn: Turn) -> Reply | None:
    """"I can't risk my GPA, does that change your answer?" after a choice."""
    courses = turn.catalog.merge_cross_listed(known_courses(turn, turn.context.courses))[:4]
    if turn.context.kind != "courses" or len(courses) < 2 or not turn.context.focus or turn.named:
        return None
    pick = turn.catalog.get(turn.context.focus[0])
    graded = [c for c in courses if c.gpa is not None]
    if pick is None or pick.gpa is None or len(graded) < 2:
        return None
    best = max(graded, key=lambda c: c.gpa or 0)
    if goal := goal_of(turn):
        near = min(courses, key=lambda c: goal.core.index(c.course_id) if c.course_id in goal.core else 99)
        if near.course_id in goal.core and near is not pick:
            return say(turn, "choose_course", [f"Yes. For {goal.label} I'd put **{near.course_id}** first: it is closer to that work.", *(f"- {named(c)}: average GPA {gpa(c)}" for c in courses)], courses, near.course_id)
    if (best.gpa or 0) - pick.gpa < 0.1:
        lead = f"No. Grades don't separate them ({listing(f'{gpa(c)} for {c.course_id}' for c in graded)}), so **{pick.course_id}** is still my pick."
        best = pick
    else:
        lead = f"If grades come first, yes: **{best.course_id}** averages {gpa(best)}, against {gpa(pick)} for {pick.course_id}. For what you want to learn, **{pick.course_id}** is still the better match."
    similar = [c for c in turn.catalog.courses.values() if c.is_ordinary and c.number < 500 and c not in courses and set(c.tags) & set(pick.tags) and c.students >= 100 and (c.gpa or 0) >= (best.gpa or 0) + 0.2]
    if similar:
        easy = max(similar, key=lambda c: (len(set(c.tags) & set(pick.tags)), c.students))
        lead += f" A gentler course in the same area is **{easy.course_id}** ({easy.title}, {gpa(easy)})."
    return say(turn, "choose_course", [lead], courses, best.course_id)


def without_it(session: Session, turn: Turn) -> Reply | None:
    """"If I never take ECE 329, is anything in RF still open?"."""
    named = known_courses(turn, [*turn.named, *turn.not_taken])[:1]
    topics = turn.topics or [t for text in turn.history[::-1] for t in find_topics(text)][:1]
    if not named or not topics:
        return None
    avoided = turn.catalog.expand([named[0].course_id])
    subject = plans.subject_of(turn)
    found = [c for c in lists.select(session, turn, Selection(topics=topics[:1])) if c.number < 500 and c.course_id not in avoided]
    needs = {c.course_id: avoided & courses_needed(turn.catalog, c.course_id, turn.done_set, subject) for c in found}
    free, closed = [c for c in found if not needs[c.course_id]], [c for c in found if needs[c.course_id]]
    label = topic_label(topics[0])
    name = f"**{named[0].course_id}**"
    if not found:
        return None
    lead = f"Yes, {len(free)} of the {len(found)} undergraduate courses on {label} {'does' if len(free) == 1 else 'do'}n't need {name}:" if free else f"No. Every undergraduate course on {label} in my data needs {name}, directly or through another course."
    lines = [lead, *(fact_line(turn.catalog, c, turn.done_set) for c in free[:5])]
    if closed:
        lines.append(f"Closed without it: {listing(c.course_id for c in closed[:6])}.")
    return say(turn, "unlocks", lines, [*free[:5], *closed[:3]])


def swap_extreme(session: Session, turn: Turn) -> Reply | None:
    """"Swap the one with the worst GPA for something easier"."""
    graded = [c for c in known_courses(turn, turn.context.courses) if c.gpa is not None]
    if len(graded) < 2 or turn.named:
        return None
    worst = min(graded, key=lambda c: c.gpa or 4)
    if turn.context.kind == "plan":
        turn.text, turn.named = f"replace {worst.course_id} with something easier", [worst.course_id]
        return plan_edits.edit(session, turn)
    wish = (turn.context.selection or Selection()).model_copy(deep=True)
    wish.excluded = [*wish.excluded, *turn.context.courses][-60:]
    wish.min_gpa, wish.order = min(4.0, round((worst.gpa or 0) + 0.1, 1)), "fit"
    found = [c for c in lists.select(session, turn, wish) if c.number < 500]
    if not found and wish.goal:
        wish.goal, wish.topics, wish.any_topic = None, [], False
        wish.direction = next(iter(worst.tags), None)
        found = [c for c in lists.select(session, turn, wish) if c.number < 500] if wish.direction else []
    if not found:
        return say(turn, "course_search", [f"**{worst.course_id}** has the lowest average ({gpa(worst)}), but I found no easier course on the same subject to put in its place."], graded)
    found.sort(key=lambda c: bool(turn.catalog.unmet(c, turn.done_set)))
    ids = [found[0].course_id if i == worst.course_id else i for i in turn.context.courses]
    context = turn.context.model_copy(update={"courses": ids, "focus": [found[0].course_id]})
    lines = [f"Swapped **{worst.course_id}** ({gpa(worst)}) for **{found[0].course_id}** ({gpa(found[0])}). Your list now:", *(fact_line(turn.catalog, c, turn.done_set) for c in known_courses(turn, ids))]
    return Reply("pick_course", "\n".join(lines), ids, context)


def of_outside(session: Session, turn: Turn) -> Reply | None:
    """"What does PHYS 486 need?": the course asked about isn't ours."""
    if not turn.named or turn.catalog.get(turn.named[0]) or turn.named[0].split()[0] in ("ECE", "CS"):
        return None
    if not re.search(rf"(?:for|does|is|of) {turn.named[0]}\\b", turn.text):
        return None
    reply = answers.other_department(session, turn)
    if reply:
        reply.text = f"I can't look up the credits or prerequisites of **{turn.named[0]}**. {reply.text}"
    return reply


def cs_or_ece(session: Session, turn: Turn) -> Reply | None:
    """"Maybe I switch to CS, is that easier?"."""
    paths = {"CS": ["CS 124", "CS 128", "CS 173", "CS 225"], "ECE": ["ECE 110", "ECE 120", "ECE 220", "ECE 210"]}
    means = {k: mean(c.gpa or 0 for c in known_courses(turn, v)) for k, v in paths.items()}
    better = max(means, key=lambda k: means[k])
    lines = [f"By grades in the early courses, {better} is gentler: about {means[better]:.2f} on average, against {min(means.values()):.2f}."]
    lines += [f"- {k}: {listing(f'{c.course_id} {gpa(c)}' for c in known_courses(turn, v))}" for k, v in paths.items()]
    lines.append("Grades are only one side: CS leans to software and theory, ECE to hardware, circuits and signals. I have no rules for changing majors, so ask an advisor what is possible and when.")
    return say(turn, "advice", lines, known_courses(turn, [*paths["CS"], *paths["ECE"]]))


def coding_next(session: Session, turn: Turn) -> Reply | None:
    """"What next, with more coding and no circuits?" is the software path."""
    if turn.named or turn.context.kind == "plan":
        return None
    turn.text, turn.topics = "what should i take next for cs", []
    turn.context = turn.context.model_copy(update={"courses": [], "focus": [], "kind": "courses", "selection": None})
    return advice.next_steps(session, turn)


def open_without(session: Session, turn: Turn) -> Reply | None:
    """"What CS classes can I still take without it?": all open ones, not only those on screen."""
    skipped = known_courses(turn, [*turn.named, *turn.not_taken, *turn.context.focus, *turn.context.courses])[:1]
    if not skipped:
        return None
    limits, _ = read_limits(turn)
    limits.topics, limits.direction, limits.open_only = turn.topics, None, False
    limits.order = "enrollment"
    done = turn.done_set - turn.catalog.expand([skipped[0].course_id])
    found = [c for c in lists.select(session, turn, limits) if c.course_id not in turn.catalog.expand([skipped[0].course_id])]
    ready = [c for c in found if c.number < 500 and turn.catalog.is_open(c, done)][:6]
    if not ready:
        return None
    ids = [c.course_id for c in ready]
    lines = [f"These don't need **{skipped[0].course_id}**, and nothing else is missing:", *(f"- {named(c)}: average GPA {gpa(c)}; {readiness(turn.catalog, c, done)}." for c in ready)]
    lines.append(f"Later you'd want **{skipped[0].course_id}** for {listing(c.course_id for c in turn.catalog.dependents(skipped[0].course_id)[:3])}." if turn.catalog.dependents(skipped[0].course_id) else "")
    return Reply("course_search", "\n".join(line for line in lines if line), ids, lists.list_context(ids, limits))


_OPEN_TOPIC = re.compile(r"topics|seminar|orientation|undergraduate|research", re.I)


def gentle_start(session: Session, turn: Turn) -> Reply | None:
    """An easy course for someone outside the major, or "even easier than that"."""
    if turn.context.kind == "plan" or turn.named or turn.topics or any(i.split()[1] >= "300" for i in turn.context.courses):
        return None
    subject = "CS" if turn.has("cs|coding|computer science") else "ECE" if turn.has("ece|ee") else None
    shown = turn.catalog.expand(turn.context.courses)
    found = [
        c for c in turn.catalog.courses.values()
        if c.number < 200 and c.students >= 100 and (c.credits or (0, 0))[0] >= 3 and not _OPEN_TOPIC.search(c.title) and c.course_id not in shown | turn.done_set and not c.is_dormant
        and not turn.catalog.unmet(c, turn.done_set) and (subject is None or c.department == subject)
    ]
    found = turn.catalog.merge_cross_listed(sorted(found, key=lambda c: -(c.gpa or 0)))[:4]
    if not found:
        return None
    ids = [c.course_id for c in found]
    lines = ["These beginner courses need no earlier college course, highest average GPA first:", *(f"- {named(c)}: average GPA {gpa(c)}. {answers.overview(c, 150)}" for c in found)]
    lines.append("I have no general-education or degree rules, so check that it counts for you." if turn.has("gen ?eds?|major|elective") else "Grades this close say little; pick the subject you'd enjoy.")
    return Reply("course_search", "\n".join(lines), ids, lists.list_context(ids, None))


def not_yet(session: Session, turn: Turn) -> Reply | None:
    """"I haven't done 173 yet, is that bad?"."""
    course = next(iter(known_courses(turn, [*turn.not_taken, *turn.named])), None)
    if course is None:
        return None
    later = [c.course_id for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]
    missing = turn.catalog.unmet(course, turn.done_set)
    lines = [f"Not bad, but take **{course.course_id}** soon: {listing(later[:4])} wait{'s' if len(later) == 1 else ''} for it." if later else f"No. No other undergraduate ECE/CS course waits for **{course.course_id}**."]
    lines.append(f"Before it you {'still ' if turn.done else ''}need {requirements(missing)}." if missing else "You have what it needs, so you can take it next.")
    return say(turn, "advice", lines, [course], course.course_id)


def when_can_i(session: Session, turn: Turn) -> Reply | None:
    """"So when could I take it?" is about the student's path, not the calendar."""
    if turn.context.kind == "plan" or turn.has("spring|fall|summer|offered"):
        return None
    ids = [*turn.named, *turn.ordinal, *turn.context.focus, *turn.mentioned[::-1], *turn.context.courses]
    target = next((c for c in known_courses(turn, ids) if c.course_id not in turn.done_set and turn.catalog.unmet(c, turn.done_set)), None)
    return plans.path_to(turn, target) if target else None


def average(session: Session, turn: Turn) -> Reply | None:
    """"What's the avg GPA?" wants one number, not every term."""
    course = main_course(turn) if len(turn.named) < 2 else None
    if course is None or course.gpa is None or turn.context.kind == "plan" or (not turn.named and not turn.context.focus):
        return None
    last = course.regular_terms[-1]
    return say(turn, "grades_by_term", [f"**{course.course_id}** has an average GPA of {gpa(course)} over {course.students:,} graded students since 2021, about {advice._letter(course.gpa)}. The latest regular term, {term_name(last.term)}, was {last.gpa:.2f}."], [course], course.course_id)


def one_of_each_side(session: Session, turn: Turn) -> Reply | None:
    """"I want to try both next semester": ECE and CS, not two courses."""
    before = " ".join(turn.history[-3:])
    if turn.named or turn.done or not (re.search(r"\bece\b|\bee\b", before, re.I) and re.search(r"\bcs\b", before, re.I)) or len(turn.mentioned) >= 2:
        return None
    pair = known_courses(turn, ["CS 124", "ECE 110"])
    lines = ["Take one first course from each side: **CS 124** and **ECE 110**. Neither needs an earlier college course, and they can share a semester.",
             *(f"- {named(c)}: average GPA {gpa(c)}, {c.credit_hours}. {answers.overview(c, 170)}" for c in pair),
             "Add calculus (MATH 220 or MATH 221) if you can: both sides need it soon. **ECE 120** is restricted to ECE majors, so leave it for later."]
    return say(turn, "start", lines, pair)


def in_sequence(session: Session, turn: Turn) -> Reply | None:
    """"391 and 411 back to back", "then 341 next fall": one after the other."""
    ids = list(dict.fromkeys([*turn.mentioned[-2:], *turn.context.focus, *turn.context.courses, *turn.named]))
    after = turn.catalog.get(turn.named[-1]) if turn.named else None
    if after is None:
        return None
    pool = [i for i in ([*turn.named[:-1]] or ids) if i != after.course_id]
    before = next((c for c in known_courses(turn, pool) if clauses_with(after, turn.catalog.expand([c.course_id]))), None)
    if before is None:
        return None
    done = turn.done_set | turn.catalog.expand([before.course_id, *turn.catalog.implied([before.course_id])])
    missing = turn.catalog.unmet(after, done)
    lines = [f"Yes, that order makes sense: **{before.course_id}** first, then **{after.course_id}**, which lists it as a prerequisite or option."]
    if missing and turn.done:
        lines.append(f"**{after.course_id}** also needs {requirements(missing)}.")
    first = turn.catalog.unmet(before, turn.done_set)
    if first and turn.done:
        lines.append(f"Before **{before.course_id}** you still need {requirements(first)}.")
    lines.append(f"They average {gpa(before)} and {gpa(after)}{', so expect two heavy terms and keep the rest light' if is_hard(before) and is_hard(after) else ''}.")
    return say(turn, "path", lines, [before, after], after.course_id)


def locked_out(session: Session, turn: Turn) -> Reply | None:
    """"If I take 340, am I locked out of anything?"."""
    taken = known_courses(turn, [*turn.named, *turn.just_taken])[:1]
    if not taken:
        return None
    rival = next((c for c in known_courses(turn, [*turn.context.courses, *turn.mentioned[::-1]]) if c is not taken[0] and c.department == taken[0].department), None)
    accepts = [c.course_id for c in turn.catalog.dependents(taken[0].course_id) if c.is_ordinary and c.number < 500]
    lines = []
    if rival:
        shut = [c.course_id for c in turn.catalog.dependents(rival.course_id) if c.is_ordinary and c.number < 500 and c.course_id not in accepts and c.course_id != taken[0].course_id]
        if shut:
            lines.append(f"Some, yes. These want **{rival.course_id}** (or another option) and don't accept **{taken[0].course_id}**: {listing(shut[:6])}.")
        else:
            lines.append(f"No. Nothing that builds on **{rival.course_id}** refuses **{taken[0].course_id}**.")
    lines.append(f"**{taken[0].course_id}** does count for {listing(accepts[:8])}." if accepts else f"No undergraduate ECE/CS course lists **{taken[0].course_id}** as a prerequisite.")
    return say(turn, "unlocks", lines, taken, taken[0].course_id)


def pair_with(session: Session, turn: Turn) -> Reply | None:
    if len(turn.named) >= 2:
        reply = advice.together(session, turn)
        if reply:
            reply.text = answers.false_claim(turn) + reply.text
        return reply
    return advice.alongside(session, turn) if turn.named or turn.context.focus else None


def lighter_term(session: Session, turn: Turn) -> Reply | None:
    """"Swap the second semester with something lighter"."""
    match = re.search(r"\b(first|second|third|fourth|last)\b", turn.text, re.I) or re.search(r"\b(?:semester|sem) ([1-6])\b", turn.text, re.I)
    if turn.context.kind != "plan" or match is None or turn.named:
        return None
    word = match.group(1).lower()
    index = int(word) - 1 if word.isdigit() else {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": len(turn.context.plan) - 1}[word]
    if not 0 <= index < len(turn.context.plan):
        return None
    graded = [c for c in known_courses(turn, turn.context.plan[index]) if c.gpa is not None]
    if not graded:
        return None
    worst = min(graded, key=lambda c: c.gpa or 4)
    turn.text, turn.named = f"replace {worst.course_id} with something easier", [worst.course_id]
    reply = plan_edits.edit(session, turn)
    if reply:
        reply.text = f"The heaviest course in semester {index + 1} is **{worst.course_id}** ({gpa(worst)}), so I took that one out.\n{reply.text}"
    return reply


def term_shift(session: Session, turn: Turn) -> Reply | None:
    """"And the year before that?" after a question about one term."""
    if not turn.history or turn.named or turn.context.kind == "plan":
        return None
    match = re.search(r"\b(spring|summer|fall)\s*(20\d\d)\b", turn.history[-1], re.I)
    if match is None:
        return None
    year = int(match.group(2)) + (1 if turn.has("after|later|next") else -1)
    turn.text = f"grades in {match.group(1)} {year}"
    return advice.term_stats(session, turn)


def ece_numbers(session: Session, turn: Turn) -> Reply | None:
    """"Is any of them cross-listed?": check each one."""
    courses = known_courses(turn, turn.context.courses)
    if turn.named or len(courses) < 2:
        return None
    twins = [c for c in courses if c.aliases]
    lead = f"Yes: {listing(f'**{c.course_id}** is also {bold(c.aliases)}' for c in twins)}." if twins else f"No, none of these {len(courses)} has a second ECE or CS number."
    return say(turn, "cross_listing", [lead], courses)


def instead_path(session: Session, turn: Turn) -> Reply | None:
    """"And if I did 441 instead?" right after "when can I take 444?"."""
    if len(turn.named) != 1 or not any(re.search(r"\b(?:chain|earliest|how long|how soon|get to|path|until i can)\b", text, re.I) for text in [turn.text, *turn.history[-2:]]):
        return None
    course = turn.catalog.get(turn.named[0])
    return plans.path_to(turn, course) if course else None


def because(session: Session, turn: Turn) -> Reply | None:
    """"Since CS 233 requires CS 225, I'll wait": is the reason true?"""
    match = re.search(r"\b(?:since|because) ([A-Z]{2,4} \d{3}) (?:requires?|needs?) ([A-Z]{2,4} \d{3})\b", turn.text, re.I)
    course = turn.catalog.get(match.group(1)) if match else None
    if match is None or course is None:
        return None
    clauses = clauses_with(course, turn.catalog.expand([match.group(2)]))
    if not clauses:
        lead = f"That isn't right: **{match.group(2)}** is not a prerequisite of **{course.course_id}**. It needs {requirements(course.clauses) or 'no courses'}."
    elif any(c.concurrent_ok for c in clauses):
        rest = [c for c in course.clauses if c not in clauses]
        lead = f"Not quite. You can take **{match.group(2)}** in the same semester as **{course.course_id}**, so there is no need to wait for it."
        if rest:
            lead += f" First you need {requirements(rest)}."
    else:
        lead = f"Right about the rule: **{course.course_id}** needs {requirements(clauses)} first."
    return say(turn, "requires", [lead, f"Catalog text: {course.prerequisite_text}"], [course], course.course_id)


_SHAPES: tuple[tuple[str, Callable[[Session, Turn], Reply | None]], ...] = (
    (r"\b(?:since|because) (?:ECE|CS) \d{3} (?:requires?|needs?)\b", because),
    (r"\binstead\b", instead_path),
    (r"\bback[- ]to[- ]back\b|\bthen\b.*\b(?:ECE|CS) \d{3}\b.*\bmake sense\b|\b(?:ECE|CS) \d{3} (?:next|the following) (?:fall|spring|semester|year)\b.*\b(?:sense|ok|okay|good|work)\b", in_sequence),
    (r"\blocked out\b|\bclos\w+ (?:any )?doors\b|\bmiss out on\b", locked_out),
    (r"\b(?:pair|combine|balance|go(?:es)? well|go(?:es)? with)\b.*\bwith\b", pair_with),
    (r"\b(?:swap|replace|make|change|switch)\b.*\b(?:semester|sem|term)\b.*\b(?:lighter|easier|chill\w*|less math\w*)\b", lighter_term),
    (r"\b(?:the )?(?:year|one) (?:before|after|prior|earlier)\b", term_shift),
    (r"\b(?:any|which|are|is)\b.*\b(?:them|those|these)\b.*\bcross-?listed\b", ece_numbers),
    (r"\bnext\b.*\b(?:more|mostly|only|lots of) (?:coding|programming|software)\b", coding_next),
    (r"\b(?:what|which|any)\b.*\b(?:classes|courses)\b.*\b(?:can|could) i (?:still |even )?(?:take|do) without\b", open_without),
    (r"\b(?:easiest|easy|chill)\b.*\b(?:not (?:a|an) \w+ major|non-?majors?|gen ?eds?)\b|\b(?:even|anything|something|smth) (?:even )?easier\b(?! (?:than|to) (?:ECE|CS))", gentle_start),
    (r"\b(?:haven't|havent|have not|didn't|never)\b[^.?]*\b(?:yet|still)\b.*\b(?:bad|ok|okay|problem|late|behind|fine)\b", not_yet),
    (r"\bwhen (?:can|could|will|do) i (?:actually |finally |even )?(?:get to )?(?:take|start|do)\b", when_can_i),
    (r"^\W*(?:ok |so |and )*(?:what(?:'?s| is) )?(?:the |its )?(?:avg|average) gpa\W*(?:of |for )?(?:it|that|this|(?:ECE|CS) \d{3})?\W*$", average),
    (r"\b(?:easier|harder|better|tougher)\b.*\b(?:intro|early|first|beginner) (?:classes|courses)\b", cs_or_ece),
    (r"\b(?:try|take|do|start) both\b", one_of_each_side),
    (r"\b(?:total|altogether|overall|in all|add up|combined)\b.*\b(?:credits?|hours|gpa)\b|\b(?:credits?|hours|gpa)\b.*\b(?:total|altogether|overall|in all|combined)\b", plan_total),
    (r"\b(?:retak(?:e|ing)|re-take|take (?:it|that|this) (?:again|over)|repeat (?:it|the class|the course))\b", retake),
    (r"\b(?:push|delay|postpone|put off|move|hold off)\w*\b.*\b(?:later|next year|back|off|a semester|a year|until)\b", postpone),
    (r"\bhow many (?:people|students|kids)\b.*\b(?:usually|normally|typically|on average)\b|\b(?:usual|typical|normal) (?:class )?(?:size|enrollment)\b", usual_size),
    (r"\bif i (?:take|took|do|did|finish)\b.*\bwhat (?:can|could|would|will|does|do|classes|courses)\b|\b(?:say|suppose|assume) i (?:take|do|finish)\b.*\b(?:open|unlock|next|after)", after_taking),
    (r"\b(?:need|require|have to take|necessary)\w*\b.*\bfor (?:either|both|those|these|them|any of)\b", needed_for),
    (r"\b(?:alternative|substitute|replacement) (?:to|for)\b", instead_of_other),
    (r"\b(?:people|students|everyone|they|ppl|folks) (?:usually |normally |tend to )?(?:like|prefer|enjoy|love|recommend)\b|\bmore (?:popular|fun|interesting|enjoyable)\b", opinion),
    (r"\b(?:least|less|most|more) (?:amount of )?(?:cod(?:e|ing)|programming)\b", least_coding),
    (r"\b(?:won't|will not|doesn't|don't|not|isn't|aren't|nothing|less|unlike)\b[^.?!]{0,25}\b(?:feel|be|look)? ?like (?:that|it|this|ECE \d{3}|CS \d{3})\b", unlike),
    (r"\b(?:both|all|them|those|the 2|the 3)\b.*\b(?:with|plus|and|on top of)\b.*" + _CRS, all_together),
    (r"\b(?:which|what)(?: other)? (?:course|class|one)s? (?:does|do|would|covers? (?:it|that)|has (?:it|that))\b(?:,? (?:then|cover (?:it|that)))?\W*$", which_does),
    (r"\bchange (?:your|the|that|ur) (?:answer|pick|mind|recommendation|advice|choice)\b|\bstill (?:your pick|say|recommend)\b", still_your_pick),
    (r"\bswitch\w* (?:to|into) (?:cs|ece|computer|comp e)\b.*\b(?:easier|harder|better grades)\b", cs_or_ece),
    (r"\b(?:never|don't|without|skip|not)\b.*\b(?:still|left|anything|any)\b.*\b(?:open|possible|available|take|do|left)\b", without_it),
    (r"\b(?:swap|replace|switch|trade)\b.*\b(?:worst|lowest|hardest|toughest)\b", swap_extreme),
    (r"\b(?:credits?|hours|prerequisites?)\b.*\b(?:MATH|PHYS|STAT|IE|SE|TAM|BADM) \d{3}.*\b(?:need|require|credits?)", of_outside),
    (r"\b(?:between|or|vs\.?|versus)\b.*\b(?:grades?|gpas?|prerequisites?|easier|harder|shorter|faster)\b", two_areas),
    (r"\b(?:let me|allow|open|unlock|count|get me|accept|good for)\b", retired),
)


def answer(session: Session, turn: Turn) -> Reply | None:
    for pattern, function in _SHAPES:
        if re.search(pattern, turn.text, re.I) and (reply := function(session, turn)):
            return reply
    return None
