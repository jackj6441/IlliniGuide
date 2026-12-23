"""Choosing between courses, and taking courses together."""

from __future__ import annotations

from app.services.advisor.catalog import CourseFacts
from app.services.advisor.context import ConversationContext
from app.services.advisor.language import Turn, _NO_MATH
from app.services.advisor.phrases import (
    GPA_NOTE,
    Reply,
    about_courses,
    bold,
    gpa,
    listing,
    named,
    readiness,
    requirements,
    summary,
)
from app.services.advisor.planning import courses_needed, is_hard
from app.services.advisor.topics import topic_label, topic_score
from app.services.tools.directions import find_direction


def together(turn: Turn) -> Reply | None:
    """"Can I take A and B at the same time?"."""
    if not turn.has(
        r"(?:at )?the same (?:time|semester|term)|together|concurrently|simultaneously|while taking|alongside|both (?:next|this) semester|in one semester"
    ) or turn.has(r"what (?:should|can|could|else|goes)|what order|which"):
        return None
    ids = list(dict.fromkeys([*turn.named, *turn.just_taken])) if turn.named else []
    if len(ids) < 2:
        ids = turn.several()
    courses = [course for item in ids if (course := turn.catalog.get(item))][:4]
    return share_a_semester(turn, courses) if len(courses) >= 2 else None


def share_a_semester(turn: Turn, courses: list[CourseFacts]) -> Reply:
    """Whether these fit in one semester, and how heavy that would be."""
    chosen = [item.course_id for item in courses]
    done = turn.catalog.expand(item for item in turn.done if item not in chosen)
    problems, blocked_by_pair = [], False
    for course in courses:
        others = [item for item in chosen if item != course.course_id]
        missing = turn.catalog.unmet(course, done, others)
        in_pair = [c for c in missing if c.course_ids() & turn.catalog.expand(others)]
        if in_pair:
            blocked_by_pair = True
            problems.append(f"- **{course.course_id}** needs {requirements(in_pair)} finished first, not in the same semester.")
        elif missing:
            word = "you still need" if done else "needs"
            problems.append(f"- **{course.course_id}**: {word} {requirements(missing)}.")
    allowed = [
        f"**{course.course_id}** allows {requirements([c])}"
        for course in courses
        for c in course.clauses
        if c.concurrent_ok and c.course_ids() & turn.catalog.expand(i for i in chosen if i != course.course_id)
    ]
    doubt = turn.has("bad idea|too much|too hard|crazy|suicide|overkill|too heavy|realistic|doable|crazy|heavy|a lot|survive|insane|load|die|manageable")
    if blocked_by_pair:
        lead = f"No, not {bold(chosen)} together."
    elif problems and done:
        lead = f"Not yet. Nothing stops {bold(chosen)} from sharing a semester, but you're missing something first."
    elif problems:
        lead = f"Yes, {bold(chosen)} can share a semester once you have their other prerequisites."
    else:
        lead = f"It's allowed: you have what the catalog asks for {bold(chosen)}." if doubt else f"Yes. Nothing in the catalog stops you from taking {bold(chosen)} together."
    if allowed:
        lead += f" {'; '.join(allowed)}."
    hard = [item for item in courses if is_hard(item)]
    if len(hard) >= 2:
        load = f"It would be a heavy semester: {listing(f'{i.course_id} averages {gpa(i)}' for i in hard)}. I'd split them if you can."
    elif len(courses) >= 3:
        load = f"{'It is a lot, though: ' if doubt else ''}{len(courses)} technical courses at once, with average GPAs of {listing(f'{gpa(i)} ({i.course_id})' for i in courses)}. Doable for some, but moving one is safer."
    else:
        load = f"Average GPAs: {listing(f'{gpa(i)} for {i.course_id}' for i in courses)}."
    hours = [c.credits for c in courses if c.credits]
    if hours:
        low, high = sum(a for a, _ in hours), sum(b for _, b in hours)
        load += f" Together that is {low if low == high else f'{low}–{high}'} credit hours."
    blocked = {line.split("**")[1] for line in problems}
    if doubt and problems and (free := [i for i in chosen if i not in blocked]):
        load += f" You could take {bold(free)} now and the rest later."
    return about_courses("same_semester", "\n".join([lead, *problems, load]), chosen, [])


_CHOICE = (
    r"same|identical|harder|easier|worse|better|which|first|should i|worth|instead|or should|over|why|vs|versus|"
    r"compare|difference|bad idea|prefer|start with|between|bigger|larger|size|or"
)


def choose(turn: Turn) -> Reply | None:
    """A verdict first, then the facts behind it."""
    pointed = turn.points_back or turn.has("out of|better|worse|harder|easier|instead|first")
    ids = turn.named if len(turn.named) >= 2 else (turn.several() if pointed else [])
    courses = [course for item in ids if (course := turn.catalog.get(item))][:4]
    if len(courses) < 2 or not turn.has(_CHOICE) or (len(turn.ordinal) == 1 and len(turn.named) < 2):
        return None
    return choose_from(turn, courses)


def choose_from(turn: Turn, courses: list[CourseFacts]) -> Reply:
    first, second = courses[0], courses[1]
    if len(courses) == 2 and second.course_id in first.aliases:
        return about_courses(
            "choose_course",
            f"**{first.course_id}** and **{second.course_id}** are the same class listed under two numbers, so you can only take one of them.",
            [first.course_id, second.course_id],
        )
    verdict, winner = _verdict(turn, courses)
    lines = [verdict]
    for course in courses:
        lines.append(
            f"- {named(course)}: {summary(course)} Average GPA {gpa(course)}"
            f"{f' ({course.students:,} students)' if course.gpa is not None else ''}; {course.credit_hours or 'credit not listed'}; "
            f"{readiness(turn.catalog, course, turn.done_set)}."
        )
    if turn.has("harder|easier|worse|hard|gpa"):
        lines.append(GPA_NOTE)
    chosen = [item.course_id for item in courses]
    if turn.context.kind == "list" and set(chosen) <= set(turn.context.courses):
        # Still about the list: "take the first one out" must keep working.
        context = turn.context.model_copy(deep=True)
        order = sorted(chosen, key=lambda item: winner is None or item != winner.course_id)
        context.focus = order
    else:
        context = ConversationContext(courses=chosen, focus=[winner.course_id] if winner else [])
    return Reply("choose_course", "\n".join(lines), chosen, context)


def _verdict(turn: Turn, courses: list[CourseFacts]) -> tuple[str, CourseFacts | None]:
    graded = sorted((c for c in courses if c.gpa is not None), key=lambda c: c.gpa or 0)
    if turn.has("same") and not turn.has("same (?:time|semester)"):
        return f"No. The catalog lists these as two different courses. {_contrast(courses)}", None
    if turn.has("bigger|larger|biggest|class sizes?|sizes?|enrollment"):
        top = max(courses, key=lambda c: c.students)
        verdict = f"**{top.course_id}** is bigger: {listing(f'{c.students:,} ({c.course_id})' for c in courses)} graded students since 2021."
        if turn.has("gpas?|grades?") and len(graded) >= 2:
            verdict = f"**{graded[-1].course_id}** has the higher average GPA: {listing(f'{gpa(c)} ({c.course_id})' for c in courses)}. {verdict}"
        return verdict, top
    if turn.has("harder|worse|hardest|tougher|easier|easiest|bad as") and len(graded) >= 2:
        low, high = graded[0], graded[-1]
        if (high.gpa or 0) - (low.gpa or 0) < 0.1:
            return f"About the same: {listing(f'{c.course_id} averages {gpa(c)}' for c in graded)}.", None
        if turn.has("easier|easiest"):
            return f"By grades **{high.course_id}** is easier ({gpa(high)} against {gpa(low)}).", high
        return f"By grades **{low.course_id}** is harder ({gpa(low)} against {gpa(high)} for {high.course_id}).", low

    majors = [c for c in courses if c.is_ordinary]
    if len(majors) == 1 and len(courses) == 2:
        other = first_other(courses, majors[0])
        return f"**{majors[0].course_id}**: {other.course_id} is meant for non-majors or a special group.", majors[0]

    subject = "CS" if courses[0].department == "CS" else "ECE"
    for later in courses:
        needed = courses_needed(turn.catalog, later.course_id, turn.done_set, subject)
        before = [c for c in courses if c is not later and turn.catalog.expand([c.course_id]) & needed]
        named_in = [c for c in before if any(c.course_id in clause.course_ids() for clause in later.clauses)]
        if named_in:
            return f"Take **{named_in[0].course_id}** first: it is on the way to {later.course_id}.", named_in[0]

    reasons: list[str] = []
    pool = courses
    if turn.done:
        ready = [c for c in pool if turn.catalog.is_open(c, turn.done_set)]
        if len(ready) == 1:
            return f"**{ready[0].course_id}**: it is the only one you can take now.", ready[0]
        if ready and len(ready) < len(pool):
            blocked = [c.course_id for c in pool if c not in ready]
            reasons.append(f"you still miss something for {listing(blocked)}")
            pool = ready
    direction = find_direction(turn.text)
    goals = turn.topics
    scored = {c.course_id: sum(topic_score(c, t) for t in goals) + (1.0 if direction in c.tags else 0) for c in pool}
    if goals and not any(scored.values()):
        # Neither is about the goal: which one do the goal's courses need?
        leads = {c.course_id: [d.course_id for d in turn.catalog.dependents(c.course_id) if any(topic_score(d, t) >= 1 for t in goals)] for c in pool}
        top = max(pool, key=lambda c: len(leads[c.course_id]))
        if len(leads[top.course_id]) > min(len(found) for found in leads.values()):
            pool = [top]
            reasons.append(f"it is on the way to {listing(leads[top.course_id][:3])}, which cover {listing(topic_label(t) for t in goals)}")
    best = max(scored.values(), default=0)
    if best > 0 and sum(value == best for value in scored.values()) < len(pool):
        pool = [c for c in pool if scored[c.course_id] == best]
        label = listing(topic_label(t) for t in goals[:2]) if goals else topic_label(direction or "")
        reasons.append(f"it is the closest match to {label}")
    if len(pool) > 1 and turn.has("phd|research|theory|grad(?:uate)? school|master'?s|academia"):
        leads_to = {c.course_id: sum(d.number >= 500 for d in turn.catalog.dependents(c.course_id)) for c in pool}
        most = max(pool, key=lambda c: leads_to[c.course_id])
        if leads_to[most.course_id] > min(leads_to.values()):
            pool = [most]
            reasons.append(f"{leads_to[most.course_id]} graduate courses list it as a prerequisite, against {min(leads_to.values())} for the other")
    if _NO_MATH.search(turn.text):
        lighter = [c for c in pool if not c.is_math_heavy]
        if lighter:
            pool = lighter
            reasons.append("its description is the least mathematical")
    top = max(pool, key=lambda c: (c.gpa or 0, c.students))
    if len(pool) > 1 or not reasons:
        reasons.append(f"it has the highest average GPA ({gpa(top)})" if top.gpa is not None else "it is the best documented")
    neither = turn.has("first|start") and all(not c.clauses for c in courses)
    extra = " Neither needs the other, so you can take them in any order or together." if neither and len(courses) == 2 else ""
    if turn.has("difference|between") and not turn.has("should|which|better"):
        return f"They cover different things. {_contrast(courses)}", None
    caveat = " That is based on the catalog and grades only; what you want to learn matters more." if len(reasons) == 1 and "GPA" in reasons[0] else ""
    return f"I'd start with **{top.course_id}**: {listing(reasons)}.{extra}{caveat}", top


def first_other(courses: list[CourseFacts], one: CourseFacts) -> CourseFacts:
    return next(c for c in courses if c is not one)


def _contrast(courses: list[CourseFacts]) -> str:
    return " ".join(f"**{c.course_id}** is {c.title}." for c in courses)
