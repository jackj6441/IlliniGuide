"""Semester plans and the way to a course."""

from __future__ import annotations

import re

from sqlalchemy.orm import Session

from app.services.advisor.catalog import Catalog, CourseFacts
from app.services.advisor.context import ConversationContext, PlanOptions, Selection
from app.services.advisor.goals import goal_by_key, goal_of
from app.services.advisor.language import Turn, read_limits
from app.services.advisor.lists import reasons_for, select
from app.services.advisor.phrases import (
    Reply,
    about_courses,
    bold,
    gpa,
    listing,
    requirements,
    restrictions,
    summary,
)
from app.services.advisor.planning import _hours, HARD_GPA, build_plan, courses_needed, in_semesters, is_hard, same_term_outside
from app.services.advisor.topics import topic_label, topic_score
from app.services.tools.directions import find_direction

# Common early courses, used when the student names no goal. Not a degree map.
FOUNDATIONS = {
    "ECE": ["ECE 110", "ECE 120", "ECE 220", "ECE 210", "ECE 385", "ECE 313", "ECE 310", "ECE 391",
            "ECE 329", "ECE 340", "ECE 342", "ECE 330", "ECE 411", "ECE 408", "ECE 425"],
    "CS": ["CS 124", "CS 128", "CS 173", "CS 225", "CS 222", "CS 233", "CS 361", "CS 341", "CS 357",
           "CS 374", "CS 421", "CS 411", "CS 440"],
}
NOT_A_DEGREE_MAP = (
    "This only uses catalog prerequisites and grades. I don't have degree requirements, so check it with an advisor."
)


def path_to(turn: Turn, course: CourseFacts) -> Reply:
    """The shortest semester order that ends with ``course``."""
    done = turn.done_set
    subject = subject_of(turn, course.department)
    needed = courses_needed(turn.catalog, course.course_id, done, subject)
    name = f"**{course.course_id}**"
    other = restrictions(course)
    also = f"Also check: {other}." if other else ""
    hard = f"It averages a {gpa(course)} GPA over {course.students:,} students." if turn.has("hard|difficult") and course.gpa else ""
    if needed == {course.course_id}:
        have = f": you have its prerequisites ({requirements(course.clauses)})" if course.clauses else ": it lists no required courses"
        return about_courses("path", "\n".join(filter(None, [f"You can take {name} now{have}.", hard, also])), [course.course_id])
    terms = in_semesters(turn.catalog, needed, done)
    before = len(terms) - 1
    seasons = _seasons(turn, len(terms))
    lead = f"{name} is {before} semester{'s' if before != 1 else ''} of prerequisites away{'' if done else ', starting from zero'}. The shortest order:"
    if seasons:
        lead = f"The earliest is **{seasons[-1]}**, if each course is offered when you need it:"
    lines = [f"{seasons[number - 1] + ': ' if seasons else f'{number}. '}{_term_line(turn.catalog, term)}" for number, term in enumerate(terms, 1)]
    outside = sorted(item for item in needed if turn.catalog.get(item) is None)
    notes = [hard, also]
    if outside:
        notes.append(f"{listing(outside)} {'is' if len(outside) == 1 else 'are'} outside ECE/CS and may have prerequisites I can't see.")
    choices = [str(clause) for clause in course.clauses if " or " in str(clause)]
    if choices:
        notes.append(f"{course.course_id} accepts alternatives: {'; '.join(choices)}.")
    limited = [i for i in sorted(needed) if (c := turn.catalog.get(i)) and "restricted" in restrictions(c).lower()]
    if limited:
        notes.append(f"{listing(limited)} {'has' if len(limited) == 1 else 'have'} major restrictions.")
    notes.append("It assumes each course is offered when you need it.")
    order = [item for term in terms for item in term if turn.catalog.get(item)]
    return about_courses("path", "\n".join([lead, *lines, *filter(None, notes)]), order, [course.course_id])


def _seasons(turn: Turn, count: int) -> list[str]:
    """"Starting this spring": name the terms instead of numbering them."""
    match = re.search(r"\b(?:start\w*|from|begin\w*)\b[^.?!]{0,15}\b(spring|fall)\b(?: (20\d\d))?", turn.text, re.I)
    if match is None:
        return []
    spring, year = match.group(1).lower() == "spring", int(match.group(2) or 0)
    names = []
    for number in range(count):
        later = (number + (0 if spring else 1)) // 2
        word = "spring" if (number % 2 == 0) == spring else "fall"
        names.append(f"{word} {year + later}" if year else word if not later else f"{word}, {later} year{'s' if later > 1 else ''} later")
    return names


def order_of(turn: Turn, group: list[str]) -> Reply | None:
    """"What order should I take them in?" for the courses on screen."""
    wanted = [item for item in group if item not in turn.done_set][:6]
    subject = subject_of(turn)
    needed: set[str] = set()
    for item in wanted:
        # The others are coming anyway, so they count when picking options.
        others = turn.catalog.expand([*needed, *(i for i in wanted if i != item)])
        needed |= courses_needed(turn.catalog, item, turn.done_set | others, subject)
    if not needed:
        return None
    terms = in_semesters(turn.catalog, needed, turn.done_set, per_term=3)
    lines = [f"In this order, so every prerequisite comes first:"]
    lines += [f"{number}. {_term_line(turn.catalog, term)}" for number, term in enumerate(terms, 1)]
    added = sorted(needed - set(wanted))
    if added:
        lines.append(f"I added {listing(added)} because the others need it.")
    order = [item for term in terms for item in term if turn.catalog.get(item)]
    return about_courses("path", "\n".join(lines), order, [])


def _term_line(catalog: Catalog, term: list[str]) -> str:
    parts = []
    for item in term:
        course = catalog.get(item)
        parts.append(f"**{item}** ({course.title}, GPA {gpa(course)})" if course else f"**{item}**")
    return " + ".join(parts)


def subject_of(turn: Turn, default: str = "") -> str:
    """The student's side of the department pair, from words or record."""
    words = re.sub(r"\b(?:ECE|CS) \d{3}\b", " ", turn.text)
    if re.search(r"\b(?:ece|compe|comp e|computer engineering|electrical|ee)\b", words, re.I):
        return "ECE"
    if re.search(r"\b(?:cs|computer science)\b", words, re.I):
        return "CS"
    subjects = [item.split()[0] for item in [*turn.done, *turn.context.courses]]
    counts = {name: subjects.count(name) for name in ("ECE", "CS")}
    if counts["ECE"] != counts["CS"]:
        return max(counts, key=lambda name: counts[name])
    return default or "ECE"


# --- where to start ----------------------------------------------------------

_START = {"ECE": (["ECE 110", "ECE 120"], ["ECE 220", "ECE 210"]), "CS": (["CS 124"], ["CS 128", "CS 173", "CS 225"])}


def _both_starts(turn: Turn) -> Reply:
    lead = "That's fine: the first courses assume no experience." if turn.has("never|no experience|beginner|scared") else "Try one first course from each side:"
    code, circuits = turn.catalog.get("CS 124"), turn.catalog.get("ECE 110")
    lines = [
        lead,
        f"- **CS 124** is the first programming course, and the start of CS. It lists only high-school math. Average GPA {gpa(code)}.",
        f"- **ECE 110** is the first electronics course, and the start of ECE. It lists no prerequisites. Average GPA {gpa(circuits)}.",
        "If you want to learn to program, or you're undecided, start with **CS 124**. Next come **CS 128** and **CS 173** for CS, or **ECE 120** and **ECE 220** for ECE. ECE 120 is restricted to ECE majors.",
        "Are you leaning toward software or hardware? I can lay out the next semesters.",
    ]
    return about_courses("start", "\n".join(lines), ["CS 124", "ECE 110"], ["CS 124"])


def first_courses(session: Session, turn: Turn) -> Reply:
    subject = subject_of(turn)
    named = [s for s, p in (("ECE", "ece|ee|comp ?e|electrical|computer engineering"), ("CS", "cs|computer science")) if turn.has(p)]
    # A question about programming, or a student who is undecided, gets both.
    if len(named) != 1 and find_direction(turn.text) is None and not any(turn.catalog.get(i) for i in turn.done) and (
        len(named) == 2 or turn.has("undeclared|undecided|not sure|programm\\w+|cod(?:e|ed|ing)|never")
    ):
        return _both_starts(turn)
    if not named:
        subject = "CS" if find_direction(turn.text) in ("ai_ml", "software_engineering", "data_science", "security") else "ECE"
    now, later = _START[subject]
    lines = [f"Start with {bold(now)}{'. You can take them in the same semester' if len(now) > 1 else ''}. That is the normal beginning for {subject}, and neither needs an earlier ECE/CS course." if len(now) > 1
             else f"Start with {bold(now)}. That is the normal beginning for {subject}."]
    for item in now:
        course = turn.catalog.get(item)
        if course is not None:
            lines.append(f"- **{item}: {course.title}** — {summary(course)} Average GPA {gpa(course)}.")
    lines.append(f"After that come {bold(later)}.")
    direction = find_direction(turn.text)
    ids = list(now)
    if direction is not None:
        found = select(session, turn, Selection(direction=direction))
        aims = [c for c in found if c.number >= 300 and c.number < 500 and c.department == subject][:3] or found[:3]
        if aims:
            lines.append(f"For {topic_label(direction)}, aim for:")
            for course in aims:
                needed = courses_needed(turn.catalog, course.course_id, turn.done_set, subject)
                way = in_semesters(turn.catalog, needed, turn.done_set)
                steps = " → ".join(" + ".join(term) for term in way)
                lines.append(f"- **{course.course_id}: {course.title}** — {steps}")
                ids.append(course.course_id)
    lines.append("Everyone starts here, so it's fine not to know this yet. Tell me what interests you and I'll look further ahead.")
    # "The first one" then means the first goal, not ECE 110.
    return about_courses("start", "\n".join(lines), [*ids[len(now):], *now], [])


# --- plans ------------------------------------------------------------------


def make_plan(session: Session, turn: Turn, keep: list[str] | None = None, lead: str = "") -> Reply:
    """A new plan from the limits in the message. ``keep`` courses come first."""
    options = PlanOptions()
    if match := re.search(r"\b([1-6])\b[- ]?(?:semesters?|terms?)", turn.text, re.I):
        options.terms = int(match.group(1))
    elif match := re.search(r"\b([1-3]) (?:years?|yrs?)\b", turn.text, re.I):
        options.terms = min(6, 2 * int(match.group(1)))
    elif turn.has("next semester|this semester|next term|(?:my )?last (?:semester|term)|final (?:semester|term)"):
        options.terms = 1
    elif turn.has("year"):
        options.terms = 2
    if match := re.search(r"(?<!CS )(?<!ECE )\b([1-5])[- ]?(?!hard|difficult|easy)(?:\w+ )?(?:courses?|classes|class)\b", turn.text, re.I):
        options.per_term = int(match.group(1))
    elif options.terms == 1:
        options.per_term = 3
    _read_hard_limit(turn, options)
    selection, _ = read_limits(turn)
    selection.open_only = False
    direction = find_direction(turn.text)
    if direction is None and not turn.topics and turn.context.selection is not None:
        direction, selection.topics = turn.context.selection.direction, turn.context.selection.topics
    selection.direction = direction
    if direction is None:
        selection.topics = turn.topics[:3] or selection.topics
        selection.any_topic = len(selection.topics) > 1
    if goal := goal_of(turn) or (None if turn.topics or find_direction(turn.text) else goal_by_key(turn.context.selection.goal if turn.context.selection else None)):
        selection.goal, selection.direction, selection.topics, selection.any_topic = goal.key, None, list(goal.topics), True
        direction = None
    if match := re.search(r"(?:no more than|at most|max(?:imum)?|under|up to|within|only)\s*(?:of\s*)?(\d{1,2}) (?:credits?|hours|credit hours)", turn.text, re.I):
        options.max_credits = max(1, min(24, int(match.group(1))))
        options.per_term = max(options.per_term, 3)
    if keep:
        selection.direction = direction or (turn.context.selection.direction if turn.context.selection else None)
    return show_plan(session, turn, selection, options, lead, keep)


def plan_until(turn: Turn, target: CourseFacts) -> Reply | None:
    """"Two classes a semester until I can take CS 418": only what it needs."""
    needed = courses_needed(turn.catalog, target.course_id, turn.done_set, subject_of(turn, target.department))
    if len(needed) < 2:
        return None
    options = PlanOptions()
    if match := re.search(r"\b([1-5]) (?:\w+ )?(?:courses?|classes|class)\b", turn.text, re.I):
        options.per_term = int(match.group(1))
    terms = in_semesters(turn.catalog, needed, turn.done_set, per_term=options.per_term)
    options.terms = min(6, len(terms))
    lead = f"With up to {options.per_term} of these per semester, you can take **{target.course_id}** in semester {len(terms)}:"
    if len(terms) > 6:
        return path_to(turn, target)
    reply = render(turn, terms, Selection(), options, lead)
    reply.context.focus = [target.course_id]
    return reply


def _read_hard_limit(turn: Turn, options: PlanOptions) -> None:
    match = re.search(r"\b(?:most|max|maximum|only|handle)\D{0,12}(one|\d)\b[^.?!]{0,10}\bhard", turn.text, re.I)
    if match:
        options.max_hard = 1 if match.group(1) == "one" else min(5, int(match.group(1)))


def passed_by(turn: Turn, item: str) -> bool:
    """True for CS 124 once CS 225 is done: a finished course accepts it."""
    if item in ("CS 124", "CS 128") and "ECE 220" in turn.done_set:
        return True  # CS 225 accepts ECE 220 as the programming background
    return any(item in clause.course_ids() for i in turn.done if (c := turn.catalog.get(i)) for clause in c.clauses)


def wanted_courses(session: Session, turn: Turn, selection: Selection, subject: str) -> list[str]:
    if selection.direction or selection.topics:
        pool = selection.model_copy(update={"subject": selection.subject})
        by_gpa = selection.order == "gpa_high"
        pool.order = "fit"
        found = [c for c in select(session, turn, pool) if c.number < 500 or selection.graduate]
        if by_gpa:
            found.sort(key=lambda c: -(c.gpa or 0))
        ids = [c.course_id for c in found[:14]]
        # Once the goal's own courses run out, common ones fill the plan.
        known = turn.catalog.expand([*ids, *selection.excluded]) | turn.done_set
        fill = [i for i in FOUNDATIONS[subject] if i not in known and not passed_by(turn, i) and (c := turn.catalog.get(i))
                and c.number >= 200 and (not selection.min_gpa or (c.gpa or 0) >= selection.min_gpa)
                and not (selection.no_math and c.is_math_heavy)]
        return [*ids, *fill]
    if selection.level or selection.no_math:
        pool = selection.model_copy(update={"open_only": False, "order": "gpa_high"})
        if found := [c.course_id for c in select(session, turn, pool) if (c.number < 500 or selection.graduate) and (c.credits or (0, 0))[0] >= 2 and not c.is_dormant][:20]:
            return found
    base = [i for i in FOUNDATIONS[subject] if i not in turn.done_set and not passed_by(turn, i) and i not in selection.excluded]
    if selection.min_gpa:
        base = [i for i in base if (c := turn.catalog.get(i)) and (c.gpa or 0) >= selection.min_gpa]
    return base


def show_plan(
    session: Session, turn: Turn, selection: Selection, options: PlanOptions, lead: str,
    keep: list[str] | None = None,
) -> Reply:
    """Build a plan; ``keep`` lists planned courses that should stay."""
    subject = subject_of(turn)
    wanted = wanted_courses(session, turn, selection, subject)
    if keep:
        wanted = list(dict.fromkeys([*keep, *wanted]))
    made = build_plan(turn.catalog, wanted, turn.done_set, options, subject)
    if not made.terms:
        return Reply("plan", "I couldn't build a plan with those limits. Tell me which courses you've completed and what you want to work toward.", [], turn.context)
    career = goal_by_key(selection.goal)
    goal = selection.direction or (selection.topics[0] if selection.topics else None)
    if not lead:
        what = f"toward {career.label if career else topic_label(goal or '')}" if goal else f"with {selection.level}00-level {subject} courses" if selection.level else f"with common early {subject} courses"
        lead = f"Here is a {len(made.terms)}-semester plan {what}:" if len(made.terms) > 1 else f"For next semester, {what}:"
    if len(made.terms) < options.terms:
        lead += f" (I stopped at {len(made.terms)}: nothing else fits your goal and limits.)"
    return render(turn, made.terms, selection, options, lead)


def render(
    turn: Turn, terms: list[list[str]], selection: Selection, options: PlanOptions, lead: str
) -> Reply:
    planned = [item for term in terms for item in term]
    lines = [lead]
    for number, term in enumerate(terms, 1):
        lines.append(f"\n**Semester {number}**")
        for item in term:
            course = turn.catalog.get(item)
            if course is None:
                lines.append(f"- **{item}** (outside ECE/CS; unlocks a later course)")
                continue
            why = _reason(turn, item, planned)
            flag = " — the hard one" if is_hard(course) else ""
            flag = f", {course.credit_hours.replace(" OR ", " or ")}{flag}"
            lines.append(f"- **{item}: {course.title}** — GPA {gpa(course)}{flag}. {why}")
    worst = max(sum(is_hard(turn.catalog.get(i)) for i in term) for term in terms)
    if worst <= options.max_hard:
        notes = [f"I kept at most {options.max_hard} course{'s' if options.max_hard != 1 else ''} with an average GPA under {HARD_GPA} per semester."]
    else:
        notes = [f"One semester now has {worst} courses with an average GPA under {HARD_GPA}, which is a heavy load."]
    if options.max_credits:
        over = [(n, h) for n, term in enumerate(terms, 1) if (h := _hours(turn.catalog, [i for i in term if turn.catalog.get(i)])) > options.max_credits]
        if over:
            notes.append(f"Careful: semester {over[0][0]} now has at least {over[0][1]} credit hours, over your limit of {options.max_credits}. Move or drop one to stay within it.")
        else:
            notes.append(f"Each semester stays within {options.max_credits} credit hours, counting the lower option of variable-credit courses.")
    if selection.min_gpa:
        notes.append(f"Every ECE/CS course averages at least {selection.min_gpa:g}, except where another course needs it." if any((c := turn.catalog.get(i)) and (c.gpa or 0) < selection.min_gpa for i in planned) else f"Every ECE/CS course averages at least {selection.min_gpa:g}.")
    if selection.no_math:
        mathy = [i for i in planned if (c := turn.catalog.get(i)) and c.is_math_heavy]
        notes.append(f"Still math-heavy: {listing(mathy)}, because the plan needs {'it' if len(mathy) == 1 else 'them'}." if mathy else "I left out courses that look math-heavy.")
    if not turn.done:
        notes.append("Tell me what you've already completed and I'll adjust it.")
    lines.append("\n" + " ".join([*notes, NOT_A_DEGREE_MAP]))
    context = ConversationContext(kind="plan", courses=planned, selection=selection, plan=terms, options=options)
    return Reply("plan", "\n".join(lines), [i for i in planned if turn.catalog.get(i)], context)


def _reason(turn: Turn, item: str, planned: list[str]) -> str:
    course = turn.catalog.get(item)
    assert course is not None
    later = [
        other for other in planned
        if other in planned[planned.index(item) + 1:] and (c := turn.catalog.get(other))
        and any(turn.catalog.expand([item]) & clause.course_ids() for clause in c.clauses)
    ]
    if later:
        return f"Opens {listing(later[:2])}."
    needs = turn.catalog.unmet(course, turn.done_set)
    beside = [c for c in needs if same_term_outside(turn.catalog, c)]
    if beside:
        return f"Take {requirements(beside)[: -len(', same semester is fine')]} in the same semester."
    if needs:
        return f"Possible after {requirements(needs)}."
    return "You have its prerequisites." if course.clauses and turn.done else "No earlier course needed." if not course.clauses else f"Needs {requirements(course.clauses)}."


def edit_plan(session: Session, turn: Turn) -> Reply | None:
    context = turn.context
    if context.kind != "plan" or not context.plan:
        return None
    options = (context.options or PlanOptions()).model_copy()
    selection = (context.selection or Selection()).model_copy(deep=True)
    if turn.has("why"):
        picked = turn.named or turn.ordinal
        return explain_plan(turn, picked[:1])
    if resized := _resize(session, turn, selection, options):
        return resized
    if turn.has("math") and turn.has("lighter|a lot|too much|less|slower|spread"):
        options.per_term, options.terms = max(1, options.per_term - 1), min(6, options.terms + 1)
        selection.no_math = False
        goal = goal_by_key(selection.goal)
        what = goal.label if goal else topic_label(selection.direction or (selection.topics[0] if selection.topics else "")) or "these courses"
        return show_plan(session, turn, selection, options, f"The math is a listed prerequisite for {what}, so I can't take it out. I can spread it over more semesters:")
    if turn.has("too (?:heavy|much|hard)|lighter|overload\\w*"):
        hard = [i for i in context.courses if is_hard(turn.catalog.get(i))]
        _read_hard_limit(turn, options)
        worst = max((sum(i in term for i in hard) for term in context.plan), default=0)
        if hard:
            named_hard = listing(f"{i} (GPA {gpa(turn.catalog.get(i))})" for i in hard)
            lead = f"By grades, the hard part is {named_hard}. No semester has more than {worst} of these."
        else:
            lead = f"By grades it isn't: every course averages at least {HARD_GPA}."
        if worst > options.max_hard or turn.has("lighter"):
            options.per_term = max(1, options.per_term - 1)
            return show_plan(session, turn, selection, options, f"{lead} A lighter version:")
        text = f"{lead}\nThat fits a limit of {options.max_hard} hard course{'s' if options.max_hard != 1 else ''} per semester. This counts only these technical courses; add your other classes. I have no data on weekly hours."
        return Reply("plan", text, context.courses, context)
    if turn.has("hard"):
        options.max_hard = 1
        return show_plan(session, turn, selection, options, "Here is the plan with hard courses kept apart:")

    return None


def _resize(session: Session, turn: Turn, selection: Selection, options: PlanOptions) -> Reply | None:
    """"Make it 3 semesters", "only 2 classes per semester"."""
    per_term = re.search(r"\b([1-5]) (?:courses?|classes|class)\b", turn.text, re.I)
    terms = re.search(r"\b([1-6]) (?:semesters?|terms?)\b", turn.text, re.I)
    cap = re.search(r"\b(\d{1,2}) (?:credits?|hours|credit hours)\b", turn.text, re.I)
    if cap and turn.has("only|max\\w*|at most|no more|limit|cap|under"):
        options.max_credits = max(3, min(24, int(cap.group(1))))
        return show_plan(session, turn, selection, options, f"With at most {options.max_credits} credit hours per semester:", turn.context.courses)
    if per_term is None and terms is None:
        return None
    if per_term:
        options.per_term = int(per_term.group(1))
    if terms:
        options.terms = int(terms.group(1))
    lead = f"With {options.terms} semester{'s' if options.terms != 1 else ''} and up to {options.per_term} courses each:"
    return show_plan(session, turn, selection, options, lead, turn.context.courses)


def explain_plan(turn: Turn, picked: list[str]) -> Reply:
    planned = [i for term in turn.context.plan for i in term]
    if len(picked) == 1 and (course := turn.catalog.get(picked[0])) and not turn.catalog.expand(picked) & set(planned):
        steps = in_semesters(turn.catalog, courses_needed(turn.catalog, course.course_id, turn.done_set, subject_of(turn)), turn.done_set)
        text = (f"**{course.course_id}** isn't in the plan at all. The earliest it could go is semester {len(steps)}: it needs "
                f"{requirements(turn.catalog.unmet(course, turn.done_set)) or 'nothing you are missing'}. Say “add {course.course_id}” and I'll fit it in.")
        return Reply("plan", text, turn.context.courses, turn.context)
    lines = ["Two things decide the order: prerequisites, then keeping low-GPA courses apart."]
    if picked and (first := turn.catalog.get(picked[0])) and (reasons := [r for r in reasons_for(turn, first) if "it fits" in r or "catalog text" in r]):
        lines.append(f"**{first.course_id}** is there because {listing(reasons)}.")
    asked = turn.named[:1] or turn.context.focus[:1]
    if turn.has("(?:not|isn't|cant?|can't)\\b[^?]*(?:first|earlier|sooner|semester 1)|right away|stopping|blocking") and asked and (one := turn.catalog.get(asked[0])):
        at = next((n for n, t in enumerate(turn.context.plan, 1) if one.course_id in t), 0)
        if at == 1:
            caution = f" The one caution: it averages {gpa(one)}, so keep the rest of that semester light." if (one.gpa or 4) < 3.0 else ""
            return Reply("plan", f"You can: **{one.course_id}** is already in semester 1 of this plan.{caution}", turn.context.courses, turn.context)
        missing = turn.catalog.unmet(one, turn.done_set)
        if at > 1 and missing:
            before = [i for t in turn.context.plan[: at - 1] for i in t if any(turn.catalog.expand([i]) & c.course_ids() for c in missing)]
            text = f"Because you don't have {requirements(missing)} yet, and **{one.course_id}** needs that first."
            if before:
                text += f" The plan puts {bold(before)} before it, so semester {at} is the earliest."
            return Reply("plan", text, turn.context.courses, turn.context)
    for number, term in enumerate(turn.context.plan, 1):
        for item in term:
            if picked and item not in picked:
                continue
            course = turn.catalog.get(item)
            if course is None:
                lines.append(f"- **{item}** comes in semester {number} because a later course needs it.")
                continue
            needs = requirements(course.clauses) if course.clauses else "nothing first"
            lines.append(f"- **{item}** (semester {number}): needs {needs}; average GPA {gpa(course)}. {_reason(turn, item, turn.context.courses)}")
    return Reply("plan", "\n".join(lines), turn.context.courses, turn.context)
