"""Semester plans and the way to a course."""

from __future__ import annotations

import re

from sqlalchemy.orm import Session

from app.services.advisor.catalog import Catalog, CourseFacts
from app.services.advisor.context import ConversationContext, PlanOptions, Selection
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
from app.services.advisor.planning import HARD_GPA, build_plan, courses_needed, first_conflict, in_semesters, is_hard, same_term_outside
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
_ASK = (
    r"(?:make|build|give|create|need|want|help)(?: \w+){0,5} (?:plan|schedule|roadmap)|plan (?:my|out|the|for|next)|"
    r"(?:next|my) (?:[2-4]|few|couple(?: of)?) semesters|\d[- ]?(?:course|semester|class) (?:plan|schedule)|"
    r"what (?:should|can|do) i take (?:next|this) (?:year|semester|term)|map out|course plan"
)
_SAME_PLAN = r"why (?:that|this) order|too heavy|too much|lighter|easier|hard (?:ones?|classes|courses)|hard class|swap|replace|instead|drop|remove|move|add"


def way_to(turn: Turn) -> Reply | None:
    """"Fastest path to CS 433", "what do I still need for ECE 411, in order?"."""
    how_long = turn.has("how (?:long|many semesters|many terms)")
    asks = how_long or turn.has(
        r"(?:fastest|quickest|shortest) (?:path|way|route)|path to|get (?:to|into)|what order|in order|which order|"
        r"what do i (?:still )?need|from (?:zero|scratch)|before i can|roadmap to|when (?:should|can|could) i take|"
        r"work (?:up|my way) to"
    )
    if not asks or (turn.has("what do i need") and not turn.done and not turn.has("order|still|path")):
        return None
    group = turn.several() if turn.has("them|those|these|both") and not turn.named else []
    if len(group) >= 2:
        return order_of(turn, group)
    target = turn.one()
    if target is None and how_long and turn.context.courses:
        target = turn.context.courses[-1]
    course = turn.catalog.get(target) if target else None
    return path_to(turn, course) if course else None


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
    lead = f"{name} is {before} semester{'s' if before != 1 else ''} of prerequisites away{'' if done else ', starting from zero'}. The shortest order:"
    lines = [f"{number}. {_term_line(turn.catalog, term)}" for number, term in enumerate(terms, 1)]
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


def start_here(session: Session, turn: Turn) -> Reply | None:
    """A first-year student: name the first courses, then where they lead."""
    fresh = turn.has(r"freshm[ae]n|first[- ]year|incoming|new student|never (?:coded|programmed)|no (?:programming|coding) experience|beginner")
    if turn.named or turn.done or not fresh or not turn.has("what|which|where|start|first|should|take"):
        return None
    return first_courses(session, turn)


def first_courses(session: Session, turn: Turn) -> Reply:
    subject = subject_of(turn)
    if not turn.has("ece|cs|compe|computer|electrical"):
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


def plan(session: Session, turn: Turn) -> Reply | None:
    return make_plan(session, turn) if turn.has(_ASK) else None


def make_plan(session: Session, turn: Turn, keep: list[str] | None = None, lead: str = "") -> Reply:
    """A new plan from the limits in the message. ``keep`` courses come first."""
    options = PlanOptions()
    if match := re.search(r"\b([1-6])\b[- ]?(?:semesters?|terms?)", turn.text, re.I):
        options.terms = int(match.group(1))
    elif turn.has("next semester|this semester|next term"):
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
    reply = _render(turn, terms, Selection(), options, lead)
    reply.context.focus = [target.course_id]
    return reply


def _read_hard_limit(turn: Turn, options: PlanOptions) -> None:
    match = re.search(r"\b(?:most|max|maximum|only|handle)\D{0,12}(one|\d)\b[^.?!]{0,10}\bhard", turn.text, re.I)
    if match:
        options.max_hard = 1 if match.group(1) == "one" else min(5, int(match.group(1)))


def _wanted(session: Session, turn: Turn, selection: Selection, subject: str) -> list[str]:
    if selection.direction or selection.topics:
        pool = selection.model_copy(update={"subject": selection.subject})
        by_gpa = selection.order == "gpa_high"
        pool.order = "fit"
        found = [c for c in select(session, turn, pool) if c.number < 500 or selection.graduate]
        if by_gpa:
            found.sort(key=lambda c: -(c.gpa or 0))
        return [c.course_id for c in found[:14]]
    base = [i for i in FOUNDATIONS[subject] if i not in turn.done_set and i not in selection.excluded]
    if selection.min_gpa:
        base = [i for i in base if (c := turn.catalog.get(i)) and (c.gpa or 0) >= selection.min_gpa]
    return base


def show_plan(
    session: Session, turn: Turn, selection: Selection, options: PlanOptions, lead: str,
    keep: list[str] | None = None,
) -> Reply:
    """Build a plan; ``keep`` lists planned courses that should stay."""
    subject = subject_of(turn)
    wanted = _wanted(session, turn, selection, subject)
    if keep:
        wanted = list(dict.fromkeys([*keep, *wanted]))
    made = build_plan(turn.catalog, wanted, turn.done_set, options, subject)
    if not made.terms:
        return Reply("plan", "I couldn't build a plan with those limits. Tell me which courses you've completed and what you want to work toward.", [], turn.context)
    goal = selection.direction or (selection.topics[0] if selection.topics else None)
    if not lead:
        what = f"toward {topic_label(goal)}" if goal else f"with common early {subject} courses"
        lead = f"Here is a {len(made.terms)}-semester plan {what}:" if len(made.terms) > 1 else f"For next semester, {what}:"
    return _render(turn, made.terms, selection, options, lead)


def _render(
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
            flag = f", {course.credit_hours}{flag}"
            lines.append(f"- **{item}: {course.title}** — GPA {gpa(course)}{flag}. {why}")
    worst = max(sum(is_hard(turn.catalog.get(i)) for i in term) for term in terms)
    if worst <= options.max_hard:
        notes = [f"I kept at most {options.max_hard} course{'s' if options.max_hard != 1 else ''} with an average GPA under {HARD_GPA} per semester."]
    else:
        notes = [f"One semester now has {worst} courses with an average GPA under {HARD_GPA}, which is a heavy load."]
    if options.max_credits:
        notes.append(f"Each semester stays within {options.max_credits} credit hours, counting the lower option of variable-credit courses.")
    if selection.no_math:
        notes.append("I left out courses that look math-heavy.")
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
        if other != item and (c := turn.catalog.get(other))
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


def change_plan(session: Session, turn: Turn) -> Reply | None:
    if not turn.has(_SAME_PLAN + "|why|something else|anything else|semesters?|put|include|per term"):
        return None
    return edit_plan(session, turn)


def edit_plan(session: Session, turn: Turn) -> Reply | None:
    context = turn.context
    if context.kind != "plan" or not context.plan:
        return None
    options = (context.options or PlanOptions()).model_copy()
    selection = (context.selection or Selection()).model_copy(deep=True)
    if turn.has("why"):
        picked = turn.named or turn.ordinal
        return explain_plan(turn, picked[:1])
    if edited := _edit(turn, selection, options):
        return edited
    if resized := _resize(session, turn, selection, options):
        return resized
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

    gone = [*turn.named, *turn.ordinal] or (context.focus[:1] if turn.says_it else [])
    if not gone and turn.topics:
        gone = [i for i in context.courses if (c := turn.catalog.get(i)) and any(topic_score(c, t) > 0 for t in turn.topics)][:1]
    if turn.has("drop|remove|swap|replace|something else|anything else|instead") and gone:
        selection.excluded = list(dict.fromkeys([*selection.excluded, *gone]))
        selection, _ = read_limits(turn, selection)
        selection.open_only, selection.order = False, "fit"
        return show_plan(session, turn, selection, options, f"Without {bold(gone)}, the plan becomes:",
                          [i for i in context.courses if i not in gone])
    return None


def _resize(session: Session, turn: Turn, selection: Selection, options: PlanOptions) -> Reply | None:
    """"Make it 3 semesters", "only 2 classes per semester"."""
    per_term = re.search(r"\b([1-5]) (?:courses?|classes|class)\b", turn.text, re.I)
    terms = re.search(r"\b([1-6]) (?:semesters?|terms?)\b", turn.text, re.I)
    if per_term is None and terms is None:
        return None
    if per_term:
        options.per_term = int(per_term.group(1))
    if terms:
        options.terms = int(terms.group(1))
    lead = f"With {options.terms} semester{'s' if options.terms != 1 else ''} and up to {options.per_term} courses each:"
    return show_plan(session, turn, selection, options, lead, turn.context.courses)


def _edit(turn: Turn, selection: Selection, options: PlanOptions) -> Reply | None:
    """"Add ECE 385", "move the second one to semester 1"."""
    old = turn.context.plan
    move = turn.has("move|put|push|switch|shift")
    picked = turn.named or turn.ordinal or (turn.context.focus[:1] if turn.says_it else [])
    if len(picked) != 1 or not (move or turn.has("add|include|fit in")) or turn.has("don'?t|without|instead"):
        return None
    item = picked[0]
    course = turn.catalog.get(item)
    if course is None:
        return None
    name = f"**{item}**"
    if item in turn.done_set:
        return Reply("plan", f"You've already completed {name}, so it doesn't need a place in the plan.", turn.context.courses, turn.context)
    where = re.search(r"\b(?:semester|term|sem) ([1-6])\b|\b(first|second|third|next|last|earlier|later) (?:semester|term|sem)\b|\b(earlier|later)\b", turn.text, re.I)
    rest = [[i for i in term if i != item] for term in old]
    now = next((n for n, term in enumerate(old) if item in term), None)
    slots: list[int] = list(range(len(old)))
    if where:
        word = (where.group(2) or where.group(3) or "").lower()
        slot = int(where.group(1)) - 1 if where.group(1) else {
            "first": 0, "next": 0, "second": 1, "third": 2, "last": len(old) - 1,
            "earlier": (now or 0) - 1, "later": (len(old) - 1 if now is None else now + 1),
        }[word]
        slots = [slot]
    elif now is not None:
        return Reply("plan", f"{name} is already in semester {now + 1}.", turn.context.courses, turn.context)
    conflict = None
    for slot in slots:
        if not 0 <= slot <= min(len(old), 5):
            continue
        terms = [list(term) for term in rest] + ([[]] if slot == len(old) else [])
        if len(terms[slot]) >= 5:
            continue
        terms[slot].append(item)
        terms = [term for term in terms if term]
        conflict = first_conflict(turn.catalog, terms, turn.done_set)
        if conflict is None:
            options.terms, options.per_term = len(terms), max(options.per_term, *(len(t) for t in terms))
            reply = _render(turn, terms, selection, options, f"Done, {name} is in semester {slot + 1}:")
            reply.context.focus = [item]
            return reply
    if conflict is None:
        return None
    blocked, needs = conflict
    place = f"in semester {slots[0] + 1}" if len(slots) == 1 else "in this plan yet"
    text = f"That doesn't work {place}: **{blocked}** needs {requirements(needs)} in an earlier semester. I left the plan as it was."
    return Reply("plan", text, turn.context.courses, turn.context)


def explain_plan(turn: Turn, picked: list[str]) -> Reply:
    lines = ["Two things decide the order: prerequisites, then keeping low-GPA courses apart."]
    if picked and (first := turn.catalog.get(picked[0])) and (reasons := [r for r in reasons_for(turn, first) if "tagged" in r or "catalog text" in r]):
        lines.append(f"**{first.course_id}** is there because {listing(reasons)}.")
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
