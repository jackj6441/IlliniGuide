"""Choose how to answer one message.

Handlers run in a fixed order, from the most specific question to the least,
and the first one that recognises the message answers it. Rules rather than a
model: every answer can be traced to one handler and tested.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from sqlalchemy.orm import Session

from app.services.advisor import compare, lists, plans, single
from app.services.advisor.catalog import load_catalog
from app.services.advisor.context import ConversationContext
from app.services.advisor.language import CHINESE_NOTE, Turn, understand
from app.services.advisor.phrases import Reply, about_courses, bold, fact_line, gpa, listing, requirements, summary
from app.services.advisor.topics import topic_label, topic_score
from app.services.tools.directions import DIRECTION_LABELS, find_direction
from app.services.tools.question_focus import small_talk

# Things students ask a university site that we have no data for, and who does.
_ELSEWHERE: tuple[tuple[str, str], ...] = (
    (r"housing|dorms?|roommates?|apartments?|dining|meal plans?", "University Housing"),
    (r"visas?|f-?1|i-?20|opt|cpt|immigration", "International Student and Scholar Services"),
    (r"tuition|financial aid|scholarships?|fafsa", "the Office of Student Financial Aid"),
    (r"parking|bus(?:es)?", "Facilities and Parking"),
    (r"admissions?|admitted|apply to (?:uiuc|the)|application deadline|transfer (?:in|into|to) (?:uiuc|cs|ece)", "the admissions office"),
    (r"(?:drop|add|registration|register) (?:deadline|date)|transcripts?|academic calendar", "the Office of the Registrar"),
    (r"weather|president|football|basketball|movies?|recipes?|stocks?|bitcoin|news", ""),
)
_THANKS = r"thx|thanks|thank you|ty|appreciate it|you're the best|you rock"


def respond(
    session: Session,
    message: str,
    completed: Sequence[str] = (),
    history: Sequence[str] = (),
    context: ConversationContext | None = None,
) -> tuple[Reply | None, str]:
    """The reply, if this engine has one, and the tidied question."""
    turn = understand(message, completed, history, context or ConversationContext(), load_catalog(session))
    reply = _answer(session, turn)
    if reply is not None and turn.assumed and reply.kind in ("eligibility", "same_semester", "path"):
        reply.text += (
            f"\n(I assumed you also have {listing(turn.assumed[:6])}, because your completed courses require them.)"
        )
    if reply is not None and turn.chinese:
        reply.text = f"{CHINESE_NOTE}\n\n{reply.text}"
    return reply, turn.text


def _answer(session: Session, turn: Turn) -> Reply | None:
    if reply := _outside(turn):
        return reply
    if small_talk(turn.text):
        return None
    for handler in (
        lambda: plans.start_here(session, turn),
        lambda: _why_this_one(turn) if not turn.has("order") else None,
        lambda: plans.change_plan(session, turn),
        lambda: _one_of_each(session, turn),
        lambda: plans.plan(session, turn),
        lambda: single.by_term(turn),
        lambda: single.offered(turn),
        lambda: compare.together(turn),
        lambda: plans.way_to(turn),
        lambda: _exact_prerequisites(turn),
        lambda: _missing_outside(turn),
        lambda: _what_if(turn),
        lambda: lists.swap(session, turn),
        lambda: lists.pick_from_shown(turn) if len(turn.named) < 2 and turn.points_back else None,
        lambda: lists.change_list(session, turn),
        lambda: _alongside(session, turn),
        lambda: single.unlocks(turn),
        lambda: lists.pick_from_shown(turn),
        lambda: _choice(turn),
        lambda: _other_department(turn),
        lambda: single.one_fact(turn) if len(turn.named) <= 1 else None,
        lambda: lists.search(session, turn),
        lambda: _follow_up_card(turn),
        lambda: _not_understood(turn),
    ):
        if reply := handler():
            return reply
    return None


def _outside(turn: Turn) -> Reply | None:
    if turn.named or turn.just_taken:
        return None
    if turn.has(_THANKS) and len(turn.text.split()) <= 9:
        return Reply("small_talk", "You're welcome, and good luck! Come back any time.", [], turn.context)
    for pattern, office in _ELSEWHERE:
        if turn.has(pattern):
            ask = f" {office} can help with that." if office else ""
            return Reply(
                "out_of_scope",
                f"I only know UIUC ECE and CS courses, so I can't answer that.{ask[:1]}{ask[1:2].upper()}{ask[2:]}\n"
                "I can help you pick courses, check prerequisites or plan a semester.",
                [], turn.context,
            )
    return None


def _one_of_each(session: Session, turn: Turn) -> Reply | None:
    """"I want one systems class and one ML class"."""
    if len(re.findall(r"\b(?:one|1|a)\b (?:[\w-]+ ){1,3}?(?:class|course|one)", turn.text, re.I)) < 2:
        return None
    lines, ids = ["One of each:"], []
    for part in re.split(r"\band\b|,", turn.text):
        direction = find_direction(part)
        if direction is None:
            continue
        selection, _ = lists.read_limits(turn)
        selection.direction, selection.open_only = direction, bool(turn.done)
        selection.order = "fit"
        found = [c for c in lists.select(session, turn, selection) if c.course_id not in ids]
        if found:
            ids.append(found[0].course_id)
            lines.append(f"{fact_line(turn.catalog, found[0], turn.done_set)} This is the {DIRECTION_LABELS[direction]} one.")
    if len(ids) < 2:
        return None
    return about_courses("pick_course", "\n".join(lines), ids, [])


def _why_this_one(turn: Turn) -> Reply | None:
    context = turn.context
    if not turn.has("why") or context.selection is None or len(turn.named) > 1:
        return None
    course_id = turn.one() or (context.courses[0] if context.courses and turn.has("recommend|suggest|those|these|them") else None)
    course = turn.catalog.get(course_id) if course_id else None
    if course is None or course.course_id not in context.courses:
        return None
    reasons = []
    selection = context.selection
    for topic in selection.topics:
        if topic_score(course, topic) > 0:
            reasons.append(f"its catalog text is about {topic_label(topic)}")
    if selection.direction and selection.direction in course.tags:
        reasons.append(f"it is tagged for {topic_label(selection.direction)}")
    if turn.done and turn.catalog.is_open(course, turn.done_set):
        reasons.append("you have its prerequisites")
    if course.gpa is not None and course.gpa >= 3.5:
        reasons.append(f"its average GPA is good ({gpa(course)})")
    elif course.gpa is not None:
        reasons.append(f"its average GPA is {gpa(course)}, which I weigh a little")
    text = f"I listed **{course.course_id}** because {listing(reasons)}.\nIt covers: {summary(course)}"
    reply = Reply("explain", text, [course.course_id], context.model_copy(deep=True))
    reply.context.focus = [course.course_id]
    return reply


def _exact_prerequisites(turn: Turn) -> Reply | None:
    """"What are the prerequisites for the first one?"."""
    if turn.named or not turn.has("prerequisites?") or turn.has("easiest|fewest|only|which|any"):
        return None
    if not (turn.says_it or len(turn.ordinal) == 1):
        return None
    course = turn.catalog.get(turn.one() or "")
    if course is None:
        return None
    reply = single.eligibility(turn, course)
    if turn.context.kind == "list":
        reply.context = turn.context.model_copy(update={"focus": [course.course_id]})
    return reply


def _other_department(turn: Turn) -> Reply | None:
    """MATH 241 or STAT 400: no details, but we know what needs it."""
    if len(turn.named) != 1 or turn.named[0].split()[0] in ("ECE", "CS"):
        return None
    item = turn.named[0]
    needed_by = [c for c in turn.catalog.dependents(item) if c.number < 500]
    lead = f"**{item}** isn't an ECE or CS course, so I don't have its details. Course Explorer has them."
    if not needed_by:
        return Reply("other_department", lead, [], turn.context)
    ids = [c.course_id for c in needed_by[:6]]
    more = f" and {len(needed_by) - 6} more" if len(needed_by) > 6 else ""
    return about_courses("other_department", f"{lead}\nIn ECE/CS it is a prerequisite, or one of the options, for {bold(ids, 'or') if not more else ', '.join(f'**{i}**' for i in ids) + more}.", ids, [])


def _missing_outside(turn: Turn) -> Reply | None:
    """"I haven't done PHYS 212 yet, is that a problem?"."""
    missing = turn.not_taken[:1] or [i for i in turn.named[:1] if turn.catalog.get(i) is None]
    if not missing or not turn.has("problem|matter|okay|ok|fine|issue|yet|either"):
        return None
    item = missing[0]
    shown = [c for i in [*turn.context.focus, *turn.context.courses] if (c := turn.catalog.get(i))]
    shown = list({c.course_id: c for c in shown if c.course_id != item}.values())
    needs = [c for c in shown if any(item in clause.course_ids() for clause in c.clauses)]
    blocked = [
        c for c in needs
        if any(item in clause.course_ids() and not clause.concurrent_ok for clause in turn.catalog.unmet(c, turn.done_set))
    ]
    free = [c for c in shown if c not in blocked and turn.catalog.is_open(c, turn.done_set)]
    if blocked:
        lead = f"Yes, it blocks {bold(c.course_id for c in blocked)} until you finish **{item}** or an accepted alternative."
        ids = [c.course_id for c in blocked]
    elif needs:
        lead, ids = f"Not a blocker: {bold(c.course_id for c in needs)} accepts something you have, or allows {item} in the same semester.", [c.course_id for c in needs]
    elif shown:
        lead, ids = f"No, {bold(c.course_id for c in shown[:3])} {'does' if len(shown) == 1 else 'do'} not list **{item}** as a prerequisite.", [c.course_id for c in shown[:3]]
    else:
        return None
    course = turn.catalog.get(item)
    lines = [lead]
    if course is not None and blocked:
        open_now = turn.catalog.is_open(course, turn.done_set)
        first = "you can take it now" if open_now else f"it needs {requirements(turn.catalog.unmet(course, turn.done_set))} first"
        lines.append(f"So the order is **{item}** ({first}), then {bold(ids)}.")
    if free:
        lines.append(f"{bold(c.course_id for c in free)} {'is' if len(free) == 1 else 'are'} still open to you.")
    return about_courses("eligibility", "\n".join(lines), [*ids, *(c.course_id for c in free)], ids[:1])


def _what_if(turn: Turn) -> Reply | None:
    """"What if I also take STAT 400?" re-checks the course in focus."""
    if not turn.has("what if|if i (?:also )?take|suppose") or not turn.context.focus or turn.has("bad|badly|fail|poorly"):
        return None
    target = turn.catalog.get(turn.context.focus[0])
    extra = [item for item in turn.named if item != turn.context.focus[0]]
    if target is None or not extra:
        return None
    before = turn.catalog.unmet(target, turn.done_set)
    after = turn.catalog.unmet(target, turn.done_set | turn.catalog.expand(extra))
    name = f"**{target.course_id}**"
    if not after:
        lead = f"Then you'd have the listed prerequisites for {name}." if before else f"You already have the listed prerequisites for {name}."
    elif len(after) < len(before):
        lead = f"That helps: with {listing(extra)}, {name} would still need {'; '.join(str(c) for c in after)}."
    else:
        lead = f"{listing(extra)} doesn't change it. {name} still needs {'; '.join(str(c) for c in after)}."
    return about_courses("eligibility", f"{lead}\nConfirm with an advisor.", [target.course_id])


def _alongside(session: Session, turn: Turn) -> Reply | None:
    """"What should I take with it?"."""
    if not turn.has("(?:take|goes?|fits?|pair\\w*)(?: \\w+){0,3} (?:with|alongside|besides|next to)|what else|alongside (?:it|that)"):
        return None
    if turn.has("another course|besides (?:those|these)") or not (turn.named or turn.context.focus):
        return None
    main = turn.catalog.get(turn.named[0] if turn.named else turn.context.focus[0])
    if main is None:
        return None
    selection, _ = lists.read_limits(turn)
    selection.open_only = bool(turn.done)
    selection.excluded = [main.course_id]
    selection.order = "gpa_high"
    selection.limit = 4
    selection.level = None
    found = lists.select(session, turn, selection)
    if not found and turn.done:
        return about_courses("pick_course", f"Nothing else in ECE/CS is open to you yet besides what you'd take with **{main.course_id}**. A math, physics or general education course is a good partner.", [main.course_id])
    if not turn.done:
        found = [c for c in found if not c.clauses]
    found = [c for c in found if (c.gpa or 0) > (main.gpa or 0) + 0.15] or found
    useful = sorted(
        found, key=lambda c: (c.department != main.department, abs(c.number // 100 - main.number // 100), -c.students)
    )[:4]
    if not useful:
        return None
    lead = f"With **{main.course_id}** (GPA {gpa(main)}), something with a higher average GPA balances the load. Open to you:"
    text = "\n".join([lead, *(fact_line(turn.catalog, c, turn.done_set) for c in useful)])
    ids = [c.course_id for c in useful]
    return Reply("pick_course", text, ids, lists.list_context(ids, selection))


def _choice(turn: Turn) -> Reply | None:
    """Leave the plain two-course comparison to the comparison tool."""
    plain = len(turn.named) == 2 and not turn.has(
        "first|should|worth|better|for|bigger|size|instead|why|need both|next step|or|same"
    )
    return None if plain else compare.choose(turn)


def _follow_up_card(turn: Turn) -> Reply | None:
    """"What is the second one about?" is a question about that course."""
    if turn.named or not (turn.says_it or turn.ordinal):
        return None
    course = turn.catalog.get(turn.one() or "")
    if course is None or not turn.has("what|tell me|about|more|describe|cover|prerequisites?|can i take|have"):
        return None
    if turn.has("prerequisites?|can i take|do i have"):
        return single.eligibility(turn, course)
    text = "\n".join([
        f"**{course.course_id}: {course.title}**", course.description,
        f"- Average GPA: {gpa(course)}", f"- Credit: {course.credit_hours or 'not listed'}",
        f"- Prerequisites: {course.prerequisite_text or 'none listed'}",
    ])
    reply = about_courses("course_card", text, [course.course_id])
    if turn.context.kind != "courses":  # keep the list for "and the third one?"
        reply.context = turn.context.model_copy(update={"focus": [course.course_id]})
    return reply


def _not_understood(turn: Turn) -> Reply | None:
    """An honest "what do you mean" instead of loosely related courses."""
    if turn.named or turn.just_taken or turn.topics or find_direction(turn.text):
        return None
    shown = turn.context.courses[:4]
    if not shown:
        return None
    if turn.points_back or len(turn.text.split()) <= 12:
        return Reply(
            "clarify",
            f"I'm not sure which course or question you mean. We were talking about {bold(shown, 'and')}. "
            "You can ask, for example, which is easier, what each one needs, or for a plan.",
            [], turn.context,
        )
    return None
