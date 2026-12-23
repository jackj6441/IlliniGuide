"""One answer per intent about one or several courses.

Every function starts with the verdict and then gives the evidence. It returns
None when the question lacks what it needs, so the engine can try the next
most likely intent. ``engine.ANSWERS`` maps intents to these functions.
"""

from __future__ import annotations

import re

from sqlalchemy.orm import Session

from app.services.advisor import compare, lists, plans, single
from app.services.advisor.catalog import CourseFacts
from app.services.advisor.context import ConversationContext
from app.services.advisor.language import Turn
from app.services.advisor.needs import clauses_with, earlier_need, is_strict, recommended, subject_in
from app.services.advisor.phrases import (
    GPA_NOTE, Reply, about_courses, bold, gpa, listing, named, readiness, requirements, restrictions, summary, term_name,
)
from app.services.advisor.planning import courses_needed, in_semesters, is_hard
from app.services.advisor.targets import courses_of, flagship, ids_of, main_course, options_of
from app.services.rag.normalize import extract_course_ids
from app.services.advisor.topics import TOPICS, find_topics, topic_label, topic_score

_ADVISOR = "Confirm with an advisor."
_ONLY_ECE_CS = "I only have ECE and CS courses"


def keep_context(turn: Turn, reply: Reply, focus: list[str] | None = None) -> Reply:
    """Answering about a course on screen does not take the list away."""
    ids = reply.courses
    if turn.context.kind != "courses" and set(ids) <= set(turn.context.courses):
        reply.context = turn.context.model_copy(update={"focus": (focus or ids[:1])[:4]})
    return reply


def _about(turn: Turn, kind: str, lines: list[str], ids: list[str], focus: list[str] | None = None) -> Reply:
    reply = about_courses(kind, "\n".join(line for line in lines if line), ids, focus)
    return keep_context(turn, reply, focus)


def _name(course: CourseFacts) -> str:
    return f"**{course.course_id}**"


def steps_to(turn: Turn, course: CourseFacts) -> list[list[str]]:
    needed = courses_needed(turn.catalog, course.course_id, turn.done_set, course.department)
    return in_semesters(turn.catalog, needed, turn.done_set)


def steps_text(steps: list[list[str]]) -> str:
    return " → ".join(" + ".join(term) for term in steps)


# --- prerequisites ---------------------------------------------------------


def _ruled_out(turn: Turn) -> Reply | None:
    """"I haven't taken ECE 310, does that rule any of them out?"."""
    lacking = turn.catalog.expand(turn.not_taken)
    shown = [c for i in turn.context.courses if (c := turn.catalog.get(i))]
    if not shown:
        return None
    lost = [c for c in shown if any(is_strict(clause, lacking) for clause in c.clauses if clause.course_ids() & lacking)]
    fine = [c for c in shown if c not in lost]
    lead = f"Yes: {bold(c.course_id for c in lost)} {'needs' if len(lost) == 1 else 'need'} {listing(turn.not_taken, 'or')}." if lost else f"No, none of these strictly needs {listing(turn.not_taken, 'or')}."
    lines = [lead, *(f"- {named(c)}: needs {requirements(c.clauses) if c.clauses else 'no required courses'}." for c in [*fine, *lost])]
    return _about(turn, "requires", lines, [c.course_id for c in [*fine, *lost]])


_REVERSED = r"(?:which|what|how many|any) (?:\w+ ){0,3}?(?:courses?|classes) (?:\w+ )?(?:lists?|needs?|requires?|uses?|have|has|depends?)"


def eligibility(session: Session, turn: Turn) -> Reply | None:
    if turn.not_taken and turn.has("those|these|them|any"):
        return _ruled_out(turn)
    if turn.has("without|skipping|even if") and len(extract_course_ids(turn.text)) == 2:
        return requires(session, turn)
    courses = courses_of(turn)
    if not courses:
        return other_department(session, turn)
    if len(courses) > 1:
        ready = [c for c in courses if turn.catalog.is_open(c, turn.done_set)]
        blocked = [c for c in courses if c not in ready]
        if not turn.done:
            lead = "That depends on what you've completed. What each one needs:"
        elif not blocked:
            lead = f"Yes, you have the listed prerequisites for {'both' if len(courses) == 2 else 'all of them'}."
        elif ready:
            lead = f"Only {bold(c.course_id for c in ready)}. You're missing something for {bold(c.course_id for c in blocked)}."
        else:
            lead = "None yet."
            nearest = min(courses, key=lambda c: len(steps_to(turn, c)))
            lead += f" The nearest is {_name(nearest)}: {steps_text(steps_to(turn, nearest))}."
        lines = [f"- {named(c)}: {readiness(turn.catalog, c, turn.done_set)}." for c in [*ready, *blocked]]
        return _about(turn, "eligibility", [lead, *lines, _ADVISOR], [c.course_id for c in [*ready, *blocked]], [c.course_id for c in ready][:1])
    course = courses[0]
    reply = single.eligibility(turn, course)
    if course.course_id in turn.done_set:
        reply.text = f"You've already completed {_name(course)}."
    elif turn.done and turn.catalog.unmet(course, turn.done_set):
        steps = steps_to(turn, course)
        if len(steps) > 1:
            first = [i for i in steps[0]]
            reply.text = reply.text.replace("\nCatalog text:", f"\nQuickest order: {steps_text(steps)}. You could take {bold(first)} next.\nCatalog text:")
    if note := recommended(course):
        reply.text += f"\nThe catalog also says: {note}"
    if turn.has("cover|covers|about|testing"):
        reply.text += f"\nIt covers: {summary(course)}"
    return keep_context(turn, reply)


def prerequisites(session: Session, turn: Turn) -> Reply | None:
    if turn.not_taken and not turn.named:
        return requires(session, turn)
    if turn.named and (turn.has(_REVERSED) or turn.has("prerequisites? (?:for|of) what") or re.search(r"\bis\b.*\ba prerequisites? (?:for|of)\W*$", turn.text, re.I)):
        return unlocks(session, turn)
    courses = courses_of(turn)
    if not courses:
        return other_department(session, turn)
    if len(courses) == 1 and turn.has("(?:in|what|which) order|how long|how many semesters|step by step"):
        return plans.path_to(turn, courses[0])
    if len(courses) == 1 and turn.done:
        return eligibility(session, turn)
    lines = []
    for item in turn.named:
        if turn.catalog.get(item) is None:
            lines.append(f"**{item}** isn't an ECE or CS course, so I can't see its prerequisites or grades. Course Explorer has them.")
    for course in courses:
        if not course.clauses:
            other = restrictions(course)
            lines.append(f"{_name(course)} lists no required courses{f'. It does say: {other}' if other else ''}.")
            if turn.has("major|open to") and other:
                lines.append("So check that restriction if you're outside the major.")
        elif turn.done:
            lines.append(f"{_name(course)}: {readiness(turn.catalog, course, turn.done_set)}.")
        else:
            lines.append(f"{_name(course)} needs {requirements(course.clauses)}.")
        if len(courses) == 1:
            if course.clauses:
                lines.append(f"Catalog text: {course.prerequisite_text}")
                lines.append("Tell me what you've completed and I can check it for you.")
            if note := recommended(course):
                lines.append(f"The catalog also says: {note}")
    return _about(turn, "prerequisites", [*lines, _ADVISOR], [c.course_id for c in courses], [c.course_id for c in courses][:1])


def requires(session: Session, turn: Turn) -> Reply | None:
    """"Is ECE 385 required for ECE 391?", "does any of them need physics?"."""
    ids = turn.named
    if turn.has("without") and len(both := extract_course_ids(turn.text)) == 2:
        ids = both
    if turn.has("high school|community college|ap (?:credit|exam|cs)|test out|placement"):
        return Reply("not_in_data", "I don't have proficiency, AP or placement rules, so I can't tell whether you may skip it. Ask the department about a proficiency exam; UIUC decides that, not the catalog.", [], turn.context)
    if len(ids) == 1 and turn.has(_REVERSED) and turn.has("prerequisites?|require\\w*"):
        return unlocks(session, turn)
    if turn.has("only|just|nothing but") and len(ids) == 1 and len(turn.context.courses) > 1 and turn.has("any|which|one|ones"):
        shown = [c for i in turn.context.courses if (c := turn.catalog.get(i))]
        if reply := lists.rank_shown(turn, shown, only_needs=True):
            return reply
    wanted = subject_in(re.sub(r"\b[A-Z]{2,4} \d{3}\b", " ", turn.text))
    pool = [*ids, *turn.not_taken, *[i for i in [*turn.context.focus, *turn.context.courses] if i not in ids]]
    asks = turn.has(r"requir\w*|needs?|prerequisites?|before|without|must|have to|skip|first|satisf\w+|matter|accepts?|enough|work|instead")
    if len(ids) == 1 and not turn.not_taken and not wanted and not asks:
        return None
    if turn.not_taken or (len(pool) >= 2 and not wanted):
        return _course_for_course(turn, pool, ids)
    if wanted is None:
        return prerequisites(session, turn)
    name, needed = wanted
    courses = [c for c in courses_of(turn, 8) if c.course_id not in turn.done_set or len(ids) == 1]
    if not courses and (topic := next(iter(turn.topics), None)):
        courses = flagship(turn, topic)[:1]
    if not courses:
        return None
    yes, indirect, lines = [], [], []
    for course in courses:
        clauses = clauses_with(course, needed)
        note = recommended(course)
        if clauses:
            yes.append(course)
            have = all(clause.expr.satisfied(turn.done_set) for clause in clauses)
            state = " You already have that." if have else ""
            lines.append(f"- {_name(course)} lists {requirements(clauses)}.{state}")
        elif later := [i for clause in course.clauses for i in sorted(clause.course_ids()) if turn.catalog.implied([i]) & needed]:
            lines.append(f"- {_name(course)} doesn't list it directly, but it lists {later[0]}, which normally comes after {name}.")
            indirect.append(course)
        elif via := earlier_need(turn.catalog, course, needed):
            lines.append(f"- {_name(course)} doesn't list it directly, but its prerequisite {via} needs it.")
        elif course.clauses:
            lines.append(f"- {_name(course)} doesn't list any {name}. It needs {requirements(course.clauses)}.")
        else:
            lines.append(f"- {_name(course)} lists no required courses.")
        if note and any(word in note.lower() for word in name.split()):
            lines.append(f"  The catalog says: {note}")
    if len(courses) == 1:
        lead = f"Yes, {name} is on the list for {_name(yes[0])}." if yes else f"In practice, yes, though the catalog doesn't list {name} for {_name(courses[0])} itself." if indirect else f"No, not as a listed prerequisite of {_name(courses[0])}."
    elif not yes:
        lead = f"No, none of these list {name}."
    elif len(yes) == len(courses):
        lead = f"{'Both' if len(yes) == 2 else 'All of them'} need {name}."
    else:
        lead = f"{bold(c.course_id for c in yes)} {'does' if len(yes) == 1 else 'do'}; the others don't list {name}."
    order = [*yes, *(c for c in courses if c not in yes)]
    return _about(turn, "requires", [lead, *lines], [c.course_id for c in order], [order[0].course_id])


def _course_for_course(turn: Turn, pool: list[str], ids: list[str]) -> Reply | None:
    """Find which of the courses in play is needed by which other one."""
    catalog = turn.catalog
    lacking = turn.not_taken[:1]
    pairs = []
    for target_id in pool:
        target = catalog.get(target_id)
        if target is None:
            continue
        others = lacking or [i for i in pool if i not in catalog.expand([target_id])]
        for other in others:
            if clauses := clauses_with(target, catalog.expand([other])):
                pairs.append((target, other, clauses))
    # "ECE 391 requires ECE 385": the first one is the target, whatever is true.
    claim = re.search(r"\b([A-Z]{2,4} \d{3})\b[^.?!]{0,30}\b(?:requires?|needs?|lists?)\b[^.?!]{0,25}\b([A-Z]{2,4} \d{3})\b", turn.text)
    if claim and not re.search(r"\b(?:required|needed)\b", claim.group()):
        target_id, asked_id = claim.groups()
        pairs = [p for p in pairs if p[0].course_id == target_id and p[1] == asked_id]
        ids = [asked_id, target_id]
    if ids:  # keep what the question names
        pairs = [p for p in pairs if p[0].course_id in ids or p[1] in ids] or pairs
        both = [p for p in pairs if p[0].course_id in ids and p[1] in ids]
        pairs = both or pairs
    if not pairs:
        if turn.has("without") and len(ids) == 2:
            ids = ids[::-1]  # "ECE 484 without ECE 210" asks about ECE 484
        targets = [c for i in (ids or turn.context.focus or pool)[-2:] if (c := catalog.get(i)) and i not in lacking]
        if not targets:
            return None
        asked = lacking[0] if lacking else next((i for i in pool if i != targets[-1].course_id), "")
        if not asked:
            return None
        lines = [f"No, **{asked}** is not a prerequisite of {bold(c.course_id for c in targets if c.course_id != asked)}."]
        for target in targets:
            if target.course_id == asked:
                continue
            lines.append(f"{_name(target)} needs {requirements(target.clauses)}." if target.clauses else f"{_name(target)} lists no required courses.")
            subject = target.department
            if asked in courses_needed(catalog, target.course_id, set(), subject):
                lines[0] = f"Not directly, but **{asked}** is on the usual way to {_name(target)}."
        return _about(turn, "requires", lines, [c.course_id for c in targets], [targets[-1].course_id])
    lines, targets = [], []
    grouped: dict[str, list[str]] = {}
    for target, other, clauses in pairs:
        targets.append(target)
        for clause in clauses:
            names = catalog.expand([other])
            rest = [i for i in sorted(clause.course_ids() - names)]
            same_clause = [i for i in pool if i in clause.course_ids() and i != other]
            if is_strict(clause, names):
                timing = " (the same semester is fine)" if clause.concurrent_ok else " first"
                lines.append(f"Yes, {_name(target)} requires **{other}**{timing}.")
            elif same_clause:
                accepted = sorted({other, *same_clause})
                grouped[target.course_id] = accepted
            else:
                lines.append(f"Not strictly: {_name(target)} accepts **{other}** or {listing(rest[:5], 'or')}{' and others' if len(rest) > 5 else ''}.")
    for target_id, accepted in grouped.items():
        lines.append(f"It doesn't matter for **{target_id}**: it accepts either {bold(accepted, 'or')}.")
    for target in dict.fromkeys(targets):
        used = {c for t, _, cs in pairs if t is target for c in cs}
        rest_of = [c for c in target.clauses if c not in used]
        missing = [c for c in rest_of if not c.expr.satisfied(turn.done_set)]
        if missing:
            lines.append(f"{_name(target)} also needs {requirements(missing)}.")
    if lacking and (course := catalog.get(lacking[0])):
        lines.append(f"**{lacking[0]}** itself: {readiness(catalog, course, turn.done_set)}.")
    unique = list(dict.fromkeys(t.course_id for t in targets))
    return _about(turn, "requires", list(dict.fromkeys(lines)), unique, unique[:1])


def other_department(session: Session, turn: Turn) -> Reply | None:
    """MATH 241 or STAT 400: no details, but we know what needs it."""
    outside = [i for i in turn.named if turn.catalog.get(i) is None]
    if not outside:
        return None
    item = outside[0]
    if item.split()[0] in ("ECE", "CS"):
        return Reply("other_department", f"I can't find **{item}** in the Fall 2026 ECE/CS catalog, so I won't guess about it. Is the number right?", [], turn.context)
    needed_by = [c for c in turn.catalog.dependents(item) if c.number < 500]
    lead = f"**{item}** isn't an ECE or CS course, so I don't have its details. Course Explorer has them."
    ids = [c.course_id for c in needed_by[:6]]
    more = f", and {len(needed_by) - 6} more" if len(needed_by) > 6 else ""
    uses = f"In ECE/CS it is a prerequisite, or one of the options, for {bold(ids, 'and') if not more else ', '.join(f'**{i}**' for i in ids) + more}." if ids else ""
    known = [c for i in turn.named if (c := turn.catalog.get(i))]
    facts = [f"{_name(c)}: average GPA {gpa(c)} over {c.students:,} students; {readiness(turn.catalog, c, turn.done_set)}." for c in known]
    return _about(turn, "other_department", [lead, uses, *facts], [*(c.course_id for c in known), *ids], [])


# --- what a course leads to ------------------------------------------------


def unlocks(session: Session, turn: Turn) -> Reply | None:
    if turn.not_taken and turn.has("those|these|them|any") and (reply := _ruled_out(turn)):
        return reply
    skipped = turn.has("skip|without|don't take|never take|close|closes|drop|avoid")
    ids = [i for i in ids_of(turn) if turn.catalog.get(i)] or [i for i in turn.not_taken if turn.catalog.get(i)]
    outside = [i for i in turn.named if turn.catalog.get(i) is None]
    if not ids:
        return other_department(session, turn) if outside else None
    if len(ids) > 1 and not turn.has("those|them|these|both"):
        ids = ids[:1]
    return single.unlocked_by(turn, ids[:3], skipped=skipped)


# --- load, credits, credit rules -------------------------------------------


def hours_text(courses: list[CourseFacts]) -> str:
    known = [c.credits for c in courses if c.credits]
    if not known:
        return ""
    low, high = sum(a for a, _ in known), sum(b for _, b in known)
    return f"{low} credit hours" if low == high else f"{low}–{high} credit hours"


def credits(session: Session, turn: Turn) -> Reply | None:
    courses = courses_of(turn, 8) or [c for i in turn.just_taken if (c := turn.catalog.get(i))]
    if not courses:
        return other_department(session, turn)
    total = turn.has("total|altogether|combined|add up|together|sum")
    lines = []
    if len(courses) > 1 and total:
        lines.append(f"{hours_text(courses)[:1].upper()}{hours_text(courses)[1:]} in total: {listing(f'{c.course_id} ({c.credit_hours})' for c in courses)}.")
    else:
        for course in courses:
            text = single.credit_text(course) or course.credit_hours or "not listed"
            lines.append(f"{_name(course)}: {text}{'' if text.endswith('.') else '.'}")
        if turn.has("grad|graduate|grads|master'?s|ms|phd") and len(courses) == 1:
            grads = courses[0].gives_graduate_credit
            lines[0] = f"{'Yes, it carries graduate credit' if grads else 'The catalog lists no graduate credit'}. {lines[0]}"
    if turn.has("extra|4th|fourth") and not total:
        lines.append("What the extra hour requires isn't in my data; the instructor or syllabus will say.")
    if courses[0].aliases and turn.has("same|cross"):
        lines.insert(0, f"Yes, {bold([courses[0].course_id, *courses[0].aliases])} are the same class.")
    return _about(turn, "credits", lines, [c.course_id for c in courses])


def same_course(session: Session, turn: Turn) -> Reply | None:
    """Cross-listings, and "is there credit for both?"."""
    if len(turn.named) >= 3 and turn.has("satisf\\w+|for|need|enough|work") or turn.has("matter|before|after|first"):
        return requires(session, turn)
    ids = list(dict.fromkeys([*turn.named, *turn.just_taken]))
    if len(ids) >= 2 and turn.has("while|at the same time|same semester|alongside|concurrently"):
        return compare.share_a_semester(turn, [c for i in ids if (c := turn.catalog.get(i))][:4])
    asks_credit = turn.has("credits?|count|both|repeat|instead|equivalent|substitute|satisf\\w+")
    if len(ids) == 1 and turn.has(r"version|cross\S*|listed"):
        turn.context.focus = []
    if len(ids) < 2:
        ids = list(dict.fromkeys([*ids, *turn.context.focus, *([] if ids and (not asks_credit or turn.has(r"version|cross\S*|listed")) else turn.context.courses[:2])]))
    courses = [c for item in ids if (c := turn.catalog.get(item))][:3]
    if not courses:
        return other_department(session, turn)
    first = courses[0]
    if len(turn.named) == 1 and len(turn.context.courses) > 1 and not turn.has(r"same|cross\S*|credits?|counts?|instead|equivalent|version|substitute|both|satisf\w+|listed"):
        return requires(session, turn)
    if len(ids) == 1 or (len(courses) == 1 and len(turn.named) < 2):
        lines = [
            f"Yes: {_name(first)} is the same class as {bold(first.aliases)}. You can only take one of them." if first.aliases
            else f"No, the catalog doesn't list {_name(first)} under another ECE or CS number."
        ]
        if first.no_credit_with:
            lines.append(f"The catalog also gives no credit for both it and {listing(first.no_credit_with, 'or')}.")
        done = [i for i in turn.done if i in first.no_credit_with]
        if done:
            lines.insert(0, f"No. Credit is not given for both {_name(first)} and {bold(done)}, which you've completed.")
        if first.credits and turn.has("credits?|hours"):
            lines.append(f"It is {single.credit_text(first) or first.credit_hours}")
        return _about(turn, "cross_listing", lines, [first.course_id])
    other = next((i for i in ids if i not in (first.course_id,)), "")
    if other in first.aliases:
        lines = [f"Yes. {_name(first)} and **{other}** are the same class listed under two numbers, so you can only take one of them."]
        if turn.has("credits?|hours"):
            lines.append(f"It is {single.credit_text(first) or first.credit_hours}")
        return _about(turn, "cross_listing", lines, [first.course_id, other], [first.course_id])
    second = turn.catalog.get(other)
    clash = other in first.no_credit_with or (second is not None and first.course_id in second.no_credit_with)
    lines = []
    if clash:
        lines.append(f"No, you can't get credit for both: the catalog says credit is not given for both {_name(first)} and **{other}**.")
        lines.append("They are separate courses that overlap, not cross-listed.")
    elif second is not None:
        lines.append(f"No, they are different courses: {_name(first)} is {first.title} and **{other}** is {second.title}.")
        lines.append("The catalog doesn't forbid credit for both.")
    if shared := accepts_either(turn, first.course_id, other):
        lines.append(f"Either one counts as a prerequisite for {bold(shared[:4])}.")
    for course in courses[:2]:
        lines.append(f"- {named(course)}: {summary(course)}")
    for item in ids[:2]:
        if turn.catalog.get(item) is None:
            lines.append(f"{_ONLY_ECE_CS}, so I can't describe **{item}**.")
    return _about(turn, "cross_listing", lines, [c.course_id for c in courses], [])


def accepts_either(turn: Turn, one: str, two: str) -> list[str]:
    """Courses with a prerequisite that either of the two satisfies."""
    return [
        c.course_id for c in turn.catalog.dependents(one)
        if any(clause.expr.satisfied({one}) and clause.expr.satisfied({two}) for clause in c.clauses)
    ]


# --- content ---------------------------------------------------------------

_ASK_WORDS = frozenset(
    """a about actually all also an and any are as at be but by can class classes content could course courses cover
    covered covering covers deal deep depth did do does even focus for from get go goes going has have how i if in
    include included includes into is it its just kind learn like lot me more most mostly much my not of on one only
    or our part really same so some something stuff talk talks taught teach teaches than that the them there these
    they thing things this those to too topic topics touch two uiuc under us use used uses very vs was we what
    which will with would you your ok okay hey still material syllabus heavy spend time bit little ever get
    either neither first second it's im i'm know mention mentions discussed between both ones""".split()
)
_STYLE = (
    (r"hands[- ]on|labs?|projects?|practical|coding|programming|implement\w*|build", "practical work",
     r"laborator\w*|lab\b|projects?|program\w*|implement\w*|hands-on|design project|software"),
    (r"theor\w+|proofs?|conceptual|abstract", "theory", r"theor\w+|proofs?|formal\w*|mathematical\w*|analysis"),
    (r"math\w*", "math", r"mathemat\w*|probabilit\w*|statistic\w*|linear algebra|calculus|transform\w*|equations?|optimization|proofs?|numerical|stochastic|fourier"),
)


def covers(session: Session, turn: Turn) -> Reply | None:
    """Look the topic up in the catalog text and quote it."""
    if turn.has("can i take|eligible|fixed topic") and (course := main_course(turn)):
        if turn.has("fixed topic") and not course.is_ordinary:
            return _about(turn, "covers", [f"No. {_name(course)} is {course.title}: the subject changes by section and term, so check Course Explorer for the current ones."], [course.course_id])
    text = re.sub(r"\b[A-Z]{2,4} \d{3}\b", " ", turn.text)
    text = re.sub(r"\b3-?d\b", "three-dimensional", text, flags=re.I)
    courses = courses_of(turn) or options_of(turn)[:4]
    if not courses and turn.topics:
        courses = flagship(turn, turn.topics[-1])[:1]
    if not courses:
        return None
    if turn.has("leads? to|opens?|unlocks?"):
        return unlocks(session, turn)
    style = next((s for s in _STYLE if re.search(rf"\b(?:{s[0]})\b", text, re.I)), None)
    words = [w for w in re.findall(r"[a-z][a-z0-9+#-]+", text.lower()) if w not in _ASK_WORDS and not w.startswith("ece")]
    topics = [t for t in TOPICS if t.key in find_topics(text)]
    if style:
        label, patterns = style[1], [re.compile(rf"\b(?:{style[2]})", re.I)]
    else:
        loose = [w for w in words if not any(t.asked.search(w) or t.asked.search(text) and w in t.asked.search(text).group().lower() for t in topics)]  # type: ignore[union-attr]
        label = listing([*(topic_label(t.key) for t in topics), *([" ".join(loose[:3])] if loose else [])], "or") if topics else " ".join(words[:4])
        patterns = [t.course for t in topics] + [re.compile(rf"\b{re.escape(w[:max(4, len(w) - 2)])}", re.I) for w in words]
    if not patterns:
        return about(session, turn)
    hits: list[tuple[int, CourseFacts, list[str]]] = []
    for course in courses:
        sentences = [s for s in re.split(r"(?<=[.;])\s+", f"{course.title}. {course.description}") if "redit" not in s and "ndergraduate hours" not in s]
        found = [s for s in sentences if any(p.search(s) for p in patterns)]
        count = sum(len(p.findall(" ".join(sentences))) for p in patterns)
        if style and label == "math":
            count += len(clauses_with(course, {"MATH", "STAT", "PHYS"}))
        hits.append((count, course, found))
    lines = []
    if len(courses) > 1 and turn.has("which|more|most|less|least"):
        less = turn.has("less|least")
        ranked = sorted(hits, key=lambda h: h[0], reverse=not less)
        if ranked[0][0] == ranked[1][0]:
            lines.append(f"The catalog text doesn't show a clear difference in {label}.")
        else:
            lines.append(f"{_name(ranked[0][1])}, going by the catalog text and prerequisites, has {'less' if less else 'more'} {label}.")
        for _, course, found in ranked:
            needs = f" It needs {requirements(course.clauses)}." if course.clauses else ""
            lines.append(f"- {_name(course)}: {' '.join(found[:2]) or overview(course)}{needs}")
        first = ranked[0][1].course_id
        return _about(turn, "covers", lines, [c.course_id for c in courses], [first])
    for _, course, found in hits:
        if found:
            lines.append(f"Yes, the catalog text of {_name(course)} points to {label}: “{' '.join(found[:2])}”")
        else:
            lines.append(f"The catalog text of {_name(course)} doesn't mention {label}. It covers: {overview(course)}")
    lines.append("That is only the catalog description; the syllabus may go further.")
    return _about(turn, "covers", lines, [c.course_id for c in courses], [courses[0].course_id])


def overview(course: CourseFacts, limit: int = 320) -> str:
    """The description without its credit and prerequisite boilerplate."""
    sentences = [
        s for s in re.split(r"(?<=\.)\s+", course.description)
        if not re.search(r"credit|prerequisite|hours?\b|same as|may be repeated|course information", s, re.I)
    ]
    text = ""
    for sentence in sentences:
        if text and len(text) + len(sentence) > limit:
            break
        text = f"{text} {sentence}".strip()
    return text[: limit + 80] or summary(course)


def about(session: Session, turn: Turn) -> Reply | None:
    courses = courses_of(turn)
    if not courses:
        return other_department(session, turn)
    if len(courses) > 1:
        lines = [f"- {named(c)}: {overview(c, 200)} Average GPA {gpa(c)}." for c in courses]
        return _about(turn, "about", lines, [c.course_id for c in courses], [])
    course = courses[0]
    lines = []
    if turn.has("useful|worth|point|matter|need it|helpful|good|waste|why"):
        later = [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]
        if len(later) >= 5:
            lines.append(f"Yes, {_name(course)} pays off: {len(later)} other undergraduate ECE/CS courses build on it.")
        elif course.tags:
            lines.append(f"{_name(course)} is useful if you're heading toward {listing(topic_label(t) for t in course.tags[:2])}.")
        else:
            lines.append(f"That depends on your goal. Here is what {_name(course)} gives you.")
    lines += [
        f"{named(course)}", overview(course, 450), single.why_it_matters(turn, course),
        f"Average GPA {gpa(course)}{f' over {course.students:,} students' if course.students else ''}; {course.credit_hours or 'credit not listed'}; {readiness(turn.catalog, course, turn.done_set)}.",
    ]
    return _about(turn, "about", lines, [course.course_id])


# --- difficulty and trouble ------------------------------------------------


def difficulty(session: Session, turn: Turn) -> Reply | None:
    courses = courses_of(turn, 6)
    if not courses:
        return other_department(session, turn)
    if len(courses) > 1:
        return None  # a comparison
    course = courses[0]
    if course.gpa is None:
        return _about(turn, "difficulty", [f"I can't say: no grades are published for {_name(course)}. It covers: {overview(course)}"], [course.course_id])
    share = turn.catalog.share_with_higher_gpa(course) or 0
    average = f"it averages {gpa(course)} over {course.students:,} graded students"
    if course.gpa < 2.9:
        verdict = f"Yes, it's one of the tougher ones. By grades {_name(course)} is hard: {average}, and {share:.0%} of ECE/CS courses with 100+ students grade higher."
    elif is_hard(course):
        verdict = f"Harder than most, but manageable for many: {_name(course)} {average[3:]}. About {share:.0%} of well-documented ECE/CS courses grade higher."
    elif course.gpa < 3.6:
        verdict = f"About average by grades: {_name(course)} {average[3:]}."
    else:
        verdict = f"No, by grades it's on the easier side: {_name(course)} {average[3:]}."
    lines = [verdict]
    beginner = turn.has("never|new to|no experience|beginner|scared|die|survive|b4|before")
    if beginner and course.number < 200:
        school = " beyond high-school math" if any(c.has_other_alternative for c in course.clauses) else ""
        lines.append(f"It's a first course{f', with no prerequisites{school}' if not course.clauses or school else ''}, so it is built for people who are new to this. Start assignments early and use office hours.")
    elif turn.has("cooked|dying|struggl\\w+|drown\\w*|die|scared|worr\\w+|stress\\w*"):
        lines.append("You're not alone in finding it hard. Office hours and starting early help most.")
    regular = course.regular_terms
    if len(regular) >= 4 and abs(regular[-1].gpa - course.gpa) >= 0.08:
        word = "kinder" if regular[-1].gpa > course.gpa else "lower"
        lines.append(f"The latest term was {word}: {regular[-1].gpa:.2f} in {term_name(regular[-1].term)}.")
    if turn.has("worth"):
        lines.append(single.why_it_matters(turn, course))
    in_it = turn.has("cooked|i'm (?:in|taking)|currently|this semester|struggl\\w+|failing")
    if not in_it and course.course_id not in turn.done_set and course.clauses:
        lines.append(f"Prerequisites: {readiness(turn.catalog, course, turn.done_set)}.")
    lines.append(GPA_NOTE)
    return _about(turn, "difficulty", lines, [course.course_id])


def bad_grade(session: Session, turn: Turn) -> Reply | None:
    """A bad grade in a course: what it blocks and what comes next."""
    ids = list(dict.fromkeys([*turn.just_taken, *turn.named]))
    courses = [c for i in ids if (c := turn.catalog.get(i))] or courses_of(turn)[:1]
    if not courses:
        return None
    if len(courses) == 1 and turn.context.focus and turn.context.focus[0] != courses[0].course_id and turn.has("what if|if i"):
        goal = turn.catalog.get(turn.context.focus[0])
        if goal is not None and clauses_with(goal, {courses[0].course_id}):
            courses.append(goal)
    # The course with the grade comes before the one that builds on it.
    if len(courses) > 1 and clauses_with(courses[0], turn.catalog.expand([courses[1].course_id])):
        courses = [courses[1], courses[0]]
    course = courses[0]
    goal = courses[1] if len(courses) > 1 else None
    failed = turn.has("fail(?:ed|ing)?|f in|flunk\\w*|bomb\\w*")
    future = turn.has("if|what if|going to|gonna|scared|might")
    later = [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]
    lines = []
    if goal is not None and failed:
        steps = in_semesters(turn.catalog, courses_needed(turn.catalog, goal.course_id, turn.done_set - {course.course_id}, goal.department), turn.done_set - {course.course_id})
        lines.append(f"About one semester behind: you'd retake {_name(course)}, and everything after it moves back. The way to {_name(goal)} is {steps_text(steps)}.")
        summers = [t.term[:4] for t in course.terms if t.term.endswith("su")]
        if summers:
            lines.append(f"{course.course_id} has run in summer ({listing(summers[-3:])}), so a summer retake could win that semester back.")
    elif failed or turn.has("midterm|exam"):
        if turn.has("midterm|exam|quiz"):
            lines.append("One bad exam rarely decides a course. Work out what you'd need on the rest, and talk to the instructor this week.")
        else:
            lines.append(f"You'd most likely need to retake {_name(course)} before the courses that build on it.")
    else:
        lines.append(f"{'You' if future else 'No, you'}'{'d' if future else 're'} probably {'still be ' if future else ''}fine: the catalog gives no minimum grade for the courses that need {_name(course)}.")
        lines.append("Your program may have its own rule (for example a C), so check with an advisor.")
    if goal is not None and not failed:
        lines.append(f"{_name(goal)} averages {gpa(goal)}{', which is harder than most' if is_hard(goal) else ''}. Review what it builds on before it starts: {overview(goal, 160)}")
    elif later:
        lines.append(f"What builds on it: {listing(c.course_id for c in later[:4])}{f' and {len(later) - 4} more' if len(later) > 4 else ''}. Go over the weak topics before those start.")
    if course.gpa is not None:
        lines.append(f"For context, {_name(course)} averages {gpa(course)}{'; it is hard for many people' if is_hard(course) else ''}.")
    return _about(turn, "bad_grade", lines, [c.course_id for c in courses], [courses[-1].course_id])


def drop(session: Session, turn: Turn) -> Reply | None:
    courses = courses_of(turn)
    if not courses:
        return None

    def later(course: CourseFacts) -> list[CourseFacts]:
        return [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]

    if len(courses) > 1:
        reach = {c.course_id: turn.catalog.reach(c.course_id) for c in courses}
        ranked = sorted(courses, key=lambda c: (reach[c.course_id], c.gpa or 4))
        lines = [f"By the data, {_name(ranked[0])}: fewer later courses depend on it, so postponing it costs you less."]
        lines += [f"- {_name(c)}: {reach[c.course_id]} later undergraduate ECE/CS courses build on it, directly or through others; average GPA {gpa(c)}." for c in ranked]
    else:
        course = courses[0]
        lines = []
        if turn.has("midterm|exam|quiz|bomb\\w*"):
            lines.append("Don't decide on one exam alone: first work out what grade is still reachable, and ask the instructor.")
        else:
            lines.append("That's your call, but here is what it would cost.")
        blocked = later(course)
        lines.append(
            f"Dropping {_name(course)} delays {listing(c.course_id for c in blocked[:5])}{f' and {len(blocked) - 5} more' if len(blocked) > 5 else ''}, which build on it."
            if blocked else f"No other undergraduate ECE/CS course builds on {_name(course)}, so dropping it blocks nothing here."
        )
        if course.gpa is not None:
            lines.append(f"It averages {gpa(course)}{', so many people find it hard' if is_hard(course) else ''}.")
    lines.append("Before you drop, check the deadline, your full-time credit load and any program rule with your advisor.")
    return _about(turn, "drop", lines, [c.course_id for c in courses], [courses[0].course_id])


# --- comparing contents ----------------------------------------------------


def difference(session: Session, turn: Turn) -> Reply | None:
    ids = turn.named if len(turn.named) >= 2 else [c.course_id for c in options_of(turn)]
    courses = [c for i in ids if (c := turn.catalog.get(i))][:4]
    outside = [i for i in ids if turn.catalog.get(i) is None]
    if len(courses) + len(outside) < 2 or not courses:
        return None
    if len(courses) == 2 and courses[1].course_id in courses[0].aliases:
        return same_course(session, turn)
    shared = accepts_either(turn, ids[0], ids[1]) if len(ids) == 2 else []
    lines = [f"The main difference: {'; '.join(f'{_name(c)} is {c.title}' for c in courses)}."] if len(courses) > 1 else []
    for course in courses:
        needs = requirements(course.clauses) if course.clauses else "no courses"
        limits = f" ({restrictions(course)})" if not course.is_ordinary and restrictions(course) else ""
        lines.append(f"- {named(course)}: {overview(course, 260)} Needs {needs}{limits}. {course.credit_hours or ''}, average GPA {gpa(course)}, {course.students:,} students.")
    graded = sorted((c for c in courses if c.gpa is not None), key=lambda c: -(c.gpa or 0))
    if len(graded) > 1 and (graded[0].gpa or 0) - (graded[-1].gpa or 0) >= 0.1:
        lines.append(f"{graded[0].course_id} has the higher average GPA ({gpa(graded[0])} against {gpa(graded[-1])}).")
    if len(ids) == 2:
        first, second = ids
        if any(second in c.no_credit_with or first in c.no_credit_with for c in courses):
            lines.append(f"You can't get credit for both {first} and {second}.")
        if shared:
            lines.append(f"Either one is accepted for {bold(shared[:4])}, so for {'those' if len(shared) > 1 else 'that'} it doesn't matter which you take.")
        if len(courses) == 2:
            for one, two in ((courses[0], courses[1]), (courses[1], courses[0])):
                if clauses_with(two, {one.course_id}):
                    lines.append(f"{_name(one)} comes first: {two.course_id} lists it as a prerequisite or option.")
    for item in outside:
        lines.append(f"{_ONLY_ECE_CS}, so I can't describe **{item}** itself.")
    if outside:  # what we do know comes first
        lines.sort(key=lambda line: not line.startswith(("Either", "You can't")))
    return _about(turn, "difference", lines, [c.course_id for c in courses], [])


def compare_terms(courses: list[CourseFacts], code: str) -> list[str]:
    """One line per course for a term, saying so when there is no record."""
    lines = []
    for course in courses:
        row = next((t for t in course.terms if t.term == code), None)
        lines.append(
            f"- {_name(course)}: {row.gpa:.2f} ({row.students:,} students)" if row
            else f"- {_name(course)}: no record for that term."
        )
    return lines


def context_with(turn: Turn, ids: list[str]) -> ConversationContext:
    return ConversationContext(courses=ids[:24], focus=ids[:1])

