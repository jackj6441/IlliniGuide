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
from app.services.advisor.planning import courses_needed, in_semesters, is_hard, only_opens
from app.services.advisor.targets import courses_of, flagship, ids_of, main_course, options_of
from app.services.rag.normalize import extract_course_ids
from app.services.tools.directions import find_direction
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
    courses = turn.catalog.merge_cross_listed(courses)
    if len(courses) > 1:
        ready = [c for c in courses if turn.catalog.is_open(c, turn.done_set)]
        blocked = [c for c in courses if c not in ready]
        if not turn.done:
            lead = "That depends on what you've completed. What each one needs:"
        elif not blocked:
            lead = f"Yes, you have the listed prerequisites for {'both' if len(courses) == 2 else 'all of them'}."
        elif ready:
            lead = f"{'Only' if turn.has('all|both|every|each') else 'Right now:'} {bold(c.course_id for c in ready)}. You're missing something for {bold(c.course_id for c in blocked)}."
        else:
            lead = "None yet."
            nearest = min(courses, key=lambda c: (len(steps_to(turn, c)), sum(map(len, steps_to(turn, c)))))
            lead += f" The nearest is {_name(nearest)}: {steps_text(steps_to(turn, nearest))}."
        lines = [f"- {named(c)}: {readiness(turn.catalog, c, turn.done_set)}." for c in [*ready, *blocked]]
        return _about(turn, "eligibility", [lead, *lines, _ADVISOR], [c.course_id for c in [*ready, *blocked]], [c.course_id for c in ready][:1])
    course = courses[0]
    if turn.has("instructor|professor|permission|consent|override|let me in|waive\\w*|without") and turn.has("let me|permission|consent|override|waive\\w*|get in|allow\\w*"):
        return _consent(turn, course)
    reply = single.eligibility(turn, course)
    if course.course_id in turn.done_set:
        reply.text = f"You've already completed {_name(course)}."
    elif turn.done and turn.catalog.unmet(course, turn.done_set):
        steps = steps_to(turn, course)
        if len(steps) > 1:
            first = [i for i in steps[0]]
            if len(steps) == 2 and turn.has("possible|by (?:next )?(?:fall|spring|summer)|next (?:fall|spring|year)"):
                reply.text = reply.text.replace("Not yet.", f"Yes, if you take {bold(first)} in the semester before.", 1)
            reply.text = reply.text.replace("\nCatalog text:", f"\nQuickest order: {steps_text(steps)}. You could take {bold(first)} next. {only_opens(turn.catalog, steps)}".rstrip() + "\nCatalog text:")
    if note := recommended(course):
        reply.text += f"\nThe catalog also says: {note}"
    if turn.has("cover|covers|about|testing"):
        reply.text += f"\nIt covers: {summary(course)}"
    return keep_context(turn, reply)


def _consent(turn: Turn, course: CourseFacts) -> Reply:
    """"If I skip ECE 342, could the instructor just let me into ECE 482?"."""
    goal = next((c for i in turn.context.focus if (c := turn.catalog.get(i)) and clauses_with(c, turn.catalog.expand([course.course_id]))), None)
    skipped, target = (course, goal) if goal else (None, course)
    text = f"{target.prerequisite_text or ''} {target.description}"
    offers = re.search(r"consent|permission", text, re.I)
    lines = [f"Maybe, but don't plan on it. The catalog {'does mention consent' if offers else 'mentions no consent option'} for {_name(target)}; it asks for {requirements(target.clauses) or 'no courses'}."]
    if skipped:
        lines.append(f"{_name(skipped)} covers what it builds on: {overview(skipped, 160)}")
    lines.append("Only the instructor or department can waive a prerequisite. Email them early and say what you know that covers it.")
    return _about(turn, "eligibility", lines, [target.course_id])


def false_claim(turn: Turn) -> str:
    """"I heard it has no prerequisites": say first that this is wrong."""
    claimed = re.search(r"\b(?:since|because|heard|says?|said) ((?:ECE|CS) \d{3}) is (?:only |just )?(\d) (?:credits?|hours?)\b", turn.text, re.I)
    if claimed and (named_one := turn.catalog.get(claimed.group(1).upper())) and named_one.credits and not named_one.credits[0] <= int(claimed.group(2)) <= named_one.credits[1]:
        return f"One correction first: {_name(named_one)} is {named_one.credits[0]} hours, not {claimed.group(2)}.\n"
    easy = re.search(r"\b(?:since|because|heard|says?|said) ((?:ECE|CS) \d{3}) (?:is|has) (?:an? )?(?:easy|joke|free)\b", turn.text, re.I)
    if easy and (named_one := turn.catalog.get(easy.group(1).upper())) and (named_one.gpa or 4) < 3.3:
        return f"One correction first: by grades {_name(named_one)} isn't easy. It averages {gpa(named_one)}.\n"
    if not re.search(r"\b(?:heard|hear|told|says?|said|since|because|apparently|thought|i know)\b[^?]*\bno (?:\w+ )?prerequisites?", turn.text, re.I):
        return ""
    course = main_course(turn)
    if course is None or not course.clauses:
        return ""
    ready = turn.done and not turn.catalog.unmet(course, turn.done_set)
    tail = "You do have them, though." if ready else "So don't sign up for it before you have that."
    return f"That's not right: {_name(course)} does have prerequisites. It needs {requirements(course.clauses)}. {tail}\n"


def prerequisites(session: Session, turn: Turn) -> Reply | None:
    if turn.not_taken and not turn.named:
        return requires(session, turn)
    if turn.named and (turn.has(_REVERSED) or turn.has("prerequisites? (?:for|of) what") or re.search(r"\bis\b.*\ba prerequisites? (?:for|of)\W*$", turn.text, re.I)):
        return unlocks(session, turn)
    courses = courses_of(turn, 8 if not turn.named else 4)
    if not courses:
        return other_department(session, turn)
    if len(courses) > 1 and turn.has("(?:no|without|zero|any) (?:formal |listed |real )?prerequisites?"):
        free = [c for c in courses if not c.clauses]
        lead = f"{bold(c.course_id for c in free)} {'lists' if len(free) == 1 else 'list'} no required courses." if free else "None of them: each one lists at least one prerequisite."
        lines = [f"- {named(c)}: {(restrictions(c) or recommended(c) or 'nothing listed').rstrip('.')}." for c in free] or [f"- {named(c)}: needs {requirements(c.clauses)}." for c in courses]
        return _about(turn, "prerequisites", [lead, *lines], [c.course_id for c in free or courses])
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
    if not ids and len(turn.context.courses) > 1 and turn.has("any of (?:those|these|them)|(?:do|does) (?:those|these|they)") and not subject_in(turn.text):
        shown = turn.catalog.merge_cross_listed(courses_of(turn, 8))
        needy = [c for c in shown if c.clauses]
        lead = f"{bold(c.course_id for c in needy)} {'lists' if len(needy) == 1 else 'list'} required courses:" if needy else "None of them lists required courses."
        lines = [f"- {_name(c)}: {'needs ' + requirements(c.clauses) if c.clauses else 'no required courses'}.{' The catalog also says: ' + note if (note := recommended(c)) else ''}" for c in shown]
        return _about(turn, "requires", [lead, *lines], [c.course_id for c in shown], [])
    if len(ids) == 1 and not turn.not_taken and re.search(rf"\b(?:does|for|is|of) {ids[0]}\b", turn.text, re.I) and not turn.has("required|needed|only way|for (?:it|that|those|them|these|this|either|both)") and not subject_in(turn.text):
        return prerequisites(session, turn)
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
        pairs = both or ([] if len(ids) >= 2 else pairs)
    if not pairs:
        if turn.has("without") and len(ids) == 2:
            ids = ids[::-1]  # "ECE 484 without ECE 210" asks about ECE 484
        targets = [c for i in (ids or turn.context.focus or pool)[-2:] if (c := catalog.get(i)) and i not in lacking]
        if not targets:
            return None
        asked = lacking[0] if lacking else next((i for i in pool if i != targets[-1].course_id), "")
        if not asked:
            return None
        if len(ids) == 2 and turn.has("counts? (?:for|towards?|as)|enough|satisf\\w+"):  # "does CS 101 count for CS 128?"
            asked, targets = ids[0], [c for c in [catalog.get(ids[1])] if c] or targets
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
                lines.append(f"Not strictly: **{other}** is one option for {_name(target)}. The catalog accepts {requirements([clause])}.")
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
    if len(turn.named) > len(outside) and not turn.has("prerequisites?|require\\w*|needs?"):
        return None
    if item.split()[0] in ("ECE", "CS"):
        return Reply("other_department", f"I can't find **{item}** in the Fall 2026 ECE/CS catalog, so I won't guess about it. Is the number right?", [], turn.context)
    needed_by = [c for c in turn.catalog.dependents(item) if c.number < 500]
    lead = f"**{item}** isn't an ECE or CS course, so I don't have its details. Course Explorer has them."
    if len(outside) > 1:
        lead = f"{bold(outside)} aren't ECE or CS courses, so I have no description or grades for them. Course Explorer has them."
    if turn.has("electives?|count|requirement|degree"):
        lead += " I also have no degree requirements, so ask your advisor whether they count."
    if len(outside) > 1 and turn.has("harder|easier|better|compare|difference"):
        return _about(turn, "other_department", [lead], [], [])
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
    if len(ids) > 1 and len(turn.named) < 2 and not turn.has("those|them|these|both"):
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
    if turn.has("cross\\S*|same as") and len(courses) == 1:
        turn.named = [courses[0].course_id]
        return same_course(session, turn)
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
    if len(turn.named) >= 2 and turn.has("counts? (?:for|towards?|as)|satisf\\w+|enough for"):
        return requires(session, turn)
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
            else f"{_other_number(first)}"
        ]
        if first.no_credit_with:
            lines.append(f"The catalog also gives no credit for both it and {listing(first.no_credit_with, 'or')}.")
        done = [i for i in turn.done if i in first.no_credit_with]
        if done:
            lines = [f"No. Credit is not given for both {_name(first)} and {bold(done)}, which you've completed."]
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
    if second is not None and not clash and (clauses_with(first, {other}) or clauses_with(second, {first.course_id})):
        before, after = (second, first) if clauses_with(first, {other}) else (first, second)
        lines.append(f"No. {_name(after)} builds on {_name(before)}: the catalog lists it as a prerequisite or option.")
        for course in (before, after):
            lines.append(f"- {named(course)}: {summary(course)}")
        return _about(turn, "cross_listing", lines, [first.course_id, other], [after.course_id])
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


def _other_number(course: CourseFacts) -> str:
    """Cross-listings outside our catalog, such as "Same as CSE 521"."""
    match = re.search(r"\bSame as ([^.]+)\.", course.description)
    outside = [i for i in re.findall(r"\b[A-Z]{2,5} \d{3}\b", match.group(1)) if i != course.course_id] if match else []
    if outside:
        return f"Not with an ECE or CS number: the catalog says {_name(course)} is the same as {bold(outside)}."
    return f"No, the catalog doesn't list {_name(course)} under another ECE or CS number."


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
     r"laborator\w*|lab\b|projects?|program\w*|implement\w*|hands-on|design project|software|tool-oriented|applied"),
    (r"theor\w+|proofs?|conceptual|abstract", "theory", r"theor\w+|proofs?|formal\w*|mathematical\w*|principles"),
    (r"math\w*", "math", r"mathemat\w*|probabilit\w*|statistic\w*|linear algebra|calculus|transform\w*|equations?|optimization|proofs?|numerical|stochastic|fourier"),
)


_SHORT = {"em": "expectation maximization", "svm": "support vector machines", "svms": "support vector machines", "rl": "reinforcement learning",
          "nlp": "natural language", "dp": "dynamic programming", "vm": "virtual memory", "cnn": "convolutional", "cnns": "convolutional", "llms": "language models"}


def _named_contents(turn: Turn, courses: list[CourseFacts]) -> Reply | None:
    """"Does CS 446 cover support vector machines and EM?": check each item."""
    text = re.sub(r"\b[A-Z]{2,4} \d{3}\b", "it", turn.text)
    match = re.search(r"\b(?:cover|teach|include|mention|discuss|touch on|go over|go into|deal with|talk about)(?:s|es|ing)?\s+(.+?)(?:\?|\.|$|, or\b| or is\b| or just\b)", text, re.I)
    if match is None or len(courses) > 4:
        return None
    items = [re.sub(r"^(?:any|some|the|a|an|much|about|stuff like|things like|topics like)\s+|\s+(?:at all|too|in depth|or not|a lot|much|well)$", "", i.strip(), flags=re.I) for i in re.split(r",|\band\b|\bor\b|/", match.group(1))]
    items = [i for i in items if i and len(i.split()) <= 4 and i.lower() not in _ASK_WORDS]
    if not items or any(re.search(rf"\b(?:{s[0]})\b", i, re.I) for i in items for s in _STYLE):
        return None
    lines = []
    for course in courses:
        body = f"{course.title}. {course.description}"
        yes, no, quotes = [], [], []
        for item in items:
            full = _SHORT.get(item.lower(), item)
            words = [re.escape(w[: max(4, len(w) - 2)]) for w in full.split()]
            topic = next((t for t in TOPICS if t.asked.fullmatch(item)), None)
            hit = re.search(r"\b" + r"\w*[\s,-]+".join(words), body, re.I) or (topic.course.search(body) if topic else None)
            (yes if hit else no).append(full if full != item else item)
            if hit:
                quotes.append(_around(body, hit.start(), hit.end()))
        if yes:
            lines.append(f"Yes, the catalog text of {_name(course)} names {listing(yes)}: {' '.join(f'“{q}”' for q in dict.fromkeys(quotes[:2]))}")
            if no:
                lines.append(f"It doesn't name {listing(no, 'or')}.")
        else:
            lines.append(f"Not by name: the catalog text of {_name(course)} doesn't mention {listing(no, 'or')}. It covers: {overview(course, 420)}")
            for item in no[:1]:
                first = re.compile(rf"\b{re.escape(item)}", re.I)
                others = sorted((c for c in turn.catalog.courses.values() if c.is_ordinary and c not in courses and first.search(f"{c.title}. {c.description}")), key=lambda c: -c.students)
                if 1 <= len(others) <= 12:
                    lines.append(f"These do mention {item}: {listing(f'{c.course_id} ({c.title})' for c in turn.catalog.merge_cross_listed(others)[:3])}.")
    lines.append("That is only the catalog description; the syllabus may go further.")
    return _about(turn, "covers", lines, [c.course_id for c in courses], [courses[0].course_id])


def _around(text: str, start: int, end: int, width: int = 70) -> str:
    left, right = max(0, start - width), min(len(text), end + width)
    piece = text[left:right]
    if left:
        piece = "…" + piece.split(" ", 1)[-1]
    if right < len(text):
        piece = piece.rsplit(" ", 1)[0] + "…"
    return piece


def covers(session: Session, turn: Turn) -> Reply | None:
    """Look the topic up in the catalog text and quote it."""
    if turn.has("can i take|eligible|fixed topic") and (course := main_course(turn)):
        if turn.has("fixed topic") and not course.is_ordinary:
            return _about(turn, "covers", [f"No. {_name(course)} is {course.title}: the subject changes by section and term, so check Course Explorer for the current ones."], [course.course_id])
    text = re.sub(r"\b[A-Z]{2,4} \d{3}\b", " ", turn.text)
    text = re.sub(r"\b3-?d\b", "three-dimensional", text, flags=re.I)
    courses = turn.catalog.merge_cross_listed(courses_of(turn) or options_of(turn)[:4])
    if not courses and turn.topics:
        courses = flagship(turn, turn.topics[-1])[:1]
    if not courses:
        return None
    if turn.has("leads? to|opens?|unlocks?"):
        return unlocks(session, turn)
    if reply := _named_contents(turn, courses):
        return reply
    style = next((s for s in _STYLE if re.search(rf"\b(?:{s[0]})\b", text, re.I)), None)
    words = [w for w in re.findall(r"[a-z][a-z0-9+#-]+", text.lower()) if w not in _ASK_WORDS and not w.startswith("ece")]
    topics = [t for t in TOPICS if t.key in find_topics(text)]
    if not style and not topics:
        # Only quote back words the catalog itself uses, not the whole remark.
        words = [w for w in words if any(re.search(rf"\b{re.escape(w)}", c.description, re.I) for c in turn.catalog.courses.values())]
        if not words or len(turn.text.split()) > 14 and not turn.has("cover\\w*|teach\\w*|includ\\w*|about|learn|touch\\w*|mention\\w*"):
            return None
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
            head = words[0] if len(words) > 1 and len(words[0]) >= 6 else ""
            near = next((s for s in re.split(r"[.;:,]\s+", course.description) if head and re.search(rf"\b{re.escape(head)}\b", s, re.I)), "")
            if near:
                lines.append(f"Partly: the catalog text of {_name(course)} doesn't name {label}, but it lists “{near.strip()}”, which is close.")
                continue
            lines.append(f"The catalog text of {_name(course)} doesn't mention {label}. It covers: {overview(course)}")
            others = [c for c in turn.catalog.merge_cross_listed(turn.catalog.courses.values()) if c.is_ordinary and c not in courses and any(p.search(f"{c.title}. {c.description}") for p in patterns)]
            if not style and 1 <= len(others) <= 12:
                others.sort(key=lambda c: -c.students)
                lines.append(f"These do mention it: {listing(f'{c.course_id} ({c.title})' for c in others[:3])}.")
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
    if len(text) > limit + 80:  # never stop in the middle of a word
        text = text[: limit + 80].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return text or summary(course)


def _use_for(turn: Turn, course: CourseFacts, topic: str) -> str:
    """Whether a course helps with a subject, from its text and what needs it."""
    label = topic_label(topic)
    leads = [c for c in turn.catalog.dependents(course.course_id) if topic_score(c, topic) >= 1.5 and c.is_ordinary]
    if topic_score(course, topic) > 0:
        return f"Yes: the catalog text of {_name(course)} itself mentions {label}."
    if leads:
        return f"Yes, as a step: {listing(f'{c.course_id} ({c.title})' for c in leads[:3])} {'is' if len(leads) == 1 else 'are'} about {label} and list{'s' if len(leads) == 1 else ''} {_name(course)}."
    better = [c for c in flagship(turn, topic) if c.course_id not in turn.done_set][:3]
    more = f" {bold(c.course_id for c in better)} {'is' if len(better) == 1 else 'are'} closer." if better else ""
    fits = f" It fits {listing([topic_label(t) for t in course.tags[:2]])} better." if course.tags else ""
    return f"Not directly: nothing in the catalog links {_name(course)} to {label}.{fits}{more}"


def wrong_average(turn: Turn, course: CourseFacts) -> str:
    """The student quoted an average that the data contradicts."""
    match = re.search(r"(?<![\d.])([1-4]\.\d{1,2})(?![\d.])", turn.text)
    if match is None or course.gpa is None or abs(float(match.group(1)) - course.gpa) < 0.15:
        return ""
    return f"That number doesn't match my data: {_name(course)} averages {gpa(course)}, not {match.group(1)}."


def why_grades(turn: Turn, course: CourseFacts) -> Reply:
    """"Why is it so brutal?": check the premise, then say what we can't know."""
    if course.gpa is None:
        return _about(turn, "explain", [f"No grades are published for {_name(course)}, so I can't tell whether that's true."], [course.course_id])
    says_hard = turn.has("low|hard|brutal|difficult|bad|tough")
    really_hard = is_hard(course)
    average = f"it averages {gpa(course)} over {course.students:,} students"
    if says_hard and not really_hard:
        lines = [f"The grades don't show that: {_name(course)} {average[3:]}{', which is on the easy side' if course.gpa >= 3.5 else ''}."]
    elif not says_hard and really_hard:
        lines = [f"It isn't high: {_name(course)} {average[3:]}, lower than most."]
    else:
        lines = [f"My data shows that {_name(course)} {average[3:]}, but not why."]
    if wrong := wrong_average(turn, course):
        lines = [wrong]
    clues = []
    if course.has_projects or course.has_labs:
        clues.append("it has lab or project work, which often grades higher")
    if course.number >= 400 and not really_hard:
        clues.append("upper-level students choose it, so they tend to be prepared")
    if really_hard and course.is_math_heavy:
        clues.append("it is math-heavy")
    if really_hard and course.number < 400:
        clues.append("many students have to take it, not only those who like it")
    if clues:
        lines.append(f"Likely reasons, as a guess: {listing(clues)}.")
    return _about(turn, "explain", lines, [course.course_id])


def about(session: Session, turn: Turn) -> Reply | None:
    courses = courses_of(turn)
    if not courses:
        return other_department(session, turn)
    if len(courses) > 1:
        lines = [f"- {named(c)}: {overview(c, 200)} Average GPA {gpa(c)}." for c in courses]
        return _about(turn, "about", lines, [c.course_id for c in courses], [])
    course = courses[0]
    lines = []
    goal = next((c for i in turn.context.focus if len(turn.named) == 1 and i not in turn.named and (c := turn.catalog.get(i))), None)
    if goal and turn.has("help\\w*|useful|waste|worth|prepare\\w*"):
        listed = clauses_with(goal, turn.catalog.expand([course.course_id]))
        lines.append(f"Yes: {_name(goal)} lists it as a prerequisite or option." if listed else
                     f"You don't need it: {_name(goal)} asks for {requirements(goal.clauses) or 'no courses'}. It would give you extra practice, but it is optional.")
        lines.append(f"{_name(course)} covers: {overview(course, 200)}")
        lines.append(f"{_name(goal)} covers: {overview(goal, 200)}")
        return _about(turn, "about", lines, [course.course_id, goal.course_id], [goal.course_id])
    aims = [t for t in turn.topics if t not in ("programming",)]
    if aims and turn.has("useful|worth|point|matter|help\\w*|good|waste|why|relevant|for"):
        lines.append(_use_for(turn, course, aims[0]))
    elif turn.has("useful|worth|point|matter|need it|helpful|good|waste|why"):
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
    if turn.context.selection and course.course_id not in turn.context.courses:
        limits = turn.context.selection
        broken = [w for w, bad in (("projects or teamwork", limits.no_projects and course.has_projects), ("labs", limits.no_labs and course.has_labs)) if bad]
        if broken:
            return _about(turn, "difficulty", [f"Probably not for you: the catalog text of {_name(course)} mentions {listing(broken)}, which you wanted to avoid.", f"By grades it averages {gpa(course)} over {course.students:,} students.", f"It covers: {overview(course)}"], [course.course_id])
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
        asked_easy = turn.has("easy|easier|easiest|chill|light")
        verdict = f"{'Yes' if asked_easy else 'No'}, by grades it's on the easier side: {_name(course)} {average[3:]}."
    lines = [f"{wrong} {verdict}" if (wrong := wrong_average(turn, course)) else verdict]
    missing = turn.catalog.unmet(course, turn.done_set)
    if turn.has("should i|wait|avoid|postpone|put (?:it )?off"):
        if turn.done and missing:
            lines.insert(0, f"You have to wait anyway: for {_name(course)} you still need {requirements(missing)}. Take that next.")
        elif turn.has("wait|avoid|postpone|put (?:it )?off"):
            later = [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]
            lines.insert(0, f"I wouldn't wait long: {len(later)} courses build on it. Take it in a semester where the rest is light." if len(later) >= 4 else "Waiting costs you little: few courses build on it.")
    beginner = turn.has("never|new to|no experience|beginner|scared|die|survive|b4|before")
    if beginner and course.number < 200:
        school = " beyond high-school math" if any(c.has_other_alternative for c in course.clauses) else ""
        lines.append(f"It's a first course{f', with no prerequisites{school}' if not course.clauses or school else ''}, so it is built for people who are new to this. Start assignments early and use office hours.")
    elif turn.has("cooked|dying|struggl\\w+|drown\\w*|die|scared|worr\\w+|stress\\w*"):
        lines.append("You're not alone in finding it hard. Office hours and starting early help most.")
    regular = course.regular_terms
    if len(regular) >= 4 and abs(regular[-1].gpa - course.gpa) >= 0.08:
        word = "kinder" if regular[-1].gpa > course.gpa else "lower"
        lines.append(f"The latest regular term was {word}: {regular[-1].gpa:.2f} in {term_name(regular[-1].term)}.")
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
    if len(courses) == 1 and turn.context.focus and turn.context.focus[0] != courses[0].course_id and turn.has("what if|if i|wait|should|ok for|ready|for it"):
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
    if turn.has("realistic|still|possible|give up|screwed|cooked|doomed") and not failed and (turn.topics or find_direction(turn.text)):
        question = next((s for s in re.split(r"(?<=[.?!])\s+", turn.text) if "?" in s), turn.text)
        aim = topic_label((find_topics(question) or turn.topics or [find_direction(turn.text)])[0])
        common = f" {_name(course)} averages only {gpa(course)}, so a rough grade there is common." if is_hard(course) else ""
        lines.append(f"Yes, {aim} is still realistic. One grade doesn't close a field.{common}")
        shown = [c for i in turn.context.courses if (c := turn.catalog.get(i))]
        free = [c for c in shown if not clauses_with(c, turn.catalog.expand([course.course_id]))][:3]
        if free:
            lines.append(f"From what we looked at, {bold(c.course_id for c in free)} {'does' if len(free) == 1 else 'do'} not build on {_name(course)} directly.")
    if goal is not None and failed:
        steps = in_semesters(turn.catalog, courses_needed(turn.catalog, goal.course_id, turn.done_set - {course.course_id}, goal.department), turn.done_set - {course.course_id})
        lines.append(f"About one semester behind: you'd retake {_name(course)}, and everything after it moves back. The way to {_name(goal)} is {steps_text(steps)}.")
        summers = [t.term[:4] for t in course.terms if t.term.endswith("su")]
        if summers:
            lines.append(f"{course.course_id} has run in summer ({listing(summers[-3:])}), so a summer retake could win that semester back.")
    elif turn.context.kind == "plan" and failed and any(course.course_id in t for t in turn.context.plan):
        plan = turn.context.plan
        now = next(n for n, t in enumerate(plan) if course.course_id in t)
        behind: list[str] = []
        for later in range(now + 1, len(plan)):
            have = turn.done_set | turn.catalog.expand(i for t in plan[:later] for i in t if i != course.course_id and i not in behind)
            behind += [i for i in plan[later] if (c := turn.catalog.get(i)) and turn.catalog.unmet(c, have, [j for j in plan[later] if j != i])]
        lines.append(f"You'd retake {_name(course)}, and what builds on it moves back one semester: {bold(behind)}." if behind else f"You'd retake {_name(course)}; nothing later in the plan depends on it.")
        lines.append("Say “move it to semester 2”, for example, and I'll redo the plan.")
    elif failed or turn.has("midterm|exam"):
        if turn.has("midterm|exam|quiz"):
            lines.append("One bad exam rarely decides a course. Work out what you'd need on the rest, and talk to the instructor this week.")
        else:
            lines.append(f"You'd most likely need to retake {_name(course)} before the courses that build on it.")
    else:
        lines.append(f"{'You' if future or lines else 'No, you'}'{'d' if future else 're'} probably {'still be ' if future else ''}fine: the catalog gives no minimum grade for the courses that need {_name(course)}.")
        lines.append("Your program may have its own rule (for example a C), so check with an advisor.")
    if goal is not None and not failed:
        lines.append(f"{_name(goal)} averages {gpa(goal)}{', which is harder than most' if is_hard(goal) else ''}. Review what it builds on before it starts: {overview(goal, 160)}")
    elif later:
        lines.append(f"What builds on it: {listing(c.course_id for c in later[:4])}{f' and {len(later) - 4} more' if len(later) > 4 else ''}. Go over the weak topics before those start.")
    if course.gpa is not None:
        lines.append(f"For context, {_name(course)} averages {gpa(course)}{'; it is hard for many people' if is_hard(course) else ''}.")
    return _about(turn, "bad_grade", lines, [c.course_id for c in courses], [courses[-1].course_id])


def drop(session: Session, turn: Turn) -> Reply | None:
    if turn.has("drop (?:out of )?(?:cs|ece|ee|engineering|the major)") and not re.search(r"drop (?:CS|ECE) \d", turn.text):
        return bad_grade(session, turn)
    courses = [c for c in courses_of(turn) if c.course_id not in turn.done_set]
    if not courses:
        return None

    def later(course: CourseFacts) -> list[CourseFacts]:
        return [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and c.number < 500]

    if len(courses) > 1:
        reach = {c.course_id: turn.catalog.reach(c.course_id) for c in courses}
        ranked = sorted(courses, key=lambda c: (reach[c.course_id], c.gpa or 4))
        spread = reach[ranked[-1].course_id] - reach[ranked[0].course_id]
        if spread <= 3:  # no real difference: the harder one costs the most effort
            ranked.sort(key=lambda c: c.gpa or 4)
            lines = [f"I'd postpone {_name(ranked[0])}: about as much builds on each of them, and it grades the hardest."]
        else:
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
    if len(turn.named) >= 2 and re.search(r"\bcompare (?:it|that|this)\b", turn.text, re.I):
        ids = list(dict.fromkeys([*(turn.context.focus or turn.context.courses)[:1], *ids]))
    courses = [c for i in ids if (c := turn.catalog.get(i))][:4]
    outside = [i for i in ids if turn.catalog.get(i) is None]
    if len(courses) + len(outside) < 2 or not courses:
        return None
    if len(courses) == 2 and courses[1].course_id in courses[0].aliases:
        return same_course(session, turn)
    if turn.has("theor\\w+|coding|hands[- ]on|proofs?"):
        return covers(session, turn)
    shared = accepts_either(turn, ids[0], ids[1]) if len(ids) == 2 else []
    twins = [(c, o) for n, c in enumerate(courses) for o in courses[n + 1:] if o.course_id in c.aliases]
    courses = turn.catalog.merge_cross_listed(courses)
    lines = [f"The main difference: {'; '.join(f'{_name(c)} is {c.title}' for c in courses)}."] if len(courses) > 1 else []
    for course in courses:
        needs = requirements(course.clauses) if course.clauses else "no listed courses"
        limits = f" ({restrictions(course)})" if restrictions(course) and (not course.is_ordinary or not course.clauses) else ""
        lines.append(f"- {named(course)}: {overview(course, 260)} Needs {needs}{limits}. {course.credit_hours or ''}, average GPA {gpa(course)}, {course.students:,} students.")
    if twins:
        lines.insert(0, f"{_name(twins[0][0])} and {_name(twins[0][1])} are one class listed under two numbers.")
    if turn.has("workload|hours (?:per|a) week|how much work"):
        lines.append("I have no workload data; the credit hours and the course text above are the nearest hint.")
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

