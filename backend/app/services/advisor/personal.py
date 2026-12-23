"""Answers that depend on what the student says about themselves.

"I'm in business", "I haven't done PHYS 212 yet", "should I even keep going":
the last question must be answered again with that fact, not repeated.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from sqlalchemy.orm import Session

from app.services.advisor import answers, plans
from app.services.advisor.catalog import CourseFacts
from app.services.advisor.goals import GOALS, goal_by_key
from app.services.advisor.language import Turn
from app.services.advisor.phrases import Reply, bold, gpa, listing, named, readiness, requirements, term_name
from app.services.advisor.situations import gentle_start, known_courses, one_of_each_side, say

_OUTSIDE = r"business|econ(?:omics)?|finance|accounting|marketing|psych(?:ology)?|bio(?:logy)?|chem(?:istry)?|history|english|journalism|art|design|music|education|communications?|advertising|political science|poli ?sci|sociology|philosophy|linguistics|las|ACES|kinesiology"
_NON_MAJOR = re.compile(rf"\bi(?:'?m| am)(?: an?| in)* (?:{_OUTSIDE})\b|\b(?:{_OUTSIDE}) (?:major|student|kid)\b|\bnot (?:an? )?(?:engineer\w*|stem|cs|ece)(?: major| student)?\b", re.I)
_FOR_OTHERS = re.compile(r"non-?(?:science|engineer|tech|major)|outside the college of engineering", re.I)
_BEGINNER = re.compile(r"\b(?:only|just|barely|never|little|no|zero|not much)\b[^.?!]{0,30}\b(?:python|java|cod(?:e|ed|ing)|programm\w+|cs|high school|hs|experience)\b", re.I)
_MISSING = re.compile(r"\b(?:haven'?t|have not|didn'?t|did not|not) (?:\w+ ){0,2}?(?:done|taken|take|had|finished|do|did)\b", re.I)
# Which side of ECE/CS each goal's courses are on.
_ECE_GOALS = {"embedded", "chips", "robotics", "control"}


def _codes(turn: Turn) -> list[str]:
    """Course numbers, also "physics 212" and "math 231" in lower case."""
    text = re.sub(r"\bphysics\b", "PHYS", turn.text, flags=re.I)
    return [f"{subject.upper()} {number}" for subject, number in re.findall(r"\b(ECE|CS|MATH|PHYS|STAT) (\d{3})\b", text, re.I)]


def _open_now(turn: Turn, course: CourseFacts) -> bool:
    return not turn.catalog.unmet(course, turn.done_set)


def for_outsiders(session: Session, turn: Turn) -> Reply | None:
    """"I'm in business, so which one": the class written for them."""
    said = " ".join([*turn.history[-3:], turn.raw])
    if not _NON_MAJOR.search(said) or turn.named:
        return None
    shown = known_courses(turn, turn.context.courses)
    fits = [c for c in shown if _FOR_OTHERS.search(c.description)]
    if fits and _NON_MAJOR.search(turn.raw):
        course = fits[0]
        lines = [f"Then **{course.course_id}**: the catalog says it is meant for students outside science and engineering, like you."]
        lines.append(f"- {named(course)}: average GPA {gpa(course)}, {course.credit_hours}. {answers.overview(course, 260)}")
        lines.append(f"Prerequisites: {readiness(turn.catalog, course, turn.done_set)}.")
        if others := [c for c in shown if c not in fits]:
            lines.append(f"{bold(c.course_id for c in others)} {'is' if len(others) == 1 else 'are'} aimed at science, engineering or CS students; pick {'it' if len(others) == 1 else 'one of them'} only if you want to program more seriously.")
        lines.append("Check whether your college requires a particular one.")
        return say(turn, "choose_course", lines, shown, course.course_id)
    if not turn.has("math\\w*|easy|easier|easiest|chill|light\\w*|gen ?eds?|fun"):
        return None
    found = [
        c for c in turn.catalog.courses.values()
        if c.number < 200 and c.students >= 50 and (c.credits or (0, 0))[0] >= 3 and not c.is_dormant and not c.clauses
        and not c.other_requirements and c.is_ordinary and not c.is_math_heavy
    ]
    found = sorted(found, key=lambda c: (not _FOR_OTHERS.search(c.description), -(c.gpa or 0)))[:3]
    if not found:
        return None
    lines = ["These need no earlier course and suit students outside engineering:", *(f"- {named(c)}: average GPA {gpa(c)}. {answers.overview(c, 150)}" for c in found)]
    lines.append("Some data or logic may still come up. Check that it counts for your program.")
    return say(turn, "course_search", lines, found)


def beginner(session: Session, turn: Turn) -> Reply | None:
    """"I've only done a little Python", after asking about a later course."""
    goal = next((c for c in known_courses(turn, turn.context.courses[:1]) if not _open_now(turn, c)), None)
    if goal is None or turn.done or turn.named:
        return None
    reply = plans.path_to(turn, goal)
    if reply:
        reply.text = f"Then **{goal.course_id}** isn't your first course, and that's normal. The courses before it teach you to program from zero.\n{reply.text}"
    return reply


def first_step(session: Session, turn: Turn) -> Reply | None:
    """"What do I take first then", after a course that is still far away."""
    if turn.done or turn.named or turn.topics or turn.context.kind in ("plan", "list") or not turn.context.courses:
        return None
    goal = turn.catalog.get(turn.context.focus[0] if turn.context.focus else turn.context.courses[-1])
    return plans.path_to(turn, goal) if goal and not _open_now(turn, goal) else None


def without_this_yet(session: Session, turn: Turn) -> Reply | None:
    """"I haven't done PHYS 212 yet, oops", after asking about a semester."""
    missing = [i for i in [*turn.not_taken, *_codes(turn)] if i not in turn.done_set]
    shown = [c for c in known_courses(turn, turn.context.courses) if c.course_id not in missing]
    if not missing or not shown or turn.has("either") or turn.context.kind != "courses":
        return None
    missing = list(dict.fromkeys(missing))
    out = [c for c in shown if any(set(missing) & clause.course_ids() and not clause.concurrent_ok for clause in turn.catalog.unmet(c, turn.done_set))]
    keep = [c for c in shown if c not in out and _open_now(turn, c)]
    if not out:
        return say(turn, "eligibility", [f"That's fine here: {bold(c.course_id for c in shown)} {'does' if len(shown) == 1 else 'do'} not need {listing(missing, 'or')} first."], shown)
    lines = [f"{bold(c.course_id for c in out)} {'requires' if len(out) == 1 else 'require'} {bold(missing)} first, so {'it has' if len(out) == 1 else 'they have'} to wait."]
    lines.append(f"Next semester: {f'keep {bold(c.course_id for c in keep)} and add' if keep else 'take'} **{missing[0]}**. {bold(c.course_id for c in out)} can follow once that and the rest are done.")
    lines += [f"- {named(c)}: {readiness(turn.catalog, c, turn.done_set)}." for c in [*keep, *out]]
    return say(turn, "eligibility", lines, [*keep, *out], out[0].course_id)


def instead_of_blocked(session: Session, turn: Turn) -> Reply | None:
    """"So swap 210 for what": what is missing for it, or another open course."""
    if turn.context.kind == "plan" or len(turn.named) > 1:
        return None
    course = turn.catalog.get(turn.named[0]) if turn.named else None
    if course is None or not turn.done:
        return None
    gap = turn.catalog.unmet(course, turn.done_set)
    keep = [i for i in turn.context.courses if i != course.course_id and i not in turn.done_set]
    known = turn.done_set | turn.catalog.expand(keep)
    others = [
        c for c in turn.catalog.courses.values()
        if c.is_ordinary and not c.is_dormant and c.number < 400 and c.students >= 100 and c.course_id not in known and c != course
        and not turn.catalog.unmet(c, turn.done_set) and not plans.passed_by(turn, c.course_id) and not _FOR_OTHERS.search(c.description)
    ]
    others = turn.catalog.merge_cross_listed(sorted(others, key=lambda c: (c.number // 100 < course.number // 100, -(c.gpa or 0))))[:3]
    if not gap and not others:
        return None
    lines = [f"Swap it for what **{course.course_id}** still needs: {requirements(gap)}. Then you can take it the semester after." if gap else f"In place of **{course.course_id}** you could take:"]
    if others:
        lines += ["If you want another ECE/CS course, these are open to you:"] if gap else []
        lines += [f"- {named(c)}: average GPA {gpa(c)}, {c.credit_hours}." for c in others]
    return say(turn, "course_search", lines, others or [course])


def who_can_take(session: Session, turn: Turn) -> Reply | None:
    """"Can CS majors take it": what the catalog says about majors."""
    shown = known_courses(turn, turn.named or turn.context.focus or turn.context.courses[:1])
    if len(shown) != 1:
        return None
    course = shown[0]
    text = f"{course.description} {course.prerequisite_text or ''}"
    rules = [s.strip() for s in re.split(r"(?<=[.;])\s+", text) if re.search(r"\bmajors?\b|intended for|restricted|outside the college", s, re.I)]
    rules = list(dict.fromkeys(rules))[:3]
    if not rules:
        lines = [f"The catalog lists no major restriction for {named(course)}. Registration may still hold seats for some majors."]
    else:
        lines = [f"Here is what the catalog says about who {named(course)} is for:", *(f"- {rule}" for rule in rules), "If your major isn't named there, you may be able to take it, but ask an advisor whether it counts."]
    lines.append(f"Prerequisites: {readiness(turn.catalog, course, turn.done_set)}.")
    return say(turn, "advice", lines, [course], course.course_id)


def keep_going(session: Session, turn: Turn) -> Reply | None:
    """"Should I even keep going with CS": one grade is not the answer."""
    if turn.context.kind == "plan":
        return None
    side = "CS" if turn.has("cs|computer science") else "ECE" if turn.has("ece|ee|comp ?e") else plans.subject_of(turn)
    ladder = [c for i in plans.FOUNDATIONS[side] if i not in turn.done_set and (c := turn.catalog.get(i)) and _open_now(turn, c)]
    lines = ["One course or one grade doesn't settle it. Two better questions: did you like the work when it went well, and do you know what went wrong?",
             "If you liked it, go over the weak topics and carry on. If you disliked the work itself, look at other majors now, while switching is still cheap."]
    if ladder:
        lines.append(f"A good test is **{ladder[0].course_id}** ({ladder[0].title}, average GPA {gpa(ladder[0])}): it shows whether the next step feels better.")
    lines.append("I don't know your program's grade rules, so talk to an advisor about those.")
    return say(turn, "advice", lines, ladder[:1])


def both_interests(session: Session, turn: Turn) -> Reply | None:
    """"I like robots and also games", while choosing between ECE and CS."""
    before = " ".join(turn.history[-3:])
    before = f"{before} {turn.text}"
    if turn.done or turn.named or not (re.search(r"\b(?:ece|ee)\b", before, re.I) and re.search(r"\bcs\b", before, re.I)):
        return None
    goals = [g for g in GOALS if g.asked.search(turn.text)][:3]
    if not goals:
        return None
    sides, lines = set(), []
    if turn.has("(?:build\\w*|mak\\w+) (?:stuff|things)|hands[- ]on|with my hands|hardware|circuits?|solder\\w*"):
        sides.add("ECE")
        lines.append("- **Building things by hand** leans ECE: the ECE 110 lab works with circuits, sensors and motors, and ECE 385 builds digital hardware.")
    for goal in goals:
        side = "ECE" if goal.key in _ECE_GOALS else "CS"
        sides.add(side)
        core = known_courses(turn, list(goal.core))[:3]
        lines.append(f"- **{goal.label[0].upper()}{goal.label[1:]}** leans {side}: {listing(f'{c.course_id} ({c.title})' for c in core)}.")
    lead = f"That points to {sides.pop()}:" if len(sides) == 1 else "Those pull in two directions, so Computer Engineering, which sits between ECE and CS, is worth a look:"
    lines = [lead, *lines, "To try both sides early, take **CS 124** and **ECE 110**. Neither needs an earlier college course."]
    return say(turn, "advice", lines, known_courses(turn, ["CS 124", "ECE 110"]))


def one_for_both(session: Session, turn: Turn) -> Reply | None:
    reply = one_of_each_side(session, turn)
    if reply:
        reply.text = f"No single first course covers both sides. {reply.text}"
    return reply


def pick_some(session: Session, turn: Turn) -> Reply | None:
    """"Only 2 of those, which two": the first ones that fit together."""
    match = re.search(r"\b(?:which|only|just|pick) (two|three|2|3)\b", turn.text, re.I)
    shown = known_courses(turn, turn.context.courses)
    if match is None or turn.named or turn.context.kind != "list" or len(shown) < 3:
        return None
    count = 3 if match.group(1).lower() in ("three", "3") else 2
    ready = [c for c in shown if _open_now(turn, c)]
    picked: list[CourseFacts] = []
    for course in ready:  # the list is already in order of fit
        if len(picked) < count and not (course.gpa and course.gpa < 3.0 and any(p.gpa and p.gpa < 3.0 for p in picked)):
            picked.append(course)
    if len(picked) < count:
        return None
    goal = goal_by_key(turn.context.selection.goal) if turn.context.selection else None
    lines = [f"**{picked[0].course_id}** and {bold(c.course_id for c in picked[1:])}: they fit {goal.label if goal else 'what you asked for'} best, and you have their prerequisites."]
    lines += [f"- {named(c)}: average GPA {gpa(c)}, {c.credit_hours}. {answers.overview(c, 160)}" for c in picked]
    if hard := [c for c in picked if (c.gpa or 4) < 3.0]:
        easier = next((c for c in ready if c not in picked), None)
        lines.append(f"**{hard[0].course_id}** is the heavy one.{f' If that is too much this time, take **{easier.course_id}** ({gpa(easier)}) and keep it for later.' if easier else ''}")
    return say(turn, "choose_course", lines, picked)


def two_tracks(session: Session, turn: Turn) -> Reply | None:
    """"Torn between chip design and robotics": one short track for each."""
    goals = [g for g in GOALS if g.asked.search(turn.text)]
    if len(goals) != 2 or turn.named or turn.context.kind == "plan":
        return None
    lines, first = ["Here is how each one starts for you:"], []
    for goal in goals:
        core = known_courses(turn, list(goal.core))
        ready = [c for c in core if _open_now(turn, c)][:2]
        later = [c for c in core if c not in ready][:2]
        parts = [f"open now: {listing(f'{c.course_id} ({c.title})' for c in ready)}" if ready else "nothing is open yet"]
        parts += [f"{c.course_id} ({c.title}) needs {requirements(turn.catalog.unmet(c, turn.done_set))}" for c in later]
        lines.append(f"- **{goal.label[0].upper()}{goal.label[1:]}**: {'; '.join(parts)}.")
        first += ready[:1] or later[:1]
    lines.append("Try one first course from each, then go deeper in the one you like.")
    return say(turn, "choose_course", lines, first)


def skip_by_skill(session: Session, turn: Turn) -> Reply | None:
    """"Could I skip any of that if I already know how to code?"."""
    shown = known_courses(turn, turn.named or turn.context.courses)
    coding = [c for c in shown if c.course_id in ("CS 124", "CS 128", "ECE 220") and c.course_id not in turn.done_set]
    if not shown or turn.context.kind == "plan":
        return None
    lines = [f"Not officially: knowing how to code doesn't replace a listed prerequisite. {bold(c.course_id for c in coding)} {'is' if len(coding) == 1 else 'are'} what your experience covers, so ask the department about a proficiency exam or an override." if coding
             else "Not officially. None of these is only about learning to code, so experience alone doesn't cover them."]
    lines.append("Discrete math, linear algebra and probability are math, so coding experience won't stand in for those.")
    return say(turn, "not_in_data", lines, coding or shown[:1])


def for_science(session: Session, turn: Turn) -> Reply | None:
    """"I'm in bio, which one": CS 101 or CS 124."""
    if turn.named or not {"CS 101", "CS 124"} <= set(turn.context.courses):
        return None
    pair = known_courses(turn, ["CS 101", "CS 124"])
    lines = ["Then **CS 101** fits: the catalog says it is meant for engineering and science majors.",
             f"It needs {requirements(pair[0].clauses)}, so check that you have the calculus first.",
             "Take **CS 124** if you might go on in CS: it lists only high-school math, and CS 128 accepts CS 124 but not CS 101.",
             *(f"- {named(c)}: average GPA {gpa(c)}, {c.credit_hours}." for c in pair)]
    return say(turn, "choose_course", lines, pair, "CS 101")


_LANGUAGES = r"python|java|c\+\+|c|assembly|verilog|systemverilog|matlab|javascript|rust|coding|programming"


def is_it_all(session: Session, turn: Turn) -> Reply | None:
    """"Is 220 all C coding?": what the catalog says is in it."""
    match = re.search(rf"\b(?:all|only|just|mostly|basically|entirely) ({_LANGUAGES})(?![\w+])", turn.text, re.I)
    shown = known_courses(turn, turn.named or turn.context.focus[:1])
    if match is None or len(shown) != 1:
        return None
    course, word = shown[0], match.group(1)
    flags = 0 if len(word) == 1 else re.I
    word = word.upper() if len(word) == 1 else word
    parts = [p.strip() for p in re.split(r"[.;:]\s+", course.description) if p.strip()]
    hits = [p for p in parts if re.search(rf"\b{re.escape(word)}(?![\w+#])", p, flags)]
    if hits:
        lines = [f"Partly true: {word} is a real part of {named(course)}, but the catalog lists other things too.", f"It covers: {answers.overview(course, 420)}"]
    else:
        lines = [f"The catalog text of {named(course)} doesn't mention {word}, so I can't confirm that.", f"It covers: {answers.overview(course, 420)}"]
    return say(turn, "covers", lines, [course], course.course_id)


def liked_it(session: Session, turn: Turn) -> Reply | None:
    """"I actually liked 110 way more", "more of that stuff"."""
    ids = turn.named or [i for text in turn.history[:-3:-1] if re.search(r"\b(?:liked|loved|enjoyed)\b", text, re.I) for i in turn.mentioned if i.split()[1] in text]
    course = next((c for c in known_courses(turn, ids[:1])), None)
    if course is None or turn.context.kind == "plan" or course.course_id not in turn.done_set | set(turn.context.courses):
        return None
    following = [c for c in turn.catalog.dependents(course.course_id) if c.is_ordinary and not c.is_dormant and c.number < 500 and c.course_id not in turn.done_set]
    if not following:
        return None
    known = turn.done_set | turn.catalog.expand([course.course_id])
    ready = [c for c in following if not turn.catalog.unmet(c, known)][:3]
    waiting = [c for c in following if c not in ready][:3]
    lines = [f"That's useful to know. These build directly on **{course.course_id}** ({course.title}):"]
    lines += [f"- {named(c)}: average GPA {gpa(c)}; open to you." for c in ready]
    lines += [f"- {named(c)}: average GPA {gpa(c)}; you still need {requirements(turn.catalog.unmet(c, known))}." for c in waiting]
    if course.course_id == "ECE 110":
        lines.append("ECE 110 is the circuits and electronics side, which points toward Electrical Engineering more than toward programming.")
    return say(turn, "unlocks", lines, [*ready, *waiting], (ready or waiting)[0].course_id)


def if_dropped(session: Session, turn: Turn) -> Reply | None:
    """"Does it mess up 225 if I drop it?"."""
    if len(turn.named) != 1 or not turn.context.focus or not any(re.search(r"\bdrop\w*\b", t, re.I) for t in [turn.text, *turn.history[-1:]]):
        return None
    goal, dropped = turn.catalog.get(turn.named[0]), turn.context.focus[0]
    if goal is None or goal.course_id == dropped or turn.catalog.get(dropped) is None:
        return None
    needed = {i for clause in goal.clauses for i in clause.course_ids()}
    without = turn.done_set - {dropped}
    blocked = [c for c in turn.catalog.unmet(goal, without) if dropped in c.course_ids()]
    if not blocked:
        lead = f"Not directly: **{goal.course_id}** {'accepts something else you have' if dropped in needed else f'does not list **{dropped}**'}."
    else:
        lead = f"Yes: **{goal.course_id}** needs {requirements(blocked)}, so dropping **{dropped}** moves it back at least one semester."
    lines = [lead, f"Prerequisites of {goal.course_id}: {requirements(goal.clauses)}."]
    meanwhile = [requirements([c]) for c in turn.catalog.unmet(goal, without) if c not in blocked]
    if blocked and meanwhile:
        lines.append(f"You can use the time for the rest of what it needs: {listing(meanwhile)}.")
    return say(turn, "eligibility", lines, [goal], dropped)


def need_a_language(session: Session, turn: Turn) -> Reply | None:
    if turn.named or turn.done:
        return None
    lines = ["No. The first courses start from zero: **CS 124** lists only high-school math, and **ECE 110** lists no prerequisites.",
             "Trying a little programming over the summer makes the first weeks easier, but no course here asks for it."]
    return say(turn, "start", lines, known_courses(turn, ["CS 124", "ECE 110"]))


def did_not_pass(session: Session, turn: Turn) -> Reply | None:
    """"I'm retaking 210, didn't pass it. What breaks in that plan?"."""
    course = turn.catalog.get(turn.named[0]) if turn.named else None
    if course is None:
        return None
    done = turn.done_set - {course.course_id}
    if turn.context.kind != "plan":
        return None
    rows = []
    for number, term in enumerate(turn.context.plan, 1):
        rows += [(number, c) for i in term if (c := turn.catalog.get(i)) and any(course.course_id in k.course_ids() for k in turn.catalog.unmet(c, done))]
    if rows:
        lines = [f"These need **{course.course_id}** passed first: {listing(f'{c.course_id} (semester {n})' for n, c in rows)}."]
    else:
        lines = [f"Nothing breaks by prerequisites: no course in the plan lists **{course.course_id}**."]
    hours = f"{course.credits[0]} credit hours" if course.credits else "a course"
    lines.append(f"But the retake adds {hours} to a semester, and it averages {gpa(course)}. Say “add {course.course_id} to semester 1”, and move something else back if that is too much.")
    return Reply("plan", "\n".join(lines), turn.context.courses, turn.context)


def internship(session: Session, turn: Turn) -> Reply | None:
    ready = [i for i in ("CS 124", "ECE 220", "CS 128", "CS 225") if i in turn.done_set]
    lines = ["I only have course data, so treat this as general advice, not something I looked up.",
             "- Build one or two small projects you can show and explain.",
             "- Go to the career fairs and talk to people, even in your first year. Student clubs and research groups are often easier to get into than a company.",
             "- Apply early, and look at programs made for first- and second-year students."]
    lines.append(f"From your courses, {bold(ready[-1:])} is worth putting on a résumé." if ready else "In coursework, programming helps most: **CS 124** and **CS 128**, or **ECE 220**, then **CS 225**, which covers what many technical interviews ask.")
    return say(turn, "advice", lines, [])


def in_summer(session: Session, turn: Turn) -> Reply | None:
    shown = known_courses(turn, turn.named or turn.context.focus or turn.context.courses[:1])
    if len(shown) != 1 or turn.context.kind == "plan":
        return None
    course = shown[0]
    past = [t for t in course.terms if t.term.endswith("su")]
    if not past:
        return say(turn, "offered", [f"Probably not: I have no summer grade records for **{course.course_id}** since 2021. Very small sections are not published, so check Course Explorer."], [course], course.course_id)
    last = past[-1]
    lines = [f"Possibly: **{course.course_id}** has summer grade records in {listing(t.term[:4] for t in past[-4:])}. The latest, {term_name(last.term)}, had {last.students} students and an average GPA of {last.gpa:.2f}."]
    lines.append("That doesn't promise next summer. Summer terms are shorter, so the pace is faster.")
    if later := [c.course_id for c in turn.catalog.dependents(course.course_id) if c.is_ordinary][:3]:
        lines.append(f"Finishing it then keeps the fall free for what builds on it, such as {bold(later)}.")
    lines.append(f"Prerequisites: {readiness(turn.catalog, course, turn.done_set)}.")
    return say(turn, "offered", lines, [course], course.course_id)


def skip_with_credit(session: Session, turn: Turn) -> Reply | None:
    """"Can I skip straight to 128 with AP comp sci?"."""
    course = turn.catalog.get(turn.named[-1]) if turn.named else None
    if course is None or not course.clauses:
        return None
    lines = [f"Only if that gives you UIUC credit for what **{course.course_id}** needs: {requirements(course.clauses)}.",
             "I don't have AP, transfer or placement rules. Check UIUC's AP credit table, or ask the department about a proficiency exam."]
    return say(turn, "no_transfer", lines, [course], course.course_id)


def ap_calculus(session: Session, turn: Turn) -> Reply | None:
    if turn.named:
        return None
    lines = ["It can help. I don't have the AP credit rules, so check how your score posts.",
             "**CS 124** lists only high-school math, so you can start it either way. If the credit posts as MATH 220 or MATH 221, **CS 173** opens right after CS 124, and you can go on to the next calculus course."]
    return say(turn, "no_transfer", lines, known_courses(turn, ["CS 124", "CS 173"]))


def math_worry(session: Session, turn: Turn) -> Reply | None:
    """"I'm bad at math, will it be hard": how much math the course needs."""
    shown = known_courses(turn, turn.named or turn.context.focus or turn.context.courses[:1])
    if len(shown) != 1 or turn.context.kind == "plan":
        return None
    course = shown[0]
    math = [c for c in course.clauses if any(i.split()[0] in ("MATH", "STAT") for i in c.course_ids())]
    if math or course.is_math_heavy:
        lead = f"Math matters for {named(course)}. {f'It needs {requirements(math)}.' if math else 'Its catalog text is math-heavy.'}"
    else:
        lead = f"Weak math matters less here: {named(course)} lists no math prerequisite and its catalog text isn't math-heavy."
    return say(turn, "difficulty", [lead, f"It averages {gpa(course)} over {course.students:,} graded students, so it is {'hard for many people' if (course.gpa or 4) < 3.0 else 'about average by grades' if (course.gpa or 0) < 3.5 else 'on the easier side'}.", f"It covers: {answers.overview(course, 260)}"], [course], course.course_id)


def too_much(session: Session, turn: Turn) -> Reply | None:
    """"Is that too much with MATH 231 also"."""
    outside = [i for i in dict.fromkeys(_codes(turn)) if turn.catalog.get(i) is None]
    shown = known_courses(turn, [*turn.context.courses, *turn.named])
    if not outside or not 1 <= len(shown) <= 4 or turn.context.kind == "plan" or not all(c.credits and c.gpa for c in shown):
        return None
    hours = sum(c.credits[0] for c in shown)
    hard = min(shown, key=lambda c: c.gpa)
    lines = [f"{'It would be a heavy semester' if hard.gpa < 3 or hours >= 10 else 'It looks manageable'}: {bold(c.course_id for c in shown)} {'is' if len(shown) == 1 else 'are'} {hours} credit hours, plus {listing(outside)}."]
    lines.append(f"**{hard.course_id}** is the one to watch by grades ({gpa(hard)}).{f' It is mathematical too, so it and {outside[0]} would compete for the same kind of effort.' if hard.is_math_heavy or hard.course_id == 'CS 173' else ''}")
    lines.append(f"I have no grades or workload for {listing(outside)}, so keep the rest of the semester light and ask someone who took them together.")
    return say(turn, "together", lines, shown)


_SHAPES: tuple[tuple[str, Callable[[Session, Turn], Reply | None]], ...] = (
    (r"\b(?:which|only|just|pick) (?:two|three|2|3)\b(?! (?:hours|credits?|semesters?|years?))", pick_some),
    (r"\b(?:didn't|did not|never|don't) (?:actually )?pass(?:ed)?\b|\bfailed\b.*\bplan\b|\bplan\b.*\bfailed\b", did_not_pass),
    (r"\b(?:torn|between|decide|deciding|or)\b", two_tracks),
    (r"\b(?:bio(?:logy)?|chem(?:istry)?|physics|science|math|stats?|neuro\w*|pre-?med)\b.*\bwhich\b", for_science),
    (rf"\b(?:all|only|just|mostly|basically|entirely) (?:{_LANGUAGES})(?![\w+])", is_it_all),
    (r"\b(?:liked|loved|enjoyed)\b|\bmore (?:of )?(?:that|this) (?:stuff|kind|sort|thing)\b", liked_it),
    (r"\b(?:mess(?:es)? up|screw(?:s)? up|delay\w*|affect\w*|hurt\w*)\b", if_dropped),
    (rf"\b(?:need|have|supposed) to (?:already )?(?:know|learn) (?:how to )?(?:code|{_LANGUAGES})\b", need_a_language),
    (r"\btry (?:out )?first\b|\bsee if i like\b", one_of_each_side),
    (r"\bskip\b.*\b(?:know|good at|experience|self[- ]taught)\b.*\b(?:cod\w*|program\w*)\b", skip_by_skill),
    (r"\bap (?:calc\w*|math)\b", ap_calculus),
    (r"\b(?:skip|straight|jump|directly)\b.*\bap\b|\bap (?:comp|cs|computer)\b.*\b(?:skip|straight|directly)\b", skip_with_credit),
    (_NON_MAJOR.pattern + r"|\bno math\b|\b(?:easy|easier|easiest|chill)\b", for_outsiders),
    (_BEGINNER.pattern, beginner),
    (r"\bwhat (?:do|should|would) i (?:take|do|start with) first\b|\bwhere do i start\b", first_step),
    (_MISSING.pattern, without_this_yet),
    (r"\b(?:swap|replace|switch|trade)\b.*\b(?:for|with) what\b|\bwhat (?:do|should|can) i (?:take|do) instead\b", instead_of_blocked),
    (r"\b(?:can|could|are|do)\b.{0,12}\b(?:cs|ece|ee|comp ?e|non-?\w+|other) (?:majors?|students?)\b.{0,12}\b(?:take|get into|allowed|register)\b", who_can_take),
    (r"\b(?:should|do) i (?:even |just |really )?(?:keep going|continue|stick with|give up|quit)\b|\bis (?:cs|ece|engineering) (?:even )?for me\b", keep_going),
    (r"\b(?:i (?:also )?(?:like|love|enjoy|am into)|i'?m into|interested in)\b", both_interests),
    (r"\bfirst (?:class|course)\b.*\bboth\b", one_for_both),
    (r"\b(?:get|find|land|apply)\w*\b.{0,15}\binternships?\b", internship),
    (r"\b(?:in|over|during) (?:the )?summer\b", in_summer),
    (r"\b(?:bad|weak|not (?:good|great)|suck|terrible|struggle)\b.{0,12}\bmath\w*\b", math_worry),
    (r"\b(?:too much|too heavy|too many|overload|manageable|doable)\b", too_much),
)
_EASIER_OPEN = re.compile(r"^\W*(?:so |then |ok |and )*(?:is|are) there (?:any|some|an)?\b.*\b(?:easy|easier|lighter|chill)\b|轻松|简单点|容易点", re.I)


def answer(session: Session, turn: Turn) -> Reply | None:
    for pattern, function in _SHAPES:
        if (re.search(pattern, turn.text, re.I) or function is math_worry and "数学" in turn.raw and re.search("不太好|不好|差|弱", turn.raw)) and (reply := function(session, turn)):
            return reply
    if _EASIER_OPEN.search(turn.raw) and turn.context.kind != "list" and all(i.split()[1] < "300" for i in turn.done):
        turn.context.courses = [i for i in turn.context.courses if i.split()[1] < "300"]
        return gentle_start(session, turn)
    return None
