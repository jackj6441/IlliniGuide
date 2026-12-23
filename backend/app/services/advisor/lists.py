"""Course lists: filter, order, then change them in follow-up questions."""

from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy.orm import Session

from app.services.advisor.catalog import Catalog, CourseFacts
from app.services.advisor.context import ConversationContext, Selection
from app.services.advisor.goals import goal_by_key
from app.services.advisor.language import Turn, read_limits
from app.services.advisor.phrases import (
    GPA_NOTE,
    Reply,
    bold,
    fact_line,
    gpa,
    listing,
    term_name,
)
from app.services.advisor.topics import TOPICS, topic_label, topic_score, word_score
from app.services.tools.directions import find_direction
from app.services.tools.recommend_tools import recommend_courses

MIN_STUDENTS_FOR_ORDER = 100
_GRADUATE_LEVEL = 500
_STOP_WORDS = frozenset(
    """a about all also an and any anything are at avoid be best both but by can class classes cool could
    course courses cover covers covered credit cs do does ece easy easiest electives elective first for
    find from get give good great hard have help hi how i i'd i'm if in interested interesting into is it
    just kind kinds know learn learning least less level like list look looking major me more most my need
    next no not of on one only or other our out please recommend show should some something stuff
    study subject suggest take taking teach teaches tell than that the their them then there these
    they thing things this those to topic topics uiuc undergrad undergraduate us use useful want what
    when where which who will with without work would you your you're really there's any offered
    semester semesters spring fall summer student students freshman sophomore junior senior year
    many much lot hours gpa average above below over under higher lower than exam exams math""".split()
)


# Subjects that extend a direction once its tagged courses run out.
_CHATTER = frozenset(
    """infrastructure infra taken wanna gonna already basic better career chill classes completed currently doing electives enough experience final finish finished focus
    freshman going graduate hands happy heavy honest honestly incoming interest interests international last long masters maybe
    minimum moment month months nothing number numbers offers people person phd pretty previous question questions realistic
    really related requirement research right scared science second single slow specific specifically start started stuff
    summer super systems tough touch transfer undeclared understand university upcoming using week weeks whole working world
    relevant related research match matches matching theoretical resume deciding prerequisite prerequisites worried worth years practical theory technical early group modern professor simple state three types various write""".split()
) | frozenset(Path(__file__).with_name("chatter.txt").read_text(encoding="utf-8").split())
_SUBJECTS_OF = {
    "ai_infra": ("gpu",), "ai_ml": ("machine_learning", "deep_learning"),
    "systems": ("operating_systems", "distributed"), "security": ("security", "crypto"),
    "networking": ("networks", "wireless"), "robotics_cv": ("robotics", "computer_vision"),
    "hardware": ("vlsi",), "signals": ("signals",), "power_energy": ("power",),
    "theory": ("algorithms", "theory"), "computer_architecture": ("architecture",),
    "software_engineering": ("software", "web"), "data_science": ("databases", "data_mining"),
}


def describe(selection: Selection) -> str:
    """The filters in words, so the student can see what was applied."""
    subjects = [topic_label(item) for item in selection.topics]
    if selection.direction and not subjects:
        subjects = [topic_label(selection.direction)]
    if selection.words and not subjects:
        subjects = [" ".join(selection.words)]
    level = "graduate-credit " if selection.graduate else f"{selection.level}00-level " if selection.level else ""
    if selection.level and selection.max_level and selection.max_level != selection.level:
        level = f"{selection.level}00- and {selection.max_level}00-level "
    if selection.credits is not None:
        level += f"{selection.credits}-hour "
    order = {"gpa_high": "the highest-GPA ", "gpa_low": "the lowest-GPA "}.get(selection.order, "")
    parts = [f"{order}{level}{selection.subject or 'ECE/CS'} courses"]
    if subjects:
        parts.append(f"on {listing(subjects, 'or' if selection.any_topic else 'and')}")
        if selection.words and selection.topics:
            parts.append(f"(first those that mention {listing(selection.words, 'or')})")
    if selection.requires:
        parts.append(f"that list {selection.requires} as a prerequisite")
    limits = []
    if selection.min_gpa is not None:
        limits.append(f"average GPA of {selection.min_gpa:g} or higher")
    if selection.max_gpa is not None:
        limits.append(f"average GPA of {selection.max_gpa:g} or lower")
    if limits:
        parts.append(f"with an {listing(limits)}")
    if selection.min_students:
        parts.append(f"{'and' if limits else 'with'} at least {selection.min_students} students of grade data")
    if selection.no_math:
        parts.append("that don't look math-heavy")
    if selection.no_projects or selection.no_labs:
        what = listing([*(["projects or teamwork"] if selection.no_projects else []), *(["labs"] if selection.no_labs else [])], "or")
        parts.append(f"with no {what} in the catalog text,")
    if selection.projects:
        parts.append("with projects or teamwork in the catalog text")
    if selection.only_needs:
        parts.append(f"that need nothing beyond {selection.only_needs}")
    if selection.unwanted:
        parts.append(f"without {listing([topic_label(t) for t in selection.unwanted], 'or')}")
    if selection.no_prereqs:
        parts.append("with no prerequisites listed")
    if selection.recent_students:
        parts.append(f"with more than {selection.recent_students} graded students in the latest regular term")
    if selection.open_only:
        parts.append("whose prerequisites you have")
    return " ".join(parts)


def select(session: Session, turn: Turn, selection: Selection) -> list[CourseFacts]:
    """Every course that passes the filters, best first."""
    catalog = turn.catalog
    fit = _fit_scores(session, turn, selection)
    skipped = catalog.expand(selection.excluded) | turn.done_set
    chosen = []
    for course in catalog.courses.values():
        if course.course_id in skipped or course.course_id not in fit:
            continue
        orientation = selection.credits == 1 and "rientation" in course.title
        if not course.is_ordinary and not orientation:
            continue
        if selection.subject and course.department != selection.subject:
            continue
        if not _level_fits(course, selection):
            continue
        if selection.min_gpa is not None and (course.gpa is None or course.gpa < selection.min_gpa):
            continue
        if selection.max_gpa is not None and (course.gpa is None or course.gpa > selection.max_gpa):
            continue
        if selection.no_math and course.is_math_heavy:
            continue
        if (selection.no_projects and course.has_projects) or (selection.no_labs and course.has_labs) or course.is_dormant:
            continue
        if selection.projects and not course.has_projects:
            continue
        if any(topic_score(course, topic) >= 1 for topic in selection.unwanted):
            continue
        if selection.only_needs and (not course.clauses or not catalog.is_open(course, catalog.expand([selection.only_needs]))):
            continue
        if selection.no_prereqs and (course.clauses or course.prerequisite_text):
            continue
        if selection.recent_students and (not course.regular_terms or course.regular_terms[-1].students <= selection.recent_students):
            continue
        if selection.open_only and not catalog.is_open(course, turn.done_set):
            continue
        if selection.credits is not None and not (course.credits and course.credits[0] <= selection.credits <= course.credits[1]):
            continue
        least = MIN_STUDENTS_FOR_ORDER if selection.order in ("gpa_high", "gpa_low") else 0
        if course.students < (selection.min_students if selection.min_students is not None else least):
            continue
        chosen.append(course)

    if not selection.graduate and selection.level is None and sum(c.number < _GRADUATE_LEVEL for c in chosen) >= 3:
        # No 500-level course that an undergraduate can't enter yet.
        chosen = [c for c in chosen if c.number < _GRADUATE_LEVEL or not turn.done_set or catalog.is_open(c, turn.done_set)]

    def key(course: CourseFacts) -> tuple[float, float, float]:
        average = course.gpa or 0.0
        blocked = bool(turn.done) and not catalog.is_open(course, turn.done_set)
        if selection.order == "gpa_high":
            return (blocked, -average, 0)
        if selection.order == "gpa_low":
            return (average, 0, 0)
        if selection.order == "enrollment":
            return (-course.students, 0, 0)
        # Graduate courses come later unless they fit much better.
        advanced = course.number >= _GRADUATE_LEVEL and not selection.graduate
        if selection.graduate and course.number < _GRADUATE_LEVEL:
            advanced = True  # asked for graduate courses: those come first
        return (-fit[course.course_id] + (0.75 if blocked else 0) + (1.5 if advanced else 0), -course.students, 0)

    return catalog.merge_cross_listed(sorted(chosen, key=key))


def _level_fits(course: CourseFacts, selection: Selection) -> bool:
    if selection.level is not None:
        return selection.level <= course.number // 100 <= (selection.max_level or selection.level)
    if selection.graduate:
        return course.gives_graduate_credit
    # A subject search may show graduate courses, but after the others.
    subject_search = bool(selection.topics or selection.words or selection.requires)
    return course.number < _GRADUATE_LEVEL or subject_search


def _fit_scores(session: Session, turn: Turn, selection: Selection) -> dict[str, float]:
    courses = turn.catalog.courses
    if selection.requires:
        return {item.course_id: 1.0 for item in turn.catalog.dependents(selection.requires)}
    if selection.topics:
        scores = {}
        for course in courses.values():
            each = [topic_score(course, topic) for topic in selection.topics]
            if (max(each) if selection.any_topic else min(each)) > 0:
                scores[course.course_id] = sum(each)
        # One passing mention is noise when other courses are about the subject.
        least = 1.5 if selection.any_topic else len(selection.topics) + 0.5
        shown = turn.catalog.expand(selection.excluded)
        # "Anything else?": once the good matches are shown, weaker ones count.
        scores = {key: value for key, value in scores.items() if key not in shown}
        if goal := goal_by_key(selection.goal):
            for place, item in enumerate(goal.core):
                if item in courses and item not in shown:
                    scores[item] = 20.0 - place
        for item in courses.values() if selection.words else ():
            hits = sum(word_score(item, [word]) > 0 for word in selection.words)
            if hits and item.course_id not in shown:
                scores[item.course_id] = scores.get(item.course_id, 0) + 5.0 * hits
        strong = {key: value for key, value in scores.items() if value >= least}
        return strong if len(strong) >= 2 else scores
    if selection.words:
        found = {item.course_id: word_score(item, selection.words) for item in courses.values()}
        return {key: value for key, value in found.items() if value > 0}
    if selection.direction:
        ranked = recommend_courses(session, selection.direction, turn.done, 60).recommendations
        scores = {
            course.course_id: 0.5 + topic_score(course, topic) / 10
            for topic in _SUBJECTS_OF.get(selection.direction, ())
            for course in courses.values()
            if topic_score(course, topic) >= 3
        }
        return scores | {item.course_id: item.score * 5 for item in ranked}
    return {item: 0.0 for item in courses}


def show(turn: Turn, selection: Selection, found: list[CourseFacts], lead: str = "") -> Reply:
    shown = found[: selection.limit]
    ids = [item.course_id for item in shown]
    lines = [lead or f"Here are {describe(selection)}:"]
    sizes = bool(selection.recent_students) or turn.has("class sizes?|sizes?|enrollment|how (?:big|large)|how many (?:students|people)")
    for item in shown:
        size = f" Latest term with grades: {item.regular_terms[-1].students:,} students ({term_name(item.regular_terms[-1].term)})." if sizes and item.regular_terms else " No published class size." if sizes else ""
        lines.append(fact_line(turn.catalog, item, turn.done_set) + size)
    if turn.has("how many (?:[\\w-]+ ){0,5}(?:courses?|classes)"):
        lines[0] = f"{len(found)}. {lines[0]}"
    notes = []
    if selection.order in ("gpa_high", "gpa_low"):
        least = selection.min_students if selection.min_students is not None else MIN_STUDENTS_FOR_ORDER
        notes.append(f"Only courses with at least {least} graded students. {GPA_NOTE}")
    if selection.level and selection.topics and not selection.goal:
        # The level may have cut the courses that are really about the subject.
        wide = [c for c in turn.catalog.merge_cross_listed(turn.catalog.courses.values()) if c.is_ordinary and not c.is_dormant and not _level_fits(c, selection)]
        best = max((topic_score(c, selection.topics[0]) for c in shown), default=0)
        closer = sorted((c for c in wide if topic_score(c, selection.topics[0]) >= max(3, best)), key=lambda c: -topic_score(c, selection.topics[0]))[:3]
        if closer:
            notes.append(f"Also about {topic_label(selection.topics[0])}, outside that level: {listing(f'{c.course_id} ({c.title})' for c in closer)}.")
    if len(found) > len(shown):
        notes.append(f"{len(found) - len(shown)} more match; ask for more, or add a limit such as a level or GPA.")
    if selection.no_projects or selection.no_labs:
        notes.append("The catalog text can leave such things out, so check the syllabus.")
    if turn.has("exams?|midterms?|finals"):
        notes.append("I have no data on exams, so I couldn't filter by that.")
    if notes:
        lines.append("\n" + " ".join(notes))
    return Reply("course_search", "\n".join(lines), ids, list_context(ids, selection))


def list_context(ids: list[str], selection: Selection | None) -> ConversationContext:
    return ConversationContext(
        kind="list", courses=ids, focus=ids if len(ids) == 1 else [], selection=selection
    )


# --- first question -------------------------------------------------------

_BROAD = re.compile(
    r"\b(?:career|job|infrastructure|infra|engineer|ml systems|recommend|good for|prepare|become|direction|interested in)\b",
    re.IGNORECASE,
)


def names_an_area(turn: Turn) -> bool:
    """"AI infrastructure" or "security" as a whole, not "GPU programming"."""
    return bool(_BROAD.search(turn.text)) and is_broad(turn)


def is_broad(turn: Turn) -> bool:
    """Broad words such as "AI" or "hardware", not a specific subject."""
    broad = {"ai", "machine_learning", "hardware", "security", "data_science", "software", "vlsi", "gpu"}
    return set(turn.topics) <= broad


def words_in(turn: Turn) -> list[str]:
    """The subject words after "about", "in", "learn" and the like."""
    match = re.search(
        r"\b(?:on|about|cover(?:s|ing)?|teach(?:es)?|in|into|for|learn|study|called)\s+(.+)", turn.text, re.I
    )
    if match is None or turn.named:
        return []
    words = [item for item in re.findall(r"[a-z][a-z0-9-]+", match.group(1).lower()) if item not in _STOP_WORDS]
    return [_stem(item)[:30] for item in words] if 1 <= len(words) <= 3 else []


def rare_words(turn: Turn) -> list[str]:
    """Words of the question that only a few catalog texts use, such as
    "superconducting" or "privacy". They say more than a broad topic."""
    text = turn.text
    for topic in TOPICS:
        text = topic.asked.sub(" ", text)
    text = re.sub(r"\b[A-Z]{2,4} \d{3}\b", " ", text).lower()
    words = [w for w in dict.fromkeys(re.findall(r"[a-z][a-z-]{4,}", text)) if w not in _STOP_WORDS and w not in _CHATTER]
    found = []
    for word in words:
        pattern = re.compile(rf"\b{re.escape(_stem(word))}", re.I)
        uses = sum(bool(pattern.search(f"{c.title} {c.description}")) for c in turn.catalog.courses.values())
        if 1 <= uses <= 12:
            found.append(_stem(word)[:30])
    return found[:4]


def _stem(word: str) -> str:
    return re.sub(r"(?:ies|es|s|ing)$", "", word) if len(word) > 5 else word


def nothing(session: Session, turn: Turn, selection: Selection) -> Reply:
    """Say which filters gave nothing, then loosen the strictest one."""
    plain = describe(selection).removeprefix("the ").removeprefix("highest-GPA ")
    if len(selection.topics) > 1 and not selection.any_topic:
        lines = [f"No single course covers {listing(topic_label(i) for i in selection.topics)} in its catalog text. The closest for each:"]
        ids: list[str] = []
        for topic in selection.topics:
            only = selection.model_copy(update={"topics": [topic]})
            for course in select(session, turn, only)[:2]:
                lines.append(fact_line(turn.catalog, course, turn.done_set))
                ids.append(course.course_id)
        return Reply("course_search", "\n".join(lines), ids, list_context(ids, selection))
    broader = find_direction(topic_label(selection.topics[0])) if len(selection.topics) == 1 else None
    if broader and selection.excluded:
        wide = selection.model_copy(update={"topics": [], "direction": broader})
        if found := select(session, turn, wide):
            return show(turn, wide, found, f"That was everything on {topic_label(selection.topics[0])} itself. More on {topic_label(broader)}:")
    if selection.excluded and selection.direction and selection.level is None:
        advanced = selection.model_copy(update={"level": 5})
        if found := select(session, turn, advanced):
            return show(turn, advanced, found, f"That was everything below 500 level. More graduate courses on {topic_label(selection.direction)}:")
    if selection.subject:
        other = selection.model_copy(update={"subject": None})
        if found := select(session, turn, other):
            return show(turn, other, found, f"{selection.subject} has no such course, but {'CS' if selection.subject == 'ECE' else 'ECE'} does. Here are {describe(other)}:")
    for change in (
        {"open_only": False},
        {"recent_students": None},
        {"no_prereqs": False},
        {"projects": False},
        {"credits": None},
        {"no_projects": False, "no_labs": False},
        {"no_math": False},
        {"min_gpa": None, "max_gpa": None},
        {"level": None, "graduate": False},
    ):
        loose = selection.model_copy(update=change)
        if loose == selection:
            continue
        if found := select(session, turn, loose):
            return show(turn, loose, found, f"I found no {plain}. The closest are {describe(loose)}:")
    more = " beyond the ones already shown" if selection.excluded else ""
    return Reply("course_search", f"I have no {plain}{more}.", [], turn.context)


# --- follow-ups -----------------------------------------------------------

_DROP = r"drop|remove|take (?:it|that|them|\w+ \d+) out|exclude|get rid of|leave out|not (?:interested in|a fan of)"
_ELSE = (
    r"(?:some|any)(?:thing| ?ones?|body)? else|any others?|other (?:ones?|options?|courses?|classes)|"
    r"what else|more (?:options?|courses?|classes|of (?:them|those))|show (?:me )?more|besides (?:those|these|them)|"
    r"different ones?|don't (?:like|want) (?:those|them|these|any)|ask for more|anything more"
)


def change_list(session: Session, turn: Turn) -> Reply | None:
    """"Anything else?", "drop the second one", "only 400-level"."""
    context = turn.context
    if context.kind != "list" or context.selection is None:
        return None
    selection = context.selection.model_copy(deep=True)
    catalog = turn.catalog

    if turn.has(_DROP) and (gone := [*turn.named, *turn.ordinal] or _by_topic(turn)):
        keep = [item for item in context.courses if item not in catalog.expand(gone)]
        selection.excluded = _bounded([*selection.excluded, *gone])
        return _refill(session, turn, selection, keep, f"Dropped {bold(gone)}.")
    if turn.just_taken and not turn.named and not turn.has("which|what|can|should"):
        keep = [item for item in context.courses if item not in turn.done_set]
        return _refill(session, turn, selection, keep, f"Noted that you've taken {bold(turn.just_taken)}.")
    if turn.named:
        return None

    subject_change = bool(turn.topics) and not turn.has("one (?:for|on)")
    limited, changed = read_limits(turn, selection)
    if changed and turn.has("does (?:that|this|it) change|change (?:your|the|my) (?:list|answer|mind)"):
        if found := select(session, turn, limited):
            return show(turn, limited, found, f"Yes, it does. Here are {describe(limited)}:")
    if turn.has(_ELSE):
        limited.excluded = _bounded([*selection.excluded, *context.courses])
        found = select(session, turn, limited)
        if not found:
            return nothing(session, turn, limited)
        reply = show(turn, limited, found, f"More {describe(limited).removeprefix('the ')}:")
        if len(reply.courses) < 3:  # "which of them" then means the old ones too
            reply.context.courses = [*reply.courses, *context.courses]
        return reply
    if changed and not subject_change and (turn.points_back or len(turn.text.split()) <= 14):
        narrowing = turn.points_back and turn.has("which|any|only|just|are|do")
        found = select(session, turn, limited)
        if narrowing and selection.order == limited.order:
            within = [item for item in found if item.course_id in context.courses]
            if within:
                return show(turn, limited, within, "Of those, these fit:")
        if found:
            return show(turn, limited, found)
        return nothing(session, turn, limited)
    if subject_change and turn.has("not?|nothing|except|without"):
        gone = _by_topic(turn)
        selection.excluded = _bounded([*selection.excluded, *gone])
        keep = [item for item in context.courses if item not in gone]
        return _refill(session, turn, selection, keep, "Updated.")
    return None


def exchange(session: Session, turn: Turn) -> Reply | None:
    """Replace one course on screen by the best one with the asked limits."""
    context = turn.context
    if not context.courses:
        return None
    gone = [i for i in [*turn.named, *turn.ordinal] if i in context.courses] or _by_topic(turn)[:1]
    if not gone:
        return None
    course = turn.catalog.get(gone[0])
    asked, _ = read_limits(turn)
    asked.open_only = bool(turn.done)
    easier = asked.order == "gpa_high" and course is not None and course.gpa is not None
    if easier:
        asked.min_gpa = max(asked.min_gpa or 0, min(4.0, round((course.gpa or 0) + 0.2, 1)))
    asked.order = "fit"
    asked.excluded = _bounded([*context.courses, *(context.selection.excluded if context.selection else [])])
    tags = list(course.tags) if course else []
    near = {"ai_ml": ["data_science"], "ai_infra": ["systems"], "theory": ["software_engineering"]}
    aimed = find_direction(turn.text)
    for direction in dict.fromkeys([*([aimed] if aimed else []), *tags, *(other for tag in tags for other in near.get(tag, []))]):
        found = select(session, turn, asked.model_copy(update={"direction": direction}))
        found = [item for item in found if item.number < _GRADUATE_LEVEL and item.gpa is not None]
        if not found:
            continue
        new = found[0].course_id
        ids = [new if item == gone[0] else item for item in context.courses]
        lead = f"Swapped **{gone[0]}** for **{new}**{', which looks less mathematical' if asked.no_math else ''}. Your list now:"
        lines = [lead, *(fact_line(turn.catalog, c, turn.done_set) for i in ids if (c := turn.catalog.get(i)))]
        updated = context.model_copy(deep=True)
        updated.courses, updated.focus = ids, [new]
        return Reply("pick_course", "\n".join(lines), ids, updated)
    if easier and course is not None:
        near_level = [
            c for c in select(session, turn, asked.model_copy(update={"direction": None, "order": "enrollment"}))
            if abs(c.number // 100 - course.number // 100) <= 1 and c.department in (course.department, "CS", "ECE")
        ]
        if near_level:
            near_level.sort(key=lambda c: c.department != course.department)
            ids = [near_level[0].course_id if item == gone[0] else item for item in context.courses]
            lines = [f"Swapped **{gone[0]}** for **{near_level[0].course_id}**, which grades higher. Your list now:"]
            lines += [fact_line(turn.catalog, c, turn.done_set) for i in ids if (c := turn.catalog.get(i))]
            updated = context.model_copy(update={"courses": ids, "focus": [near_level[0].course_id]})
            return Reply("pick_course", "\n".join(lines), ids, updated)
    return None


def reasons_for(turn: Turn, course: CourseFacts) -> list[str]:
    """Why this course is on the list, from the filters that were used."""
    reasons = []
    selection = turn.context.selection or Selection()
    for topic in selection.topics:
        if topic_score(course, topic) > 0:
            reasons.append(f"its catalog text mentions {topic_label(topic)}")
    if (goal := goal_by_key(selection.goal)) and course.course_id in goal.core:
        reasons.insert(0, f"it fits {goal.label}")
    elif selection.direction and selection.direction in course.tags:
        reasons.append(f"it fits {topic_label(selection.direction)}")
    if selection.level and course.number // 100 == selection.level:
        reasons.append(f"it is {selection.level}00-level")
    if turn.done and turn.catalog.is_open(course, turn.done_set):
        reasons.append("you have its prerequisites")
    if course.gpa is not None and course.gpa >= 3.5:
        reasons.append(f"its average GPA is good ({gpa(course)})")
    return reasons


def _by_topic(turn: Turn) -> list[str]:
    """"The ML one" inside the courses on screen."""
    shown = [course for item in turn.context.courses if (course := turn.catalog.get(item))]
    return [
        item.course_id
        for item in shown
        if any(topic_score(item, topic) > 0 for topic in turn.topics)
        or find_direction(turn.text) in item.tags
    ][:3]


def _refill(session: Session, turn: Turn, selection: Selection, keep: list[str], lead: str) -> Reply:
    found = select(session, turn, selection)
    kept = [course for item in keep if item not in turn.done_set and (course := turn.catalog.get(item))]
    fresh = [item for item in found if item.course_id not in keep]
    merged = [*kept, *fresh[: max(0, selection.limit - len(kept))]]
    added = [item.course_id for item in merged if item.course_id not in keep]
    if added:
        lead += f" Added {bold(added)} instead."
    return show(turn, selection.model_copy(update={"limit": max(1, len(merged))}), merged, f"{lead} Your list now:")


def _bounded(ids: list[str]) -> list[str]:
    return list(dict.fromkeys(ids))[-60:]


# --- picking within the list ----------------------------------------------


_ONLY_NUMBERS = re.compile(r"\b(?:above|over|below|under|at least)\s+[2-4](?:\.\d)?\b", re.IGNORECASE)


def rank_shown(turn: Turn, shown: list[CourseFacts], only_needs: bool = False, order: str = "") -> Reply | None:
    """Answer about the courses on screen. ``order`` is "high" or "low" when
    the caller already knows the question is about grades."""
    catalog = turn.catalog
    if not order and not (turn.points_back or len(turn.named) >= 2 or turn.has("the (?:easiest|hardest|best)")):
        return None
    if not order and turn.has(_ELSE + "|something") or _ONLY_NUMBERS.search(turn.text):
        return None
    ids = [item.course_id for item in shown]

    if only_needs:
        have = catalog.expand(turn.named)
        fits = [item for item in shown if catalog.is_open(item, have)]
        lead = (
            f"Yes: {bold(i.course_id for i in fits)}." if fits
            else f"No, none of them can be taken with only {turn.named[0]}. What each one needs:"
        )
        return _picked(turn, lead, fits or shown, shown)
    if turn.has("eligible|can i take|ready for|qualify"):
        if not turn.done:
            return None
        fits = [item for item in shown if catalog.is_open(item, turn.done_set)]
        blocked = [item for item in shown if item not in fits]
        if not blocked:
            lead = f"Yes, you have the listed prerequisites for {'both' if len(shown) == 2 else 'all of them'}."
        elif fits:
            lead = f"Only {bold(i.course_id for i in fits)}. You're missing something for {bold(i.course_id for i in blocked)}."
        else:
            lead = "Not yet: each one still needs something."
        return _picked(turn, lead, [*fits, *blocked], shown, fits)
    if turn.has("graduate|grad|500[- ]level"):
        fits = [item for item in shown if item.number >= _GRADUATE_LEVEL]
        both = [item for item in shown if item not in fits and item.gives_graduate_credit]
        parts = [f"{bold(i.course_id for i in fits)} {'is' if len(fits) == 1 else 'are'} 500-level." if fits else "None of them is 500-level."]
        if both:
            parts.append(f"{bold(i.course_id for i in both)} also list graduate credit.")
        return _picked(turn, " ".join(parts), fits or both or shown, shown, fits)
    if turn.has("(?:easiest|fewest|simplest|least|lightest) prerequisites?"):
        ranked = sorted(shown, key=lambda item: len(item.clauses))
        return _picked(turn, f"**{ranked[0].course_id}** asks for the least.", ranked, shown, ranked[:1])

    graded = [item for item in shown if item.gpa is not None]
    if turn.has("biggest|largest|most (?:popular|students)|bigger|smallest|smaller"):
        small = turn.has("smallest|smaller")
        ranked = sorted(shown, key=lambda item: item.students, reverse=not small)
        top = ranked[0]
        lines = [f"**{top.course_id}** is the {'smallest' if small else 'biggest'}, by graded students since 2021:"]
        if small and any(i.students for i in ranked):
            ranked.sort(key=lambda item: item.students or 10**6)
            top = ranked[0]
        known = [i for i in ranked if i.students]
        if not known:
            return _chosen(turn, "I can't rank them: none of them has published enrollment numbers.", ids, [])
        if len(known) == 1 and len(ranked) > 1:
            lines = [f"I can't rank them: only **{known[0].course_id}** has published numbers ({known[0].students:,} graded students since 2021). Small sections are withheld."]
            top = known[0]
        else:
            lines[0] = f"**{top.course_id}** is the {'smallest' if small else 'biggest'}, by graded students since 2021:"
            lines += [f"- **{i.course_id}**: {i.students:,} in total{_latest(i)}" if i.students else f"- **{i.course_id}**: no published numbers" for i in ranked]
        return _chosen(turn, "\n".join(lines), ids, [top.course_id])
    high = turn.has(
        r"eas(?:y|ier|iest)|(?:best|highest|high|higher|better) (?:average )?gpas?|least (?:hard|difficult)|gentler|safest"
    )
    low = turn.has("hard(?:er|est)?|tough(?:er|est)?|worse|worst|(?:lowest|lower) (?:average )?gpas?|heaviest|most difficult")
    if order and not (high or low):
        high, low = order == "high", order == "low"
    if not graded or not (high or low):
        return None
    ranked = sorted(graded, key=lambda item: item.gpa or 0, reverse=bool(high))
    top = ranked[0]
    word = "highest" if high else "lowest"
    if len(ranked) == 2:
        word = "higher" if high else "lower"
    close = len(ranked) > 1 and abs((top.gpa or 0) - (ranked[1].gpa or 0)) < 0.1
    verdict = "easiest" if high else "hardest"
    if len(ranked) == 2:
        verdict = "easier" if high else "harder"
    if turn.has("gpas?|grades?"):
        lead = f"**{top.course_id}** has the {word} average GPA ({gpa(top)})"
    else:
        lead = f"By grades, **{top.course_id}** looks {verdict if len(ranked) == 2 else 'the ' + verdict}: it has the {word} average GPA ({gpa(top)})"
    if close and len(ranked) == 2 and not turn.has("gpas?|grades?"):
        lead = f"About the same by grades: **{ranked[0].course_id}** averages {gpa(ranked[0])} and **{ranked[1].course_id}** {gpa(ranked[1])}."
        close = False
        lead = lead[:-1]
    lead += f", but {ranked[1].course_id} is almost the same ({gpa(ranked[1])})." if close else "."
    lines = [lead, *(f"- **{i.course_id}: {i.title}** — {gpa(i)} ({i.students:,} students)" for i in ranked)]
    missing = [item.course_id for item in shown if item.gpa is None]
    if missing:
        lines.append(f"No grades are published for {listing(missing)}.")
    if top.students < MIN_STUDENTS_FOR_ORDER:
        lines.append(f"{top.course_id} has only {top.students} graded students, so its average says little.")
    lines.append(f"\n{GPA_NOTE} It also depends on the instructor and who takes the class.")
    return _chosen(turn, "\n".join(lines), ids, [top.course_id])


def _latest(course: CourseFacts) -> str:
    regular = course.regular_terms
    return f", {regular[-1].students:,} in {term_name(regular[-1].term)}" if regular else ""


def _picked(
    turn: Turn, lead: str, lines: list[CourseFacts], shown: list[CourseFacts], focus: list[CourseFacts] | None = None
) -> Reply:
    text = "\n".join([lead, *(fact_line(turn.catalog, item, turn.done_set) for item in lines)])
    return _chosen(turn, text, [i.course_id for i in shown], [i.course_id for i in focus or []][:1])


def _chosen(turn: Turn, text: str, ids: list[str], focus: list[str]) -> Reply:
    """Keep the list, so a later "and the others?" still works."""
    context = turn.context.model_copy(deep=True)
    if not set(ids) <= set(context.courses):
        context = ConversationContext(courses=ids)
    if len(ids) == 2 and len(context.courses) > 2 and focus:
        focus = [*focus, *(i for i in ids if i not in focus)][:2]  # "both" is these two
    context.focus = focus
    return Reply("pick_course", text, ids, context)
