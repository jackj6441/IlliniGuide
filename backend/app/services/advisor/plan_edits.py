"""Change the plan on screen: add, drop, swap, move, reorder.

A message such as "drop 391 if it's in there and add databases" becomes a
list of operations. Each one is applied to the semesters on screen, and the
reply says what happened, including what could not be done and why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.services.advisor import plans
from app.services.advisor.context import PlanOptions, Selection
from app.services.advisor.language import Turn, read_limits
from app.services.advisor.phrases import Reply, bold, listing, requirements
from app.services.advisor.planning import courses_needed, first_conflict, in_semesters
from app.services.advisor.targets import flagship
from app.services.advisor.topics import find_topics, topic_score
from app.services.rag.normalize import extract_course_ids

_DROP = re.compile(r"\b(?:drop|remove|cut|delete|get rid of|leave out|without|skip|(?:do not|don't|dont) (?:want|like|need)|hate|take (?=.*\bout\b)|forget|no)\b", re.I)
_ADD = re.compile(r"\b(?:add|include|put (?:in\b|\w+ (?:\d+ )?in\b)|fit|squeeze|want|also take|throw in|give me|with)\b", re.I)
_MOVE = re.compile(r"\b(?:move|push|shift|put|switch|earl(?:y|ier|iest)|later|sooner|delay|postpone)\b", re.I)
_SWAP = re.compile(r"\b(?:swap|replace|switch|trade|exchange)\b", re.I)
_TWO_TERMS = re.compile(r"\b(?:semesters?|sems?|terms?) ([1-6]) (?:and|with|&) (?:(?:semester|sem|term) )?([1-6])\b", re.I)
_NAMED_TERMS = re.compile(r"\b(first|second|third|fourth|last)\b", re.I)
_PLACE = re.compile(
    r"\b(?:semester|term|sem) ([1-6])\b|\b(first|second|third|fourth|last|next) (?:semester|term|sem)\b", re.I
)
_EARLY = re.compile(r"\b(?:as (?:early|soon) as|earliest|earlier|sooner|early|right away|asap)\b", re.I)
_LATE = re.compile(r"\b(?:later|as late as|delay|postpone|push (?:it )?back|back a)\b", re.I)
_WORDS = {"first": 0, "next": 0, "second": 1, "third": 2, "fourth": 3}
_SPLIT = re.compile(r"\s*(?:[,;.!?]|\b(?:and then|and|then|but|also)\b)\s*", re.I)
_MOST = 5


@dataclass
class _Edit:
    drop: list[str] = field(default_factory=list)
    add: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def edit(session: Session, turn: Turn) -> Reply | None:
    """Apply what the message asks. None when it asks for something else."""
    context = turn.context
    old = [list(term) for term in context.plan]
    if not old:
        return None
    if pair := _semesters_to_swap(turn, len(old)):
        return _swap_semesters(turn, old, *pair)
    if reply := _move(turn, old):
        return reply
    wish = _read(turn, [i for term in old for i in term])
    if not wish.add and turn.named and _DROP.search(turn.text):
        held = turn.catalog.expand(i for term in old for i in term)
        if not wish.drop and not set(turn.named) & held:
            return _say(turn, [f"{bold(turn.named)} {'is' if len(turn.named) == 1 else 'are'}n't in the plan, so there is nothing to take out. The plan has {bold(i for term in old for i in term)}."])
    if not wish.drop and not wish.add:
        return _say(turn, wish.notes) if wish.notes else None
    return _rebuild(session, turn, old, wish)


# --- reading the message ---------------------------------------------------


def _read(turn: Turn, planned: list[str]) -> _Edit:
    wish = _Edit()
    if re.search(r"\b(?:theory|theoretical|proofs?|mathy|abstract)\b", turn.text, re.I) and (_DROP.search(turn.text) or _SWAP.search(turn.text)):
        wish.drop = [i for i in planned if (c := turn.catalog.get(i)) and (topic_score(c, "theory") >= 1 or "theory" in c.tags)]
        if not wish.drop:
            wish.notes.append("None of the planned courses is mainly theory, going by the catalog text.")
        turn.context = turn.context.model_copy(deep=True)
        if turn.context.selection:
            turn.context.selection.excluded = [*turn.context.selection.excluded, *(c.course_id for c in turn.catalog.courses.values() if "theory" in c.tags)][-60:]
        return wish
    verb = ""
    replacing = False
    for part in _SPLIT.split(turn.text):
        halves = re.split(r"\b(?:for|with|by|instead of)\b", part, maxsplit=1) if _SWAP.search(part) else [part]
        if len(halves) == 2:
            first, second = (halves[1], halves[0]) if re.search(r"\binstead of\b", part, re.I) else halves
            gone, new = _meant(turn, first, planned), _meant(turn, second, [])
            wish.drop += gone
            wish.add += [i for i in new if i not in gone]
            replacing = True
            continue
        if _DROP.search(part) or _SWAP.search(part):
            verb = "drop"
        elif _ADD.search(part):
            verb = "add"
        ids = _meant(turn, part, planned if verb == "drop" else [])
        if verb == "drop":
            wish.drop += ids
        elif verb == "add":
            wish.add += ids
    names = turn.catalog.expand(planned)
    missing = [i for i in wish.drop if i not in names]
    if missing and not replacing:
        wish.notes.append(f"{bold(missing)} {'was' if len(missing) == 1 else 'were'}n't in the plan.")
    wish.drop = [i for i in dict.fromkeys(wish.drop) if i in names]
    there = [i for i in wish.add if i in names and i not in wish.drop]
    for item in dict.fromkeys(there):
        number = next(n for n, term in enumerate(turn.context.plan, 1) if turn.catalog.expand(term) & {item})
        wish.notes.append(f"**{item}** is already in semester {number}.")
    done = [i for i in wish.add if i in turn.done_set]
    if done:
        wish.notes.append(f"You've already completed {bold(dict.fromkeys(done))}.")
    wish.add = [i for i in dict.fromkeys(wish.add) if i not in names and i not in turn.done_set]
    return wish


def _meant(turn: Turn, part: str, planned: list[str]) -> list[str]:
    """Courses in one clause: by number, position, subject or "it"."""
    if ids := extract_course_ids(part):
        return ids
    if turn.ordinal and re.search(r"\b(?:first|second|third|fourth|last|\w+est|1st|2nd|3rd|4th)\b", part, re.I):
        return turn.ordinal
    topics = find_topics(part)
    if topics:
        shown = [c for i in (planned or turn.context.courses) if (c := turn.catalog.get(i))]
        best = max(((topic_score(c, topics[0]), c.course_id) for c in shown), default=(0, ""))
        if planned:
            return [best[1]] if best[0] > 0 else []
        if best[0] >= 3:
            return [best[1]]  # "put in databases", and CS 411 is there already
        return [c.course_id for c in flagship(turn, topics[0])[:1]]
    if re.search(r"\b(?:it|that|this|that one|this one)\b", part, re.I) and turn.context.focus:
        return turn.context.focus[:1]
    return []


# --- operations ------------------------------------------------------------


def _say(turn: Turn, lines: list[str]) -> Reply:
    return Reply("plan", "\n".join(lines), turn.context.courses, turn.context)


def _settings(turn: Turn) -> tuple[Selection, PlanOptions]:
    context = turn.context
    return (context.selection or Selection()).model_copy(deep=True), (context.options or PlanOptions()).model_copy()


def _show(turn: Turn, terms: list[list[str]], lead: str, focus: list[str] | None = None, gone: list[str] | None = None) -> Reply:
    selection, options = _settings(turn)
    selection.excluded = list(dict.fromkeys([*selection.excluded, *(gone or [])]))[-60:]
    terms = [term for term in terms if term][:6]
    options.terms = len(terms)
    reply = plans.render(turn, terms, selection, options, lead)
    reply.context.focus = (focus or [])[:4]
    return reply


def _rebuild(session: Session | None, turn: Turn, old: list[list[str]], wish: _Edit) -> Reply | None:
    catalog = turn.catalog
    selection, options = _settings(turn)
    gone = catalog.expand(wish.drop)
    terms = [[i for i in term if i not in gone] for term in old]
    notes = list(wish.notes)
    also: list[str] = []
    while conflict := first_conflict(catalog, terms, turn.done_set):
        # Something in the plan needed the dropped course.
        also.append(conflict[0])
        terms = [[i for i in term if i != conflict[0]] for term in terms]
    if also:
        notes.append(f"{bold(also)} had to go too, because {'it needs' if len(also) == 1 else 'they need'} {listing(wish.drop, 'or')}.")
    added: list[str] = []
    fresh: list[str] = []
    for item in wish.add:
        if catalog.get(item) is None and item.split()[0] in ("ECE", "CS"):
            notes.append(f"I can't find **{item}** in the catalog, so I left it out.")
            continue
        before = [i for term in terms for i in term]
        needed = courses_needed(catalog, item, turn.done_set | catalog.expand(before), plans.subject_of(turn)) or {item}
        trial = _insert(turn, terms, needed, options)
        if trial is None:
            notes.append(f"**{item}** doesn't fit in six semesters: it first needs {listing(sorted(needed - {item}))}.")
            continue
        terms = trial
        fresh.append(item)
        if extra := sorted(needed - {item}):
            notes.append(f"**{item}** needs {listing(extra)} first, so I added {'it' if len(extra) == 1 else 'them'} as well.")
    if wish.drop and not wish.add and session is not None:
        wanted = selection.model_copy(deep=True)
        wanted, _ = read_limits(turn, wanted)
        easier = turn.has("easier|lighter|easy")
        wanted.excluded = list(dict.fromkeys([*selection.excluded, *wish.drop, *also]))[-60:]
        wanted.open_only = False
        if easier:
            wanted.order = "gpa_high"
        for item in plans.wanted_courses(session, turn, wanted, plans.subject_of(turn)):
            if len(added) == len(wish.drop) or item in catalog.expand(i for t in terms for i in t):
                continue
            course = catalog.get(item)
            if easier and course and (course.gpa or 0) < min(((c.gpa or 0) for i in wish.drop if (c := catalog.get(i))), default=0):
                continue
            slot = _slot(turn, terms, item, options, new_term=False)
            if slot is not None:
                terms[slot].append(item)
                added.append(item)
        if added:
            notes.append(f"I put {bold(added)} in {'its' if len(wish.drop) == 1 else 'their'} place.")
    changes = []
    if wish.drop:
        changes.append(f"without {bold(wish.drop)}")
    if fresh:
        changes.append(f"with {bold(fresh)}")
    if not changes or not any(terms):
        return _say(turn, [*notes, "I left the plan as it was."])
    lead = f"{listing(changes)[0].upper()}{listing(changes)[1:]}, the plan becomes:"
    if notes:
        lead = f"{lead}\n{' '.join(notes)}"
    return _show(turn, terms, lead, fresh or added, [*wish.drop, *also])


def _slot(turn: Turn, terms: list[list[str]], item: str, options: PlanOptions, new_term: bool = True, start: int = 0) -> int | None:
    """The first semester where the course fits without breaking anything."""
    crowded = None
    for number in range(start, min(len(terms) + int(new_term), 6)):
        trial = [list(term) for term in terms] + ([[]] if number == len(terms) else [])
        trial[number].append(item)
        if first_conflict(turn.catalog, trial, turn.done_set):
            continue
        if len(trial[number]) <= max(options.per_term, 1):
            return number
        if crowded is None and len(trial[number]) <= _MOST:
            crowded = number
    return crowded


def _insert(turn: Turn, terms: list[list[str]], needed: set[str], options: PlanOptions) -> list[list[str]] | None:
    result = [list(term) for term in terms]
    for wave in in_semesters(turn.catalog, needed, turn.done_set | turn.catalog.expand(i for t in terms for i in t)):
        for item in wave:
            slot = _slot(turn, result, item, options)
            if slot is None:
                return None
            if slot == len(result):
                result.append([])
            result[slot].append(item)
    return result


def _semesters_to_swap(turn: Turn, count: int) -> tuple[int, int] | None:
    if not turn.has("swap|switch|flip|reverse|exchange|trade"):
        return None
    if match := _TWO_TERMS.search(turn.text):
        pair = int(match.group(1)) - 1, int(match.group(2)) - 1
    elif turn.has("semesters?|terms?") and len(words := _NAMED_TERMS.findall(turn.text)) == 2:
        pair = tuple(count - 1 if w.lower() == "last" else _WORDS[w.lower()] for w in words)  # type: ignore[assignment]
    elif turn.has("the (?:2 )?(?:semesters|terms)") and count == 2 and not turn.named:
        pair = 0, 1
    else:
        return None
    return (min(pair), max(pair)) if max(pair) < count and pair[0] != pair[1] else None


def _swap_semesters(turn: Turn, old: list[list[str]], first: int, second: int) -> Reply:
    terms = [list(term) for term in old]
    terms[first], terms[second] = terms[second], terms[first]
    conflict = first_conflict(turn.catalog, terms, turn.done_set)
    if conflict is None:
        return _show(turn, terms, f"Done, semesters {first + 1} and {second + 1} are swapped:")
    blocked, needs = conflict
    lead = f"A full swap doesn't work: **{blocked}** needs {requirements(needs)} in an earlier semester."
    terms = [list(term) for term in old]
    moved = []
    for item in old[second]:
        trial = [[i for i in term if i != item] for term in terms]
        trial[first].append(item)
        if first_conflict(turn.catalog, trial, turn.done_set) is None:
            terms, moved = trial, [*moved, item]
    if not moved:
        return _say(turn, [lead, "Nothing from the later semester can move forward, so I left the plan as it was."])
    return _show(turn, terms, f"{lead} What can move up is {bold(moved)}, so I did that:", moved)


def _move(turn: Turn, old: list[list[str]]) -> Reply | None:
    text = turn.text
    place = _PLACE.search(text)
    if place is None and (season := re.search(r"\bto (?:the |next )?(spring|fall)\b", text, re.I)) and _MOVE.search(text) and len(turn.named) == 1:
        # Plans have no calendar. The conversation says which season starts it.
        said = " ".join([*turn.history, text])
        first = "fall" if re.search(r"\bnext year\b|\bfall\b", said, re.I) else "spring"
        rest = [[i for i in term if i not in turn.catalog.expand(turn.named)] for term in old]
        slot = 0 if season.group(1).lower() == first else 1
        for other in rest[slot] if slot < len(rest) and any(not term for term in rest) else ():
            # Its own semester would be left empty: trade places with a course there.
            traded = [[i for i in term if i != other] or [other] for term in rest]
            traded[slot] = [*(i for i in rest[slot] if i != other), turn.named[0]]
            if first_conflict(turn.catalog, traded, turn.done_set) is None:
                return _show(turn, traded, f"Counting semester 1 as {first}, **{turn.named[0]}** and **{other}** trade places:", [turn.named[0]])
        reply = _put(turn, old, rest, turn.named[0], slot)
        if reply and reply.context.plan != turn.context.plan:
            reply.text = f"Counting semester 1 as {first}. {reply.text}"
        return reply
    early, late = _EARLY.search(text), _LATE.search(text)
    if not (_MOVE.search(text) and (place or early or late)):
        return None
    planned = [i for term in old for i in term]
    target_text = _PLACE.sub(" ", text)
    spoken = re.sub(r"\bas (?:early|late|soon) as possible\b", " ", target_text)
    picked = extract_course_ids(spoken) or _meant(turn, spoken, planned)
    if len(picked) != 1:
        return None
    item = picked[0]
    if item in turn.done_set:
        return _say(turn, [f"You've already completed **{item}**, so it doesn't need a place in the plan."])
    now = next((n for n, term in enumerate(old) if turn.catalog.expand(term) & {item}), None)
    rest = [[i for i in term if i not in turn.catalog.expand([item])] for term in old]
    if place and now is None:  # "put 411 back, in the last semester"
        word = (place.group(2) or "").lower()
        slot = int(place.group(1)) - 1 if place.group(1) else len(old) - 1 if word == "last" else _WORDS[word]
        direct = _put(turn, old, old, item, slot)
        if direct and item in direct.context.courses:
            return direct
        reply = _rebuild(None, turn, old, _Edit(add=[item]))
        if reply is None or not reply.context.plan:
            return reply
        old = [list(t) for t in reply.context.plan]
        rest = [[i for i in term if i not in turn.catalog.expand([item])] for term in old]
        word = (place.group(2) or "").lower()
        slot = int(place.group(1)) - 1 if place.group(1) else len(old) - 1 if word == "last" else _WORDS[word]
        return _put(turn, old, rest, item, slot) or reply
    if place:
        word = (place.group(2) or "").lower()
        slot = int(place.group(1)) - 1 if place.group(1) else len(old) - 1 if word == "last" else _WORDS[word]
        if slot == now:
            return _say(turn, [f"**{item}** is already in semester {slot + 1}, so nothing changes."])
        return _put(turn, old, rest, item, slot)
    if now is None and not place:
        return _rebuild(None, turn, old, _Edit(add=[item], notes=[f"**{item}** wasn't in the plan yet."]))
    if late and not early and turn.named and old and turn.named[0] in old[-1] and turn.has("(?:as )?late(?: as possible|st)?"):
        return _say(turn, [f"**{turn.named[0]}** is already in the last semester. To move it further I'd need to add a semester: say “make it {len(old) + 1} semesters”, or “drop {turn.named[0]}” if your degree doesn't require it."])
    if late and not early:
        return _put(turn, old, rest, item, now + 1)
    return _pull_forward(turn, old, item, now)


def _put(turn: Turn, old: list[list[str]], rest: list[list[str]], item: str, slot: int) -> Reply | None:
    if not 0 <= slot <= min(len(old), 5):
        return _say(turn, [f"The plan has {len(old)} semesters, so I can't use semester {slot + 1}."])
    terms = [list(term) for term in rest] + ([[]] if slot == len(old) else [])
    terms[slot].append(item)
    conflict = first_conflict(turn.catalog, terms, turn.done_set)
    if conflict is None:
        number = len([t for t in terms[: slot + 1] if t])
        most = _settings(turn)[1].per_term
        size = len([i for i in terms[slot] if turn.catalog.get(i)])
        over = f" That makes {size} courses there, more than the {most} per semester in this plan." if size > most else ""
        return _show(turn, terms, f"Done, **{item}** is in semester {number}.{over}", [item])
    blocked, needs = conflict
    return _say(turn, [f"That doesn't work in semester {slot + 1}: **{blocked}** needs {requirements(needs)} in an earlier semester. I left the plan as it was."])


def _pull_forward(turn: Turn, old: list[list[str]], item: str, now: int) -> Reply:
    """Put a course and what it needs into the earliest semesters."""
    catalog = turn.catalog
    needed = courses_needed(catalog, item, turn.done_set, plans.subject_of(turn))
    # Keep the options the plan already uses, such as the same math course.
    planned = [i for term in old for i in term]
    way = in_semesters(catalog, needed, turn.done_set)
    reason = f"**{item}** needs {requirements(catalog.unmet(catalog.courses[item], turn.done_set))} first" if len(way) > 1 and item in catalog.courses else ""
    if len(way) - 1 >= now:
        return _say(turn, [f"**{item}** is already as early as it can be, in semester {now + 1}{f': {reason}' if reason else ''}. I left the plan as it was."])
    _, options = _settings(turn)
    terms = [list(term) for term in way]
    for other in planned:
        if other in catalog.expand(i for t in terms for i in t):
            continue
        slot = _slot(turn, terms, other, options)
        if slot is None:
            continue
        if slot == len(terms):
            terms.append([])
        terms[slot].append(other)
    lead = f"**{item}** can move up to semester {len(way)}{f'. {reason}, so those come before it' if reason else ''}:"
    return _show(turn, terms, lead, [item])

