"""Which courses a question is about: named, "the ML one", "the second", "it"."""

from __future__ import annotations

import re

from app.services.advisor.catalog import CourseFacts
from app.services.advisor.language import Turn
from app.services.advisor.topics import find_topics, topic_label, topic_score
from app.services.tools.directions import find_direction

_THE_X_ONE = re.compile(r"\b(?:the|that|this|a)\s+((?:[\w-]+\s+){1,4}?)(?:ones?|class(?:es)?|courses?)\b", re.IGNORECASE)


def described(turn: Turn) -> list[str]:
    """"The ML one": on screen if possible, else the main course of that name."""
    match = _THE_X_ONE.search(turn.text)
    if match is None:
        return []
    topics, direction = find_topics(match.group(1)), find_direction(match.group(1))
    if not topics and direction is None:
        return []
    shown = [c for item in turn.context.courses if (c := turn.catalog.get(item))]
    scored = [(sum(topic_score(c, t) for t in topics) + (0.1 if direction in c.tags else 0), c) for c in shown]
    best = max((score for score, _ in scored), default=0)
    if best > 0:
        return [c.course_id for score, c in scored if score == best][:2]
    return [c.course_id for c in flagship(turn, topics[0])[:1]] if topics else []


def flagship(turn: Turn, topic: str) -> list[CourseFacts]:
    """Undergraduate courses with the topic in the title; an exact title first."""
    label = topic_label(topic).lower()
    found = [
        c for c in turn.catalog.courses.values()
        if c.is_ordinary and c.number < 500 and topic_score(c, topic) >= 3
    ]
    return turn.catalog.merge_cross_listed(sorted(found, key=lambda c: (c.title.lower() != label, -c.students)))


def ids_of(turn: Turn, limit: int = 4) -> list[str]:
    """Every course the question is about, the most explicit reference first."""
    if turn.named:
        return turn.named[:limit]
    if len(turn.context.courses) > 1 and (
        turn.has(r"(?:which|any|what)\b[^.?]*\b(?:can|could) (?:i|we) (?:\w+ )?(?:take|do|start)(?! (?:it|that|this)\b)")
        or turn.has(r"(?:first|one|ones|which|any)\b[^.?]*\b(?:i|we) (?:can|could) (?:\w+ )?(?:take|do|start)(?! (?:it|that|this)\b)")
    ):
        return turn.context.courses[:max(limit, 6)]
    if picked := turn.ordinal or described(turn):
        return picked[:limit]
    if len(turn.context.focus) == 2 and turn.has(r"both|(?:these|those|the) 2|them|together"):
        return turn.context.focus
    many = turn.has(r"those|these|them|they|both|either|all|each|any|which|2|3")
    context = turn.context
    if many and len(context.courses) > 1:
        return context.courses[:limit]
    if context.focus:
        return context.focus[:1]
    if len(context.courses) == 1:
        return context.courses
    # Cross-listed twins are one course.
    if context.courses and len(set(context.courses) - turn.catalog.expand(context.courses[:1])) == 0:
        return context.courses[:1]
    if context.courses and context.kind == "courses":
        return context.courses[:limit]
    return turn.just_taken[-1:]


def courses_of(turn: Turn, limit: int = 4) -> list[CourseFacts]:
    return [c for item in ids_of(turn, limit) if (c := turn.catalog.get(item))]


def main_course(turn: Turn) -> CourseFacts | None:
    found = courses_of(turn)
    if found:
        return found[0]
    shown = [c for item in turn.context.courses if (c := turn.catalog.get(item))]
    return shown[0] if shown else None


def options_of(turn: Turn) -> list[CourseFacts]:
    """The alternatives in "A or B", "it or C", "which of them"."""
    ids = turn.named or turn.ordinal or described(turn)
    if not ids and turn.context.focus and len(turn.context.courses) > 2 and turn.has("(?:is|was|are) (?:it|that one|this one|that|this)"):
        # "Is that one worse?": the course in focus against the student's last one.
        own = [i for i in [*turn.mentioned[::-1], *turn.done[::-1]] if i not in turn.context.focus and turn.catalog.get(i)][:1]
        ids = [*own, turn.context.focus[0]] if own else []
    if len(ids) >= 2:
        chosen = ids
    elif len(ids) == 1:
        other = [i for i in [*turn.context.focus, *turn.context.courses] if i not in turn.catalog.expand(ids)][:1]
        chosen = [*other, *ids]
    else:
        chosen = turn.context.courses or turn.context.focus
    return [c for item in chosen if (c := turn.catalog.get(item))][:8]
