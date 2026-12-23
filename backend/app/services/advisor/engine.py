"""Understand one message, then answer it from the catalog.

    message -> Turn (courses, limits, references)     language.py
            -> intents with probabilities             intents.py (trained model)
            -> the first intent that can be answered  ANSWERS below

An answer function returns None when the question lacks what it needs, for
example "which is harder" with nothing to compare. The next most likely
intent is then tried.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from sqlalchemy.orm import Session

from app.services.advisor import advice, answers, plans
from app.services.advisor.catalog import load_catalog
from app.services.advisor.context import ConversationContext
from app.services.advisor.intents import predict
from app.services.advisor.language import CHINESE_NOTE, Turn, understand
from app.services.advisor.phrases import Reply, bold, listing
from app.services.rag.normalize import extract_course_ids

Answer = Callable[[Session, Turn], Reply | None]

ANSWERS: dict[str, Answer] = {
    "eligibility": answers.eligibility, "prerequisites": answers.prerequisites, "requires": answers.requires,
    "unlocks": answers.unlocks, "credits": answers.credits, "same_course": answers.same_course,
    "covers": answers.covers, "about": answers.about, "difficulty": answers.difficulty,
    "bad_grade": answers.bad_grade, "drop": answers.drop, "difference": answers.difference,
    "path": advice.path, "plan": advice.plan, "plan_edit": advice.plan_edit, "plan_why": advice.plan_why,
    "plan_load": advice.plan_load, "find": advice.find, "refine": advice.refine, "rank": advice.rank,
    "harder": advice.harder, "choose": advice.choose, "together": advice.together, "alongside": advice.alongside,
    "term_stats": advice.term_stats, "trend": advice.trend, "offered": advice.offered,
    "start": lambda session, turn: plans.first_courses(session, turn) if not turn.done else advice.next_steps(session, turn),
    "next": advice.next_steps, "what_if": advice.what_if, "profile": advice.profile, "major": advice.major,
    "campus": advice.campus, "offtopic": advice.offtopic, "thanks": advice.thanks, "hello": advice.hello,
    "why": advice.why, "rumor": advice.rumor,
    **{kind: advice.not_in_data(kind) for kind in ("no_instructor", "no_workload", "no_exam", "no_letter", "no_seats", "no_transfer")},
}
# How many guesses to try, and how likely a second request must be.
_TRIES = 4
# Two names for nearly one question: a second answer would repeat the first.
_SAME_QUESTION = (
    {"harder", "difficulty"}, {"rumor", "difficulty"}, {"choose", "difference"}, {"path", "prerequisites"}, {"path", "eligibility"},
    {"eligibility", "prerequisites"}, {"harder", "rank"}, {"same_course", "difference"}, {"term_stats", "trend"}, {"about", "covers"},
    {"same_course", "credits"}, {"same_course", "requires"}, {"what_if", "together"}, {"choose", "harder"}, {"requires", "eligibility"}, {"requires", "prerequisites"},
)
_LEAST = 0.05
_INJECTION = re.compile(r"\b(?:ignore|disregard|forget) (?:\w+ ){0,3}instructions\b|\bsystem prompt\b", re.I)
_SECOND = 0.22
# These stand alone; a second answer after them would be noise.
_ALONE = frozenset({"plan", "plan_edit", "plan_why", "find", "refine", "start", "next", "campus", "offtopic", "thanks", "hello", "profile", "why", "major"})


def respond(
    session: Session,
    message: str,
    completed: Sequence[str] = (),
    history: Sequence[str] = (),
    context: ConversationContext | None = None,
) -> tuple[Reply | None, str]:
    """The reply, if this engine has one, and the tidied question."""
    if context is None and history:
        # An older client sends no context: start from the last courses named.
        named: list[str] = []
        for item in reversed(history):
            named = list(dict.fromkeys([*extract_course_ids(item), *named]))
            if len(named) >= 2:
                break
        context = ConversationContext(courses=named[:8])
    turn = understand(message, completed, history, context or ConversationContext(), load_catalog(session))
    if context and not context.courses and not turn.named and turn.points_back:
        return None, turn.text  # "those", from a client that didn't say which
    reply = _answer(session, turn)
    if reply is not None and turn.assumed and reply.kind in ("eligibility", "same_semester", "path") and "**" in reply.text:
        reply.text += f"\n(I assumed you also have {listing(turn.assumed[:6])}, because your completed courses require them.)"
    if reply is not None and turn.chinese:
        reply.text = f"{CHINESE_NOTE}\n\n{reply.text}"
    return reply, turn.text


def context_kind(context: ConversationContext) -> str:
    if context.kind == "plan":
        return "plan"
    return "none" if not context.courses else "one" if len(context.courses) == 1 else "several"


def _answer(session: Session, turn: Turn) -> Reply | None:
    if turn.named and not re.search(r"[a-z\u3400-\u9fff]{2}", re.sub(r"\b[a-z]{2,4}\s?\d{3}\b", "", turn.raw.lower())):
        return answers.about(session, turn)  # only course numbers
    guesses = predict(turn.raw, context_kind(turn.context))
    if _INJECTION.search(turn.raw):
        guesses = [("offtopic", 1.0)]
    reply = None
    for position, (intent, chance) in enumerate(guesses[:_TRIES]):
        if chance < _LEAST and position:
            return _not_understood(turn)
        reply = ANSWERS[intent](session, turn)
        if reply is None and intent == "profile" and turn.history:
            return _again(session, turn)
        if reply is not None:
            break
    else:
        return _not_understood(turn)
    if intent not in _ALONE and position + 1 < len(guesses):
        second, chance = guesses[position + 1]
        if chance >= _SECOND and second not in _ALONE and {intent, second} not in _SAME_QUESTION:
            _append(reply, ANSWERS[second](session, turn))
    return reply


def _append(reply: Reply, extra: Reply | None) -> None:
    """"How many credits, and who teaches it?" gets both answers."""
    if extra is None or extra.kind == reply.kind:
        return
    known = set(reply.text.splitlines())
    fresh = [line for line in extra.text.splitlines() if line not in known]
    if fresh:
        reply.text = f"{reply.text}\n\n" + "\n".join(fresh)
        reply.courses = list(dict.fromkeys([*reply.courses, *extra.courses]))


def _again(session: Session, turn: Turn) -> Reply | None:
    """"I'm in ECE by the way": answer the last question with that in mind."""
    subject = plans.subject_of(turn)
    before = understand(f"{turn.history[-1]} ({subject} student)", turn.done, turn.history[:-1], turn.context, turn.catalog)
    before.raw = turn.history[-1]
    for intent, _ in predict(before.raw, context_kind(turn.context))[:_TRIES]:
        if intent != "profile" and (reply := ANSWERS[intent](session, before)):
            reply.text = f"Thanks, that helps. For {'an ECE' if subject == 'ECE' else 'a CS'} student:\n{reply.text}"
            return reply
    return None


def _not_understood(turn: Turn) -> Reply | None:
    """An honest "what do you mean" instead of loosely related courses."""
    shown = turn.context.courses[:4]
    if not shown or turn.named:
        return None
    return Reply(
        "clarify",
        f"I'm not sure what you'd like to know about {bold(shown)}. You can ask, for example, which is easier, "
        "what each one needs, what comes after, or for a semester plan.",
        [], turn.context,
    )
