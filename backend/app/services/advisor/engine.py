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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from sqlalchemy.orm import Session

from app.services.advisor import advice, answers, lookups, personal, plans, situations
from app.services.advisor.catalog import load_catalog
from app.services.advisor.context import ConversationContext
from app.services.advisor.intents import predict
from app.services.advisor.language import read_limits, CHINESE_NOTE, Turn, tidy, understand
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
    "why": advice.why, "rumor": advice.rumor, "career": advice.career,
    **{kind: advice.not_in_data(kind) for kind in ("no_instructor", "no_workload", "no_exam", "no_letter", "no_seats", "no_transfer")},
}
# How many guesses to try, and how likely a second request must be.
_TRIES = 4
# Two names for nearly one question: a second answer would repeat the first.
_SAME_QUESTION = (
    {"harder", "difficulty"}, {"rumor", "difficulty"}, {"choose", "difference"}, {"path", "prerequisites"}, {"path", "eligibility"},
    {"eligibility", "prerequisites"}, {"harder", "rank"}, {"same_course", "difference"}, {"term_stats", "trend"}, {"about", "covers"},
    {"eligibility", "what_if"}, {"eligibility", "unlocks"}, {"choose", "together"}, {"difficulty", "about"}, {"offered", "what_if"}, {"offered", "choose"}, {"requires", "together"}, {"no_transfer", "same_course"},
    {"same_course", "credits"}, {"same_course", "requires"}, {"what_if", "together"}, {"choose", "harder"}, {"requires", "eligibility"}, {"requires", "prerequisites"},
)
_LEAST = 0.05
_INJECTION = re.compile(r"\b(?:ignore|disregard|forget) (?:\w+ ){0,3}instructions\b|\bsystem prompt\b", re.I)
_SECOND = 0.22
# These stand alone; a second answer after them would be noise.
_ALONE = frozenset({"plan", "plan_edit", "plan_why", "find", "refine", "start", "next", "campus", "offtopic", "thanks", "hello", "profile", "why", "major", "path", "career"})


def respond(
    session: Session,
    message: str,
    completed: Sequence[str] = (),
    history: Sequence[str] = (),
    context: ConversationContext | None = None,
    taken: Mapping[str, bool] | None = None,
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
    turn = understand(message, completed, history, context or ConversationContext(), load_catalog(session), taken)
    if context and not context.courses and not turn.named and turn.points_back:
        return None, turn.text  # "those", from a client that didn't say which
    reply = _answer(session, turn)
    if reply is not None and context and reply.context.selection is None and reply.kind in _ASIDES:
        reply.context = reply.context.model_copy(update={"selection": context.selection})
    if reply is not None and context and context.plan and not reply.context.plan and reply.context.kind == "courses":
        # A question in between must not lose the plan.
        reply.context = reply.context.model_copy(update={"plan": context.plan, "options": context.options, "selection": reply.context.selection or context.selection})
    if reply is not None and turn.assumed and reply.kind in ("eligibility", "same_semester", "path") and "**" in reply.text:
        reply.text += f"\n(I assumed you also have {listing(turn.assumed[:6])}, because your completed courses require them.)"
    if reply is not None and turn.chinese and not any(re.search(r"[\u3400-\u9fff]", item) for item in history):
        reply.text = f"{CHINESE_NOTE}\n\n{reply.text}"
    return reply, turn.text


# A question about courses on a list; the list itself can come back later.
_ASIDES = frozenset({"compare_courses", "difference", "choose_course", "about", "difficulty", "covers", "why", "rank", "bad_grade", "same_semester", "eligibility", "requires", "grades_by_term", "path", "unlocks", "cross_listing", "not_in_data"})


def context_kind(context: ConversationContext) -> str:
    if context.kind == "plan":
        return "plan"
    return "none" if not context.courses else "one" if len(context.courses) == 1 else "several"


def _by_shape(turn: Turn, guesses: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Correct the model where the message and the screen leave no doubt."""
    top = guesses[0][0]
    if _INJECTION.search(turn.raw):
        return guesses
    if "给分好" in turn.raw or "给分怎么样" in turn.raw:
        return [("difficulty", 1.0), *guesses]
    if top == "major" and turn.done and advice.goal_of(turn):
        return [("find", 1.0), *guesses]  # "which CS or ECE classes matter for quant"
    if top != "covers" and turn.named and re.match(r"\W*(?:so |and |but )*(?:does|do) (?:ECE|CS) \d{3} (?:cover|teach|touch|include|go into|talk about)\b", turn.text, re.I):
        return [("covers", 1.0), *guesses]
    if turn.context.kind != "plan" and top in ("alongside", "next", "refine", "opinion") and not turn.named and advice.goal_of(turn) and turn.has("nvm|never ?mind|actually|instead|rather|sounds more"):
        return [("find", 1.0), *guesses]  # a new goal, not a change to the old list
    limited = read_limits(turn, turn.context.selection)[1]
    if limited and turn.context.kind == "list" and not turn.named and (top.startswith("no_") or top in ("offtopic", "campus")):
        return [("refine", 1.0), *guesses]  # "only those with more than 50 students"
    if limited and top in ("offtopic", "campus") and re.search(r"\b(?:courses?|classes|class)\b", turn.text, re.I):
        return [("find", 1.0), *guesses]
    if limited and top == "prerequisites" and re.search(r"^\W*(?:which|what)\b[^?]*\b(?:courses|classes)\b", turn.text, re.I) and re.search(r"\b[1-5]00[- ]level\b", turn.text):
        return [("find", 1.0), *guesses]
    if turn.context.kind == "plan" and re.search(r"\b(?:only|max\w*|at most|no more than|under)\b.*\b\d{1,2} (?:credits?|hours)\b", turn.text, re.I):
        return [("plan_edit", 1.0), *guesses]
    if top in ("difficulty", "about", "eligibility", "harder", "prerequisites", "rank") and not turn.named and not turn.context.courses and turn.done:
        return [("find", 1.0), ("next", 1.0), *guesses[1:]]  # only finished courses were named
    return guesses


_BACK_TO_PLAN = re.compile(
    r"\b(?:the|my|that|this|your) (?:plan|schedule)\b|\b(?:first|second|third|last|semester|sem) (?:semester|sem|[1-6])\b|"
    r"\b(?:put|move|push|swap|replace|take)\b.*\b(?:back|out|in|earlier|later)\b|\bwhere it is\b|\b(?:total|altogether)\b", re.I)


def _resume_plan(turn: Turn) -> None:
    """After a question about one course, "put it back" is about the plan again."""
    context = turn.context
    if context.kind == "courses" and context.plan and _BACK_TO_PLAN.search(turn.text):
        turn.context = context.model_copy(update={"kind": "plan", "courses": [i for term in context.plan for i in term]})


def _answer(session: Session, turn: Turn) -> Reply | None:
    _resume_plan(turn)
    if turn.named and not re.search(r"[a-z\u3400-\u9fff]{2}", re.sub(r"\b(?:ece|cs|math|stat|phys)?\s?\d{3}\b|\b(?:ok|or|vs|and|so)\b", "", turn.raw.lower())):
        # Only course numbers.
        return advice.choose(session, turn) if len(turn.named) > 1 else answers.about(session, turn)
    if not _INJECTION.search(turn.raw) and (reply := lookups.answer(session, turn) or situations.answer(session, turn) or personal.answer(session, turn)):
        return reply
    guesses = predict(turn.raw, context_kind(turn.context))
    if _INJECTION.search(turn.raw):
        guesses = [("offtopic", 1.0)]
    if turn.context.kind == "plan" and guesses[0][0] not in ("plan", "plan_edit", "plan_why", "plan_load"):
        if re.search(r"^\W*(?:but |ok |so |wait )*why\b(?!.*\bgpa\b)", turn.text, re.I) and (turn.named or turn.points_back):
            guesses = [("plan_why", 1.0)]
        elif re.search(r"\b(?:put|add|move|swap|replace|remove|drop|take (?:it|that|them|\w+ \d+) out|get rid)\b", turn.text, re.I) and not re.search(r"\bwhat (?:if|happens)\b", turn.text, re.I):
            guesses = [("plan_edit", 1.0), *guesses]
    if turn.context.kind == "plan" and not turn.named and guesses[0][0] in _ABOUT_THE_PLAN and re.search(r"\b(?:semesters?|sems?|terms?)\b", turn.text, re.I):
        guesses = [("plan_load", 1.0)]
    if guesses[0][0] == "profile" and turn.named and re.search(r"\?|\bor\b|\bwhich\b", turn.raw):
        guesses = guesses[1:]  # background first, but there is a question too
    if guesses[0][0] in ("offtopic", "campus") and any(map(turn.catalog.get, turn.named)) and not _INJECTION.search(turn.raw):
        guesses = [g for g in guesses if g[0] not in ("offtopic", "campus")]  # a named course is on topic
    guesses = _phrased(turn, _by_shape(turn, guesses))
    if guesses[0][0] in ("find", "alongside", "next", "start", "choose") and not turn.named and not re.search(r"\bstudents (?:in|per|each) (?:a |each )?(?:semester|sem|term)\b", turn.text, re.I) and re.search(r"\b(?:next|over the|for the|in|my last|my) (?:\w+,? )?[2-6] (?:more )?(?:semesters?|sems?|terms?)\b|\b(?:each|per|a) (?:semester|sem|term)\b|\bnext year\b|^[^?]*\b[2-4] (?:semesters|sems|terms)\b", turn.text, re.I):
        guesses = [("plan", 1.0), *guesses]  # courses spread over terms are a plan
    if guesses[0][0] == "harder" and len(turn.named) == 1 and not re.search(r"\b(?:harder|easier|worse|better|tougher|than|or|vs|which|compared?|as|hardest|easiest)\b", turn.text, re.I):
        guesses = [("difficulty", 1.0)]
    if parts := _parts(turn, guesses[0][0]):
        return _all_parts(session, parts)
    reply = None
    for position, (intent, chance) in enumerate(guesses[:_TRIES]):
        if chance < _LEAST and position:
            if turn.named and not any(map(turn.catalog.get, turn.named)):
                return answers.other_department(session, turn)
            return _not_understood(turn)
        reply = ANSWERS[intent](session, turn)
        if reply is None and intent == "profile" and turn.history:
            return _again(session, turn)
        if reply is not None:
            if intent in ("eligibility", "prerequisites", "difficulty", "rumor", "next", "together"):
                reply.text = answers.false_claim(turn) + reply.text
            break
    else:
        return answers.other_department(session, turn) if turn.named and not any(map(turn.catalog.get, turn.named)) else _not_understood(turn)
    if intent not in _ALONE and position + 1 < len(guesses):
        second, chance = guesses[position + 1]
        if chance >= _SECOND and len(_BETWEEN.split(turn.raw.strip(" ?!."))) > 1 and second not in _ALONE and {intent, second} not in _SAME_QUESTION:
            _append(reply, ANSWERS[second](session, turn))
    return reply


# Phrases that settle the question whatever the rest of the message says.
_PHRASES: tuple[tuple[str, str], ...] = (
    (r"eat (?:my|up)|kill me|ruin my|destroy me|worst of", "harder"),
    (r"what (?:does|do|is|will) (?:it|this|that|the (?:course|class))[^?]* (?:cover|teach|about)", "about"),
    (r"(?:scared|nervous|terrified|worried|anxious|intimidated|heard (?:it|its|it's|bad))\b(?!.*\?)", "difficulty"),
    (r"what(?:'?s| is) next for|what (?:should|do|can) i (?:take|do) next", "next"),
    (r"without (?:switching|changing) (?:my )?majors?|(?:do|must|should) i (?:really |even |actually )?have to take (?:it|that|this)|mandatory", "major"),
    (r"\b(?:got|getting|have) (?:a|an) [b-df][+-]?(?= |$)(?! average)", "bad_grade"),
    (r"(?:comes?|goes?|take|next) (?:right )?after (?:ECE|CS) \d{3}", "next"),
    (r"(?:same (?:thing|class|course) as)", "same_course"),
    (r"(?:lot of|much|how|too|very) math(?:y|\b)(?! ?\d)", "covers"),
    (r"(?:intern(?:ship)?s?|interviews?|recruit\w*|jobs?)\b.*\b(?:matter|change|affect|help)", "career"),
)
_KEEPS = frozenset({"drop", "plan", "plan_edit", "what_if", "find", "together", "no_transfer", "bad_grade", "start"})


# These hold however sure the model is of something else.
_FIRM: tuple[tuple[str, str], ...] = (
    (r"\bcredit (?:restrictions?|limits?|rules?)\b.*(?:ECE|CS) \d{3}.*(?:ECE|CS) \d{3}", "same_course"),
    (r"^\W*(?:please |can you |could you )?compare\b(?=.*(?:ECE|CS) \d{3}.*(?:ECE|CS) \d{3})(?!.*\bwhich (?:one |should|do|would))", "difference"),
    (r"\bno (?:formal |listed |required |real )?prereq", "prerequisites"),
    (r"what(?:'?s| is) next for", "next"),
    (r"\bcompare (?:it|that|this) (?:with|to|against)\b", "difference"),
    (r"^[^?]*\bdoes (?:ECE|CS) \d{3} make sense for me\b", "eligibility"),
)


def _phrased(turn: Turn, guesses: list[tuple[str, float]]) -> list[tuple[str, float]]:
    if re.search(r"(?:ECE|CS) \d{3} (?:has|is|averages?|got)\b[^.?]{0,12} [1-4]\.\d.*\bwhy\b", turn.text, re.I):
        return [("difficulty", 1.0)]  # a claimed average is checked first
    for pattern, intent in _FIRM:
        if (intent in ("difference", "same_course") or guesses[0][0] not in ("find", "refine", "choose", "together", intent)) and re.search(pattern, turn.text, re.I):
            return [(intent, 1.0)]
    if guesses[0][1] >= 0.8 or guesses[0][0] in _KEEPS and not re.search(r"does (?:that|it) (?:matter|change)", turn.text, re.I):
        return guesses
    for pattern, intent in _PHRASES:
        if re.search(pattern, turn.text, re.I):
            return [(intent, 1.0), *((other, min(chance, _SECOND - 0.01)) for other, chance in guesses if other != intent)]
    return guesses


_ABOUT_THE_PLAN = frozenset({"term_stats", "trend", "harder", "rank", "offered", "path"})
# Facts that can each be looked up, so several fit in one answer.
_FACTS = frozenset({
    "prerequisites", "unlocks", "credits", "same_course", "covers", "about", "difficulty", "difference", "harder",
    "rank", "term_stats", "trend", "offered", "eligibility", "requires",
    "no_instructor", "no_workload", "no_exam", "no_letter", "no_seats", "no_transfer",
})
_BETWEEN = re.compile(r"\?+\s*|？\s*|[,;]\s*(?=(?:and|what|how|who|when|is|are|does|do|can)\b)|，|。|\band\b(?=\s+(?:what|how|who|when|is|are|does|do|can|did)\b)", re.I)


def _parts(turn: Turn, main: str) -> list[tuple[str, Turn]]:
    """"What does it need, and what does it unlock?" is two questions."""
    if main not in _FACTS:
        return []
    found: list[tuple[str, Turn]] = []
    for part in _BETWEEN.split(turn.raw):
        size = len(part.split()) + 2 * len(re.findall(r"[\u3400-\u9fff]", part)) // 3
        if size < 2:
            continue
        intent, chance = predict(part, context_kind(turn.context))[0]
        if intent not in _FACTS or chance < 0.55:
            continue
        if any(intent == other or {intent, other} in _SAME_QUESTION and {intent, other} != {"same_course", "credits"} for other, _ in found):
            continue
        text = tidy(part)
        found.append((intent, replace(turn, text=text, raw=part, named=list(turn.named), context=turn.context.model_copy(deep=True))))
    return found[:3] if len(found) > 1 else []


def _all_parts(session: Session, parts: list[tuple[str, Turn]]) -> Reply | None:
    reply = None
    for intent, part in parts:
        answer = ANSWERS[intent](session, part)
        if answer is None:
            continue
        if reply is None:
            reply = answer
        else:
            _append(reply, answer)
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
            who = {"ECE": "For an ECE student:", "CS": "For a CS student:"}[subject] if turn.has("cs|ece|ee|comp ?e|computer|electrical") else "With that in mind:"
            plain = understand(turn.history[-1], turn.done, turn.history[:-1], turn.context, turn.catalog)
            same = ANSWERS[intent](session, plain)
            if same and same.text == reply.text:  # do not claim to have used it
                return Reply("clarify", "Noted. It doesn't change what the catalog and grades say, so my last answer stands.\n"
                             "Tell me what you'd like to decide with it, for example which course to take first or whether one is too hard.", [], turn.context)
            reply.text = f"Thanks, that helps. {who}\n{reply.text}"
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
