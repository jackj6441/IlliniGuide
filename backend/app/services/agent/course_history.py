"""Ask the LLM which of the courses in a message the student has completed.

Code finds the courses, the model only sorts them: the server is given a JSON
schema with exactly these course ids as keys and three allowed values. So the
model can be wrong about a course, but it cannot add one, skip one or answer in
another form.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Protocol

from app.observability.request_log import log_failure
from app.services.advisor.language import Turn
from app.services.agent.elsewhere import EQUIVALENT, subjects_named
from app.services.llm.schemas import ChatMessage
from app.services.rag.normalize import extract_course_ids
from app.services.tools.trace import ToolTraceCollector

COMPLETED, TAKING, OTHER = "completed", "taking_now", "not_taken"
DONE = frozenset({COMPLETED, TAKING})
# About ten tokens for each course; the schema ends the answer, not this limit.
_TOKENS_PER_COURSE = 24
_PROMPT = f"""A university student wrote to a course advisor. For each course they mention, say where the student stands:
- "{COMPLETED}": the student finished it, or has transfer or AP credit for it.
- "{TAKING}": the student is in it right now.
- "{OTHER}": everything else. They ask about it, plan it, are registered for a later term, dropped it, failed it, withdrew from it, chose another course over it, or only someone else took it.
Judge only by what the student wrote."""
_SUBJECTS = "\nSome entries are subjects, not course numbers: \"{done}\" means the student completed a class on it at any school. An interest, a wish, self-study or a course they want to take is \"{other}\".".format(done=COMPLETED, other=OTHER)


# One letter instead of ten tokens for each course.
_LETTERS = {"c": COMPLETED, "t": TAKING, "n": OTHER}
_SHORT = f'\n\nAnswer with each number and one letter, like "1c 2n": {", ".join(f"{k} = {v}" for k, v in _LETTERS.items())}.'


def _from_letters(text: str, courses: Sequence[str]) -> dict[str, str]:
    found = {int(number): _LETTERS[letter] for number, letter in re.findall(r"(\d+)([ctn])", text)}
    return {item: found[n] for n, item in enumerate(courses, 1) if n in found}


class JSONClient(Protocol):
    model_name: str

    async def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, tool_choice: str, max_tokens: int,
        temperature: float, json_schema: dict[str, Any] | None = None, regex: str | None = None,
    ) -> ChatMessage: ...


def schema_for(courses: Sequence[str]) -> dict[str, Any]:
    status = {"type": "string", "enum": [COMPLETED, TAKING, OTHER]}
    return {"type": "object", "properties": {item: status for item in courses}, "required": list(courses), "additionalProperties": False}


async def course_status(
    client: JSONClient, said: str, courses: Sequence[str], collector: ToolTraceCollector, *, short: bool = False
) -> dict[str, str] | None:
    """Status of every course in ``courses``, or None when the caller should use its rules."""
    courses = list(dict.fromkeys(courses))
    if not courses:
        return {}
    asked = ", ".join(courses)
    form: dict[str, Any] = {"json_schema": schema_for(courses)}
    if short:
        asked = ", ".join(f"{n}. {item}" for n, item in enumerate(courses, 1)) + _SHORT
        form = {"regex": " ".join(f"{n}[{''.join(_LETTERS)}]" for n in range(1, len(courses) + 1))}
    messages = [
        {"role": "system", "content": _PROMPT + (_SUBJECTS if any(item in EQUIVALENT for item in courses) else "")},
        {"role": "user", "content": f"<student>\n{said}\n</student>\n\nCourses: {asked}"},
    ]
    try:
        with collector.time_tool("llm_course_history", {"model": client.model_name, "courses": len(courses)}) as span:
            reply = await client.chat(
                messages, [], tool_choice="none", max_tokens=_TOKENS_PER_COURSE * len(courses) + 16,
                temperature=0.0, **form,
            )
            span.set_result_summary({"prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens})
        found = _from_letters(reply.content, courses) if short else json.loads(reply.content)
    except Exception as exc:
        log_failure("course_history", exc)
        return None
    # A server that ignores the schema must not decide what a student may take.
    if not isinstance(found, dict) or set(found) != set(courses) or not set(found.values()) <= {COMPLETED, TAKING, OTHER}:
        collector.add_note("the course history did not fit its schema and was not used")
        return None
    return found


async def courses_taken(
    client: JSONClient, turn: Turn, messages: Sequence[str], entered: Sequence[str], collector: ToolTraceCollector, *, short: bool = False
) -> dict[str, bool] | None:
    """For ``understand(taken=...)``: whether each course in the student's messages is completed.

    The courses in ``entered`` were picked as completed in a list and need no reading.
    Subjects completed under another name are keys too, see ``elsewhere``.
    """
    courses = [i for i in dict.fromkeys([*turn.mentioned, *extract_course_ids(turn.text)]) if i not in entered]
    said = "\n".join(messages)
    courses += [name for name in subjects_named(said) if EQUIVALENT[name] not in (*entered, *courses)]
    if not courses:
        return None
    status = await course_status(client, said, courses, collector, short=short)
    return None if status is None else {item: found in DONE for item, found in status.items()}
