"""Ask the LLM which of the courses in a message the student has completed.

Code finds the courses, the model only sorts them: the server is given a JSON
schema with exactly these course ids as keys and three allowed values. So the
model can be wrong about a course, but it cannot add one, skip one or answer in
another form.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Protocol

from app.observability.request_log import log_failure
from app.services.llm.schemas import ChatMessage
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


class JSONClient(Protocol):
    model_name: str

    async def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, tool_choice: str, max_tokens: int,
        temperature: float, json_schema: dict[str, Any] | None,
    ) -> ChatMessage: ...


def schema_for(courses: Sequence[str]) -> dict[str, Any]:
    status = {"type": "string", "enum": [COMPLETED, TAKING, OTHER]}
    return {"type": "object", "properties": {item: status for item in courses}, "required": list(courses), "additionalProperties": False}


async def course_status(
    client: JSONClient, said: str, courses: Sequence[str], collector: ToolTraceCollector
) -> dict[str, str] | None:
    """Status of every course in ``courses``, or None when the caller should use its rules."""
    courses = list(dict.fromkeys(courses))
    if not courses:
        return {}
    messages = [
        {"role": "system", "content": _PROMPT},
        {"role": "user", "content": f"<student>\n{said}\n</student>\n\nCourses: {', '.join(courses)}"},
    ]
    try:
        with collector.time_tool("llm_course_history", {"model": client.model_name, "courses": len(courses)}) as span:
            reply = await client.chat(
                messages, [], tool_choice="none", max_tokens=_TOKENS_PER_COURSE * len(courses) + 16,
                temperature=0.0, json_schema=schema_for(courses),
            )
            span.set_result_summary({"prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens})
        found = json.loads(reply.content)
    except Exception as exc:
        log_failure("course_history", exc)
        return None
    # A server that ignores the schema must not decide what a student may take.
    if not isinstance(found, dict) or set(found) != set(courses) or not set(found.values()) <= {COMPLETED, TAKING, OTHER}:
        collector.add_note("the course history did not fit its schema and was not used")
        return None
    return found
