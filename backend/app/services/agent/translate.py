"""Say the rules engine's answer in the student's language.

The engine writes English only. The model may change the words but not the
facts: the translation must hold exactly the same course ids and numbers.
"""

from __future__ import annotations

import re

from app.observability.request_log import log_failure
from app.services.agent.loop import ToolCallingClient
from app.services.rag.normalize import extract_course_ids
from app.services.tools.trace import ToolTraceCollector

_CHINESE = re.compile(r"[\u4e00-\u9fff]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_PROMPT = """Translate the course advisor's answer into Simplified Chinese for the student who asked the question.
Keep every course id, course title, number, bold mark and list line as it is. Titles stay in English. Write term names like "Fall 2025" in English. Write every number in digits. Add nothing, leave nothing out, and output only the translation."""


def is_chinese(text: str) -> bool:
    return bool(_CHINESE.search(text))


def same_facts(source: str, translated: str) -> bool:
    if not is_chinese(translated) or set(extract_course_ids(source)) != set(extract_course_ids(translated)):
        return False
    before, after = set(_NUMBER.findall(source)), set(_NUMBER.findall(translated))
    # "two courses" may become "2", but no larger number may appear.
    return before <= after and all(len(n) == 1 or n == "10" for n in after - before)


async def to_chinese(client: ToolCallingClient, question: str, answer: str, collector: ToolTraceCollector) -> str | None:
    """The checked translation, or None when the English should be shown."""
    messages = [
        {"role": "system", "content": _PROMPT},
        {"role": "user", "content": f"<question>\n{question}\n</question>\n<answer>\n{answer}\n</answer>"},
    ]
    try:
        with collector.time_tool("llm_translate", {"model": client.model_name}):
            reply = await client.chat(messages, [], tool_choice="none", max_tokens=1500)
    except Exception as exc:
        log_failure("translate", exc)
        return None
    text = reply.content.strip()
    if same_facts(answer, text):
        collector.add_note("translated by the LLM; the facts were checked")
        return text
    collector.add_note("translation changed a fact; showing English")
    return None
