"""Let a Chinese speaker talk to the rules engine.

The engine reads and writes English. The model may change the words but not the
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
_TO_ENGLISH = """Translate the student's question about university courses into plain, short English, the way a student would ask it. Keep every course id and number. Don't answer it. Output only the translation."""
_TO_CHINESE = """Translate the course advisor's text into Simplified Chinese.
Keep every course id, course title, number, bold mark and list line as it is. Titles stay in English. Write term names like "Fall 2025" in English. Write every number in digits. Add nothing, leave nothing out, and output only the translation."""


def is_chinese(text: str) -> bool:
    return bool(_CHINESE.search(text))


def same_facts(source: str, translated: str) -> bool:
    if set(extract_course_ids(source)) != set(extract_course_ids(translated)):
        return False
    before, after = set(_NUMBER.findall(source)), set(_NUMBER.findall(translated))
    # "two courses" may become "2", but no larger number may appear.
    return before <= after and all(len(n) == 1 or n == "10" for n in after - before)


async def to_chinese(client: ToolCallingClient, answer: str, collector: ToolTraceCollector) -> str | None:
    """The checked translation, or None when the English should be shown."""
    text = await _translate(client, _TO_CHINESE, answer, collector)
    return text if text and is_chinese(text) else None


async def to_english(client: ToolCallingClient, question: str, collector: ToolTraceCollector) -> str | None:
    """The question as the engine can read it, or None to use the original."""
    text = await _translate(client, _TO_ENGLISH, question, collector)
    return text if text and not is_chinese(text) else None


async def _translate(client: ToolCallingClient, prompt: str, source: str, collector: ToolTraceCollector) -> str | None:
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": source}]
    try:
        with collector.time_tool("llm_translate", {"model": client.model_name}):
            reply = await client.chat(messages, [], tool_choice="none", max_tokens=1500)
    except Exception as exc:
        log_failure("translate", exc)
        return None
    text = reply.content.strip()
    if "\ufffd" not in text and same_facts(source, text):
        return text
    collector.add_note("a translation changed a fact and was not used")
    return None
