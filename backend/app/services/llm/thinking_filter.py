"""Hide the reasoning that thinking models (Qwen3, DeepSeek-R1) print first.

``chat_template_kwargs`` asks vLLM not to generate it at all. This filter is
the safety net for servers or templates that ignore that request: users must
never see ``<think>`` text, and it may contain unsupported course claims.
"""

from __future__ import annotations


OPEN = "<think>"
CLOSE = "</think>"


class ThinkingFilter:
    """Remove one leading ``<think>...</think>`` block from streamed text.

    Tags can be split across chunks, so text is held back while it could still
    be the start of a tag. Only a leading block is reasoning; a tag that
    appears later is ordinary text.
    """

    def __init__(self) -> None:
        self._state = "start"  # start -> thinking -> gap -> answer
        self._held = ""

    def feed(self, text: str) -> str:
        """Return the part of ``text`` that is safe to show now."""
        if self._state == "answer":
            return text
        self._held += text

        if self._state == "start":
            seen = self._held.lstrip()
            if seen.startswith(OPEN):
                self._state = "thinking"
                self._held = seen[len(OPEN) :]
            elif OPEN.startswith(seen):
                return ""  # Nothing yet, or possibly half a tag.
            else:
                return self._release(self._held)

        if self._state == "thinking":
            _, closed, after = self._held.partition(CLOSE)
            if not closed:
                self._held = self._held[-(len(CLOSE) - 1) :]
                return ""
            self._state = "gap"
            self._held = after

        # Drop the blank lines between the reasoning and the answer.
        after = self._held.lstrip()
        if not after:
            self._held = ""
            return ""
        return self._release(after)

    def finish(self) -> str:
        """Text still held at the end that turned out not to be a tag."""
        return self._held if self._state == "start" else ""

    def _release(self, text: str) -> str:
        self._state = "answer"
        self._held = ""
        return text


def strip_thinking(text: str) -> str:
    thinking = ThinkingFilter()
    return thinking.feed(text) + thinking.finish()
