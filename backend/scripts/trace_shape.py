"""Publish a recorded agent trace without its text: python -m scripts.trace_shape trace.json.gz shape.json

Routing depends on how long each prompt is and on which prompts begin the same way,
not on what they say. The shape keeps, for every message, its length and how many
characters it shares with an earlier one, plus the token counts and pauses of each
call. `expand` turns it back into a trace with random letters in place of the text,
which gives the same results in scripts/router_sim.py.

It can't be replayed against a real model: the tokens would be different.
"""

from __future__ import annotations

import gzip
import json
import random
import string
import sys
from os.path import commonprefix
from pathlib import Path
from typing import Any

Trace = list[dict[str, Any]]
TOOLS = "tools"


def _wrapper(role: str) -> tuple[str, str]:
    """What router.policy.prompt_text puts around the text of a message, or of the tools."""
    text = json.dumps([{"x": "|"}] if role == TOOLS else {"role": role, "content": "|"}, sort_keys=True)
    before, _, after = text.partition("|")
    return before, after


def _text(role: str, value: Any) -> str:
    # As in prompt_text: the tools are escaped, the messages are not.
    before, after = _wrapper(role)
    return json.dumps(value, sort_keys=True, ensure_ascii=role == TOOLS)[len(before):-len(after)]


def shape(trace: Trace) -> dict[str, Any]:
    texts: list[tuple[str, str]] = []
    index: dict[tuple[str, str], int] = {}
    parts: list[list[Any]] = []

    def part(role: str, value: Any) -> int:
        key = role, _text(role, value)
        if key not in index:
            shared, source = max(((len(commonprefix([key[1], text])), -n) for n, (other, text) in enumerate(texts) if other == role), default=(0, 0))
            index[key] = len(texts)
            texts.append(key)
            parts.append([role, len(key[1]), -source, shared])
        return index[key]

    sessions = []
    for session in trace:
        turns = []
        for calls in session["turns"]:
            turn = []
            for call in calls:
                body = call["request"]
                choice = body.get("tool_choice")
                turn.append({
                    "tools": part(TOOLS, body["tools"]) if body.get("tools") else None,
                    # A named function would be text from the trace.
                    "tool_choice": choice if choice is None or isinstance(choice, str) else "required",
                    "messages": [part(m["role"], m) for m in body["messages"]],
                    "before_s": call["before_s"], "prompt_tokens": call["prompt_tokens"], "completion_tokens": call["completion_tokens"],
                })
            turns.append(turn)
        sessions.append(turns)
    return {"about": "Shape of a recorded agent trace, without text. parts: [role, characters, earlier part, characters shared with it]",
            "parts": parts, "sessions": sessions}


def expand(shaped: dict[str, Any]) -> Trace:
    letters = random.Random(0)
    texts: list[str] = []
    for _, length, source, shared in shaped["parts"]:
        start = texts[source][:shared] if shared else ""
        texts.append(start + "".join(letters.choices(string.ascii_letters, k=length - shared)))
    roles = [part[0] for part in shaped["parts"]]

    def request(call: dict[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {"messages": [{"role": roles[n], "content": texts[n]} for n in call["messages"]]}
        if call["tools"] is not None:
            body["tools"] = [{"x": texts[call["tools"]]}]
        return body | ({"tool_choice": call["tool_choice"]} if call["tool_choice"] else {})

    return [{"id": str(n), "turns": [[
        {"request": request(call)} | {key: call[key] for key in ("before_s", "prompt_tokens", "completion_tokens")} for call in turn
    ] for turn in turns]} for n, turns in enumerate(shaped["sessions"])]


def load(path: Path) -> Trace:
    """A recorded trace (.json.gz) or a published shape (.json)."""
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    return expand(data) if isinstance(data, dict) else data


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(shape(load(Path(sys.argv[1]))), separators=(",", ":")) + "\n")
