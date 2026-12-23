"""Decide what role each course id plays in a question.

"I've taken ECE 220 and CS 225. Can I take ECE 391?" mentions three courses,
but only ECE 391 is being asked about. Mixing these roles up produces a
confident answer about the wrong course, so the split is explicit.

The rule is positional: inside one segment of the question, a course id after
a completion phrase ("I've taken", "after", "finished") is completed, and one
after a negation ("without", "haven't taken") is set aside. Segments end at
sentence punctuation and before a new request ("can I", "what", "should I").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.rag.normalize import find_course_mentions


@dataclass(frozen=True)
class CourseMentions:
    asked: list[str]
    completed: list[str]


_NEGATED = (
    r"\b(?:without|(?:have|has|had|did|do)(?:n['’]?t|\s+not)\s+(?:yet\s+)?(?:taken|take|completed|"
    r"finished|passed|done|have)|never\s+(?:took|taken)|not\s+(?:yet\s+)?(?:taken|completed))\b"
)
_COMPLETED = (
    r"\b(?:taken|took|completed|finished|passed|done(?:\s+with)?|after|already\s+(?:did|have|had)|"
    r"credit\s+(?:for|in)|with\s+only|(?:got|have|had)\s+an?\s+[a-f][+-]?\s+in|currently\s+(?:in|taking)|enrolled\s+in)\b"
)
_CUE = re.compile(f"(?P<negated>{_NEGATED})|(?P<completed>{_COMPLETED})", re.IGNORECASE)
_SEGMENT_BREAK = re.compile(
    r"[.?!;\n]|\b(?=(?:can|could|am|should|may|do|will)\s+i\b|what\b|which\b|"
    r"is\b|recommend\b|compare\b|(?:i\s+)?(?:want|plan|hope|like)\s+to\b|tell\s+me\b|how\b)",
    re.IGNORECASE,
)


def classify_course_mentions(text: str) -> CourseMentions:
    asked: list[str] = []
    completed: list[str] = []
    everything: list[str] = []
    for segment in _SEGMENT_BREAK.split(text):
        cues = [(match.start(), match.lastgroup) for match in _CUE.finditer(segment)]
        for start, _, course_id in find_course_mentions(segment):
            everything.append(course_id)
            role = next((kind for position, kind in reversed(cues) if position < start), None)
            if role == "completed":
                completed.append(course_id)
            elif role is None:
                asked.append(course_id)

    asked = list(dict.fromkeys(asked))
    completed = [item for item in dict.fromkeys(completed) if item not in asked]
    if everything and not asked and not completed:
        asked = list(dict.fromkeys(everything))
    return CourseMentions(asked=asked, completed=completed)
