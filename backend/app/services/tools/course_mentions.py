"""Decide what role each course id plays in a question.

"I've taken ECE 220 and CS 225. Can I take ECE 391?" mentions three courses,
but only ECE 391 is being asked about. Mixing these roles up produces a
confident answer about the wrong course, so the split is explicit.

The rule is positional: inside one segment of the question, a course id after
a completion phrase ("I've taken", "after", "finished") is completed, and one
after a negation ("without", "haven't taken") is set aside. Segments end at
sentence punctuation and before a new request ("can I", "what", "should I").

A completion phrase covers a list, not the rest of the sentence: in "I took
CS 340 over CS 341" and "passed ECE 220, scared of ECE 391" it ends after the
first course, because other words than those of a list follow.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.rag.normalize import find_course_mentions


@dataclass(frozen=True)
class CourseMentions:
    asked: list[str]
    completed: list[str]


_COURSE = r"[A-Za-z]{2,5}\s?\d{3}"
_NEGATED = (
    r"\b(?:without|(?:have|has|had|did|do)(?:n['’]?t|\s+not)\s+(?:yet\s+)?(?:taken|take|completed|"
    r"finished|passed|done|have)|never\s+(?:took|taken|finished)|not\s+(?:yet\s+)?(?:taken|completed))\b"
)
# What a friend took says nothing about the student.
_SOMEONE_ELSE = (
    r"\b(?:friends?|budd(?:y|ies)|roommates?|sister|brother|classmates?|everyone|people|someone|he|she|they)\s+(?:\w+\s+)?"
    r"(?:took|taken|did|finished|passed|completed|has|had|is\s+(?:in|taking))\b"
)
# Tried, but not completed: these stay part of the question.
_UNFINISHED = r"\b(?:dropp(?:ed|ing)|withdr[ae]w(?:ing)?(?:\s+from)?|fail(?:ed|ing)?|skipp(?:ed|ing)|retak(?:e|ing)|redo(?:ing)?)\b"
_COMPLETED = (
    r"\b(?:taken|took|completed|finished|passed|done(?:\s+with)?|after(?!\s+(?:choosing|dropping|deciding))|already\s+(?:did|have|had)|"
    r"credit\s+(?:for|in)|with\s+only|(?:got|have|had)\s+an?\s+[a-f][+-]?\s+in|currently\s+(?:in|taking)|enrolled\s+in|"
    r"did\s+(?:ok\s+in|fine\s+in|well\s+in|pass|finish|complete|take)|(?:get|got)\s+through|"
    r"i\s+(?:really\s+|actually\s+)?(?:enjoyed|loved|liked|hated|survived|aced))\b"
    rf"|(?<!if\s)\bi\s+did(?=\s+{_COURSE})|\b(?:i['’]?m|i\s+am|still|now)\s+(?:in|finishing)(?=\s+{_COURSE})"
    rf"|(?:\b(?:only|still|already|so\s+far\s+i)\s+|^\s*)(?:have|got)(?=\s+{_COURSE})(?![^.?!]*\b(?:left|to\s+(?:take|go)|remaining)\b)"
)
_CUE = re.compile(
    f"(?P<negated>{_NEGATED}|{_SOMEONE_ELSE})|(?P<unfinished>{_UNFINISHED})|(?P<completed>{_COMPLETED})", re.IGNORECASE
)
_SEGMENT_BREAK = re.compile(
    r"[.?!;\n]|\b(?=(?:can|could|am|should|may|do|will)\s+i\b|what\b|which\b|"
    r"is\b|recommend\b|compare\b|(?:i\s+)?(?:want|plan|hope|like)\s+to\b|tell\s+me\b|how\b)",
    re.IGNORECASE,
)
# What may stand between two courses of one list: "an A in CS 173 last fall, and also a B+ in".
_LIST_GLUE = re.compile(
    r"(?:[\s,&+/()*:'’-]|\([^)]*\)|\b(?:and|n|also|plus|with|then|both|as well as|along with|alongside|together|the|my|too|already|just|now have|"
    r"an?|[a-f][+-]?|in|on|at|for|from|of|credit|grade|got|getting|have|had|has|i|i've|i'm|took|taken|taking|did|done|finished|completed|passed|"
    r"currently|enrolled|last|this|same|during|previous|past|fall|spring|summer|winter|semester|term|year|freshman|sophomore|junior|senior|high school|ap|"
    r"transfer|transferred|after|before|that|so far|fa\d\d|sp\d\d|su\d\d|20\d\d)\b)*",
    re.IGNORECASE,
)
_SET_ASIDE = re.compile(r"\b(?:over|instead of|rather than|not|except(?: for)?|besides)\W*$", re.IGNORECASE)
# Said after the course: "CS 124 A, CS 128 (B+), 221 done", "taking 391 rn".
_DONE_AFTER = re.compile(
    r"\s*(?:(?-i:[ABC])[+-]?(?=\s*(?:[,.;(]|$|and\b))|\((?:[^)]*[\s,])?(?-i:[ABC])[+-]?(?=[\s,)])[^)]*\)"
    r"|(?:\([^)]*\)\s*)?(?:is |are |both |all |already )*(?:done|finished|completed|under my belt|out of the way|rn|right now|now|atm|this (?:term|semester))\b)",
    re.IGNORECASE,
)
_DROPPED_AFTER = re.compile(r"\s*(?:that |which )?i (?:dropped|failed|skipped|withdrew)", re.IGNORECASE)
# "passed 110 and 120, 220 is next": the last one starts a new clause.
_IS_SUBJECT = re.compile(r"\s*(?:is|looks?|seems?|sounds?|scares?|next)\b(?!\s+(?:done|finished|completed))", re.IGNORECASE)


def _segments(text: str) -> list[tuple[int, int]]:
    starts, ends = [0], []
    for match in _SEGMENT_BREAK.finditer(text):
        ends.append(match.start())
        starts.append(match.end())
    return list(zip(starts, [*ends, len(text)]))


def classify_course_mentions(text: str) -> CourseMentions:
    asked: list[str] = []
    completed: list[str] = []
    never: set[str] = set()
    everything: list[str] = []
    for begin, stop in _segments(text):
        segment = text[begin:stop]
        cues = [(match.start(), match.lastgroup) for match in _CUE.finditer(segment)]
        mentions = find_course_mentions(segment)
        roles: list[str | None] = []
        previous, ended = 0, False  # where the last course ended; whether its list has
        for start, end, _ in mentions:
            cue, role = next((found for found in reversed(cues) if found[0] < start), (-1, None))
            between = segment[previous:start]
            in_list = _LIST_GLUE.fullmatch(between) is not None
            if cue >= previous:
                ended = False
            elif role == "completed" and (
                ended or not in_list or "and" not in between.lower() and _IS_SUBJECT.match(text, begin + end)
            ):
                ended = True
                role = "negated" if _SET_ASIDE.search(between) else None
            if _DROPPED_AFTER.match(segment, end):
                role = "unfinished"
            elif role != "negated" and _DONE_AFTER.match(text, begin + end):
                role = "completed"
                # "math 221 and math 231 done": the word covers the list before it.
                for earlier in range(len(roles) - 1, -1, -1):
                    gap = segment[mentions[earlier][1]:mentions[earlier + 1][0]]
                    if roles[earlier] is not None or _LIST_GLUE.fullmatch(gap) is None:
                        break
                    roles[earlier] = "completed"
            roles.append(role)
            previous = end
        for (_, _, course_id), role in zip(mentions, roles):
            everything.append(course_id)
            if role == "completed":
                completed.append(course_id)
            elif role == "negated":
                never.add(course_id)
            else:
                asked.append(course_id)

    asked = list(dict.fromkeys(asked))
    completed = [item for item in dict.fromkeys(completed) if item not in asked and item not in never]
    if everything and not asked and not completed:
        asked = list(dict.fromkeys(everything))
    return CourseMentions(asked=asked, completed=completed)
