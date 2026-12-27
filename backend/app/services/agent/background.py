"""Facts that no tool returns, so a small model fills them in from memory.

Reading 60 answers to first-years showed the same gaps again and again: "the
data structures course" became CS 482, MATH 112 was called calculus, and in
December "the earliest is Fall" of the year that was ending.
"""

from __future__ import annotations

import re
from datetime import date

from app.services.agent.elsewhere import EQUIVALENT, PATTERNS

# Prerequisites name these by number only, and the catalog has ECE and CS alone.
_NAMES = {
    "MATH 112": "Algebra, not calculus", "MATH 115": "Preparation for Calculus, not calculus itself",
    "MATH 213": "Basic Discrete Mathematics", "MATH 220": "Calculus I", "MATH 221": "Calculus I", "MATH 225": "Introductory Matrix Theory",
    "MATH 231": "Calculus II", "MATH 241": "Calculus III", "MATH 257": "Linear Algebra with Computational Applications",
    "MATH 285": "Introduction to Differential Equations", "MATH 286": "Introduction to Differential Equations Plus",
    "MATH 347": "Fundamental Mathematics (proofs)", "MATH 415": "Applied Linear Algebra", "MATH 416": "Abstract Linear Algebra",
    "MATH 461": "Probability Theory", "STAT 400": "Statistics and Probability I",
    "PHYS 211": "University Physics: Mechanics", "PHYS 212": "University Physics: Electricity and Magnetism",
    "PHYS 213": "University Physics: Thermal Physics", "PHYS 214": "University Physics: Quantum Physics",
}
_POLICY = re.compile(
    r"\b(?:double|dual)[- ]?(?:major\w*|degrees?)\b|\bminor(?:s|ing)? in\b|\b(?:cs|ece|the) minor\b|\bgen(?:eral)?[- ]?ed(?:ucation)?s?\b|"
    r"\b(?:degree|graduation|major) requirements?\b|\b(?:count|required) (?:for|toward) (?:my|the) (?:major|degree|minor)\b|"
    r"\b(?:switch|transfer|change)\w* (?:in)?to (?:the )?(?:cs|ece|ee|comp ?e|computer (?:science|engineering)|electrical engineering)\b|双专业|辅修|转专业|毕业要求|通识",
    re.I,
)
_MY_GPA = re.compile(r"\bGPA (?:is|of|was|at|=|:|rn is)?\s*(?:a |about |like |around |only )?([1-3]\.\d{1,2})\b", re.I)
_ABOUT_MINE = re.compile(r"\b(?:(?:i|i['\u2019]?ll) (?:be|get|end up)|(?:get|bring|put|raise|pull)s? (?:it|me)|my gpa)\b", re.I)
_GPA_GOAL = re.compile(r"\b(?:over|above|back (?:up )?to|up to|reach|get to|hit|past)\s+(?:a )?([2-3]\.\d{1,2})\b", re.I)
_AS_A_COURSE = re.compile(r"\s*(?:course|class)\b|\s*(?:这门|那门)?课", re.I)
_BEFORE_A_COURSE = re.compile(r"\b(?:take|taking|retake|do|doing|skip|start|after|before|or|than|vs\.?)\s+(?:the |an? |my )?$", re.I)


def next_term(today: date) -> tuple[str, int]:
    """The semester a student can still plan: from August on, the spring."""
    return ("Spring", today.year + 1) if today.month >= 8 else ("Fall", today.year)


def calendar(today: date) -> str:
    season, year = next_term(today)
    return f"Today is {today:%B %Y}. The next semester to plan is {season} {year}; earlier ones are over or already running."


def names_of(text: str) -> str | None:
    """What the MATH, STAT and PHYS courses in ``text`` are."""
    found = [f"{item} = {name}" for item, name in _NAMES.items() if item in text]
    return f"Names of courses outside the catalog: {'; '.join(found)}." if found else None


def courses_by_name(question: str) -> dict[str, str]:
    """"The data structures course" is CS 225: subject to course, only where the student means a course and not a topic."""
    return {
        name: EQUIVALENT[name] for name, _, pattern in PATTERNS
        if any(_AS_A_COURSE.match(question, m.end()) or _BEFORE_A_COURSE.search(question[:m.start()]) for m in pattern.finditer(question))
    }


def gpa_target(said: str, question: str) -> str | None:
    """"Two As, will I be over 3.0?" depends on the hours so far, which nobody mentioned."""
    now = _MY_GPA.search(said)
    goal = _GPA_GOAL.search(question) if _ABOUT_MINE.search(question) else None
    if not now or not goal or not (have := float(now[1])) < (want := float(goal[1])) < 4:
        return None
    limits = "; ".join(f"with straight As in {hours} new hours, only if they have at most {int(round(hours * (4 - want) / (want - have), 6))} graded hours so far" for hours in (3, 6, 8, 12))
    return f"The student's GPA is {have} and they want {want}. That is reached {limits}. You don't know their hours, so say what it depends on; a course's average GPA has nothing to do with it."


def about_policy(question: str) -> str | None:
    if not _POLICY.search(question):
        return None
    return (
        "The catalog has no rules about majors, double majors, minors, changing majors, gen eds or degree requirements. "
        "Say once that you can't tell and that an academic advisor can; never say that something is allowed, required or counts. Then help with the courses."
    )
