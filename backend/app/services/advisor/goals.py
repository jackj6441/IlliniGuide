"""Careers students name that no single topic covers."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Goal:
    key: str
    label: str
    asked: re.Pattern[str]
    topics: tuple[str, ...]
    # Courses to look at first. A judgement from the catalog text, kept short.
    core: tuple[str, ...]
    note: str = ""


def _goal(key: str, label: str, asked: str, topics: str, core: str, note: str = "") -> Goal:
    return Goal(key, label, re.compile(rf"\b(?:{asked})\b", re.I), tuple(topics.split()), tuple(core.split(", ")), note)


GOALS = (
    _goal("quant", "quantitative finance", r"quants?|quantitative|trading|trader|hedge fund|finance|fintech",
          "probability optimization machine_learning numerical", "CS 361, ECE 313, CS 374, CS 357, CS 446",
          "The catalog has no course made for finance. Probability, algorithms and numerical methods are what carries over."),
    _goal("games", "game development", r"games?(?: dev\w*| design\w*| programming)?|gaming", "games graphics xr", "CS 415, CS 418, CS 417"),
    _goal("backend", "backend engineering", r"back[- ]?end|server[- ]side|swe|software engineer\w*|software developer|sde|faang|big tech|coding interviews?",
          "databases distributed software cloud", "CS 225, CS 341, CS 411, CS 425, CS 374"),
    _goal("web", "web and app development", r"web(?: ?dev\w*| apps?| design)?|front[- ]?end|full[- ]?stack|(?:mobile |making |build(?:ing)? )?apps?|ios|android",
          "web databases hci software", "CS 409, CS 411, CS 465"),
    _goal("embedded", "embedded systems", r"embedded(?: systems?)?|firmware|microcontrollers?", "embedded iot", "ECE 391, ECE 385, CS 431, CS 424, ECE 479, ECE 395"),
    _goal("chips", "chip design", r"(?:chips?|ic|vlsi|asic|semiconductor) (?:design\w*|architect\w*)|nvidia|intel|amd|qualcomm|tsmc",
          "vlsi analog architecture digital", "ECE 385, ECE 342, ECE 425, ECE 482, ECE 411"),
    _goal("cpu", "processor design", r"(?:processor|cpu|computer) (?:design\w*|architect\w*)(?: jobs?| engineer\w*)?", "architecture digital", "ECE 411, CS 433, ECE 391, ECE 511, ECE 425"),
    _goal("hw_security", "hardware security", r"hardware security|secure hardware", "crypto security fault_tolerance", "",
          "No course is only about hardware security. These are the closest in cryptography, security and reliable hardware."),
    _goal("llm", "language models", r"chat ?gpt|llms?|large language models?|gen(?:erative)? ?ai", "nlp deep_learning machine_learning", "CS 447, CS 446, CS 440, CS 444"),
    _goal("data_eng", "data engineering", r"data engineer\w*|data analy\w+", "databases data_mining visualization", "CS 411, CS 412, CS 416"),
    _goal("ai_infra", "AI infrastructure", r"(?:ai|ml|llm) (?:infra(?:structure)?|systems?|platforms?)|mlops|model serving",
          "gpu distributed operating_systems machine_learning", "CS 341, CS 425, CS 483, CS 420, CS 446, CS 423"),
    _goal("robotics", "robotics", r"robotics|robots?", "robotics controls", "ECE 470, ECE 484, ECE 486, ECE 489"),
    _goal("signals", "signal processing", r"(?:digital )?signal processing|signals|dsp", "signal_processing", "ECE 310, ECE 311, ECE 313, ECE 420, ECE 418"),
    _goal("cybersecurity", "computer security", r"(?:rather|want|like|into|do|switch to) (?:to )?(?:do |go into )?(?:cyber ?)?security(?: jobs?)?|security (?:engineer\w*|jobs?|career|analyst)", "security crypto", "CS 461, CS 463, CS 460"),
    _goal("control", "control systems", r"controls?(?: (?:theory|systems?|engineering))?", "controls", "ECE 486, ECE 515, ECE 489"),
    _goal("ml", "machine learning", r"(?:want|into|like|doing?) (?:to (?:do|go into|focus on) )?(?:ml|machine learning)(?! (?:class|course))|(?:ml|machine learning) (?:research\w*|engineer\w*|scientist|career|jobs?)|(?:focus\w* on|towards?|centered on) (?:ml|machine learning)",
          "machine_learning deep_learning data_mining", "CS 446, CS 441, CS 412, CS 440, CS 444"),
    _goal("devops", "DevOps and cloud", r"infra(?:structure)? (?:jobs?|roles?|engineer\w*|teams?)|devops|sre|site reliability|cloud engineer\w*", "cloud distributed operating_systems", "CS 425, CS 423, CS 341"),
)
_BY_KEY = {goal.key: goal for goal in GOALS}


def find_goal(text: str) -> Goal | None:
    """The goal named last: "forget games, I want web dev" is about the web."""
    text = re.sub(r"\b(?:instead of|rather than|forget|not|no longer|over)\b (?:\w+ ){0,2}?(?:\w+)(?=$|[,.;?!]| (?:and|i|but)\b)", " ", text, flags=re.I)
    found = [(match.start(), goal) for goal in GOALS for match in list(goal.asked.finditer(text))[-1:]]
    return max(found, key=lambda item: item[0])[1] if found else None


def goal_of(turn) -> Goal | None:
    return find_goal(turn.text)


def goal_by_key(key: str | None) -> Goal | None:
    return _BY_KEY.get(key or "")
