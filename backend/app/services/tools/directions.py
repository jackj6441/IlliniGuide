"""Single source of truth for career directions.

The router (free text -> direction), the recommender (direction -> tagged
courses), the chunker (tag -> label) and the UI (`GET /api/meta`) all
read this table, so a direction can never exist in one place only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Direction:
    key: str
    label: str
    # Lower-case phrases that select this direction in a question.
    aliases: tuple[str, ...]


DIRECTIONS: tuple[Direction, ...] = (
    Direction("ai_infra", "AI infrastructure",
              ("ai infrastructure", "ai infra", "ml infrastructure", "ml infra", "ml systems",
               "llm serving", "gpu programming", "gpu", "cuda", "high performance computing", "hpc")),
    Direction("ai_ml", "AI & machine learning",
              ("machine learning", "artificial intelligence", "deep learning", "nlp",
               "natural language processing", "reinforcement learning", "ai", "ml")),
    Direction("data_science", "Data science",
              ("data science", "data scientist", "data mining", "data analytics",
               "data engineering", "databases")),
    Direction("systems", "Systems",
              ("operating systems", "distributed systems", "systems programming", "backend",
               "cloud computing", "infrastructure", "systems")),
    Direction("computer_architecture", "Computer architecture",
              ("computer architecture", "processor design", "cpu design", "architecture")),
    Direction("software_engineering", "Software engineering",
              ("software engineering", "software engineer", "software development",
               "web development", "software", "swe", "sde")),
    Direction("security", "Security & privacy",
              ("cybersecurity", "cyber security", "computer security", "cryptography",
               "security", "privacy")),
    Direction("networking", "Networking",
              ("computer networks", "networking", "networks", "wireless", "iot",
               "internet of things")),
    Direction("robotics_cv", "Robotics & computer vision",
              ("computer vision", "autonomous vehicles", "autonomous driving", "robotics",
               "robots", "vision", "controls", "control systems")),
    Direction("hardware", "Circuits & chip design",
              ("chip design", "circuit design", "vlsi", "integrated circuits", "embedded systems",
               "circuits", "semiconductors", "semiconductor", "hardware")),
    Direction("signals", "Signal processing & communications",
              ("signal processing", "communications", "dsp", "signals", "audio")),
    Direction("power_energy", "Power & energy",
              ("power electronics", "power systems", "renewable energy", "power", "energy")),
    Direction("theory", "Algorithms & theory",
              ("theoretical computer science", "algorithms", "complexity theory", "cs theory",
               "theory")),
)

DIRECTION_LABELS: dict[str, str] = {item.key: item.label for item in DIRECTIONS}

# Longest alias first: "computer security" must win over "security", and
# "ai infra" over "ai".
_ALIASES: tuple[tuple[str, str], ...] = tuple(
    sorted(
        ((alias, item.key) for item in DIRECTIONS for alias in item.aliases),
        key=lambda pair: -len(pair[0]),
    )
)


def find_direction(text: str) -> str | None:
    """Return the direction named in free text, preferring specific phrases."""
    lowered = text.lower()
    for alias, key in _ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return key
    return None


def direction_label(key: str) -> str:
    return DIRECTION_LABELS.get(key, key.replace("_", " "))
