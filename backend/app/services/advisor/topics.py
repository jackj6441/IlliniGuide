"""Specific subjects, narrower than the 13 career directions.

"Natural language processing" must find CS 447 and CS 546, not the general
AI list. Each topic has one pattern for the question and one for the catalog
text; a title match counts more than a mention in the description.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.advisor.catalog import CourseFacts
from app.services.tools.directions import DIRECTIONS

_LABELS = {item.key: item.label for item in DIRECTIONS}


@dataclass(frozen=True)
class Topic:
    key: str
    label: str
    asked: re.Pattern[str]
    course: re.Pattern[str]


def _topic(key: str, label: str, asked: str, course: str) -> Topic:
    return Topic(
        key,
        label,
        re.compile(rf"\b(?:{asked})\b", re.IGNORECASE),
        re.compile(rf"\b(?:{course})", re.IGNORECASE),
    )


# In order: the more specific topic comes first.
TOPICS: tuple[Topic, ...] = (
    _topic("nlp", "natural language processing", r"nlp|natural language(?: processing)?|language models?|llms?", r"natural language|models of language"),
    _topic("reinforcement", "reinforcement learning", r"reinforcement learning|rl", r"reinforcement learning"),
    _topic("deep_learning", "deep learning", r"deep learning|neural net(?:work)?s?", r"deep (?:reinforcement )?learning|deep neural"),
    _topic("computer_vision", "computer vision", r"computer vision|vision", r"computer vision"),
    _topic("image", "image processing", r"image processing|imaging|photography", r"image|imaging|photography"),
    _topic("robotics", "robotics", r"robots?|robotics|autonomous (?:vehicles?|driving|cars?)|self[- ]driving", r"robot|autonomous (?:vehicle|system)|safe autonomy"),
    _topic("machine_learning", "machine learning", r"machine learning|ml", r"machine learning|statistical learning"),
    _topic("coding_theory", "coding theory and error correction", r"error[- ]correct\w*(?: codes?| coding)?|channel coding|coding theory", r"coding theory|(?:forward|channel)[- ]error|channel coding|trellis|convolutional codes"),
    _topic("crypto", "cryptography", r"cryptography|crypto|encryption", r"cryptograph"),
    _topic("privacy", "privacy", r"(?:differential )?privacy(?:[- ]preserving)?", r"privacy|trustworthy"),
    _topic("security", "computer security", r"(?:cyber ?|computer )?security|hacking", r"(?:computer|cyber)?\s?security"),
    _topic("fault_tolerance", "fault tolerance and reliability", r"fault[- ]toleran\w+|reliability|dependab\w+", r"fault[- ]toleran|reliab|dependab"),
    _topic("hci", "human-computer interaction", r"hci|human[- ]computer interaction|user interfaces?|ui|ux|user experience", r"human-computer|user interface|user-centered|usability"),
    _topic("compilers", "compilers", r"compilers?", r"compiler"),
    _topic("prog_lang", "programming languages", r"programming languages?", r"programming language|progrmg lang"),
    _topic("operating_systems", "operating systems", r"operating systems?|os|kernels?", r"operating system|os (?:networking )?kernel"),
    _topic("distributed", "distributed systems", r"distributed (?:systems?|computing)|consensus|raft|paxos", r"distributed (?:system|algorithm|comput)"),
    _topic("cloud", "cloud computing", r"cloud(?: computing)?", r"cloud"),
    _topic("gpu", "GPU and parallel programming", r"gpus?|cuda|parallel (?:programming|computing|processing)|accelerators?|hpc|high[- ]performance computing", r"gpu|many-?core|many computation cores|parallel (?:progr|comput)|co-processor|accelerator"),
    _topic("networks", "computer networking", r"(?:computer )?networking|computer networks?|networks?|tcp|internet protocols?", r"(?:computer|cloud|wireless|communication|programmable) network|networking"),
    _topic("iot", "Internet of Things", r"iot|internet of things", r"internet of things|iot"),
    _topic("wireless", "wireless communication", r"wireless|5g|antennas?|\brf\b|radio", r"wireless|antenna|radio"),
    _topic("databases", "databases", r"databases?|sql|data management", r"database|data management"),
    _topic("data_mining", "data mining", r"data mining", r"data mining"),
    _topic("search", "information retrieval", r"information retrieval|search engines?", r"information retrieval|text information|search engine"),
    _topic("visualization", "data visualization", r"(?:data )?visuali[sz]ation", r"visualization"),
    _topic("graphics", "computer graphics", r"(?:computer )?graphics|rendering|animation", r"computer graphics"),
    _topic("games", "game development", r"(?:video )?games?(?: development| design)?", r"game develop|video game"),
    _topic("xr", "extended reality", r"vr|ar|xr|(?:virtual|augmented|extended) reality", r"(?:virtual|augmented|extended|mixed) reality"),
    _topic("software", "software engineering", r"software engineering|software testing", r"software engineering|software develop|software design"),
    _topic("web", "web development", r"web(?: development| programming| apps?)?|full[- ]stack|front[- ]?end", r"web (?:program|develop|app)"),
    _topic("quantum", "quantum computing and devices", r"quantum(?: computing| information| mechanics)?", r"quantum"),
    _topic("architecture", "computer architecture", r"computer (?:architecture|organization)|processors?|cpus?|microarchitecture", r"computer (?:architecture|organization|microarchitecture|system organization)|microprocessor"),
    _topic("vlsi", "VLSI and chip design", r"vlsi|chips?(?: design)?|asics?|integrated circuits?|ic design|fpgas?|verilog", r"vlsi|integrated circuit|ic design|chip|fpga|logic synthesis"),
    _topic("semiconductors", "semiconductor devices", r"semiconductors?|transistors?|fabrication|nanotech(?:nology)?", r"semicond|transistor|nanotech|ic device"),
    _topic("embedded", "embedded systems", r"embedded(?: systems?)?|microcontrollers?|real[- ]time systems?", r"embedded|real-time system"),
    _topic("audio", "audio and speech", r"audio|speech|music|acoustics?|sound", r"audio|speech|music|acoustic"),
    _topic("signals", "signal processing", r"(?:digital )?signal processing|dsp|signals?", r"signal processing|dsp"),
    _topic("communications", "communications", r"(?:digital )?communications?(?: systems?)?|information theory", r"(?:digital|optic|optical) communication|communications? (?:system|theory)|information theory|coding theory"),
    _topic("power", "power systems", r"power(?: systems?| electronics| grid| engineering)?|electric machin\w+|energy|renewables?", r"power (?:system|electronic|ckt|circuit)|electric machinery|electric energy|electromech|electricity"),
    _topic("controls", "control systems", r"controls?(?: systems?| theory)?", r"control (?:system|theory|of)|adaptive control|optimum control|geometric control"),
    _topic("optics", "optics and photonics", r"optics|optical|photonics?|lasers?|leds?", r"optic|photonic|laser"),
    _topic("em", "electromagnetics", r"electromagnetics?|em fields?|microwaves?", r"electromagnetic|fields and waves|em waves|microwave"),
    _topic("bio", "biomedical and bioinformatics", r"bio\w*|medical|neural (?:interfaces?|engineering)", r"bio|medical|neural (?:interface|circuit)|genom"),
    _topic("probability", "probability and statistics", r"probability|statistics|stats", r"probability|statistic"),
    _topic("algorithms", "algorithms", r"algorithms?", r"algorithm"),
    _topic("theory", "theory of computation", r"(?:complexity|computation(?:al)?) theory|theory of computation|theoretical cs", r"computational complexity|models of computation"),
    _topic("verification", "formal verification", r"(?:formal |program |hardware )?verification|formal methods", r"verification|formal software"),
    _topic("optimization", "optimization", r"optimi[sz]ation", r"optimi[sz]"),
    _topic("numerical", "numerical methods", r"numerical (?:methods?|analysis)|scientific computing", r"numerical"),
    _topic("ethics", "ethics", r"ethics|ethical|law|policy", r"ethic|law and policy"),
    _topic("data_science", "data science", r"data science", r"data science"),
    _topic("hardware", "hardware", r"hardware", r"hardware|vlsi|embedded gpu"),
    _topic("ai", "artificial intelligence", r"ai|artificial intelligence", r"artificial intelligence"),
)
_BY_KEY = {item.key: item for item in TOPICS}
_HIDDEN_BY = {
    # "machine learning" inside "reinforcement learning", and the like.
    "deep_learning": {"machine_learning"},
    "ai": {"machine_learning"},
}


def find_topics(text: str) -> list[str]:
    """Topics named in the text, in the order they appear. A phrase used by
    one topic is not matched again by a broader one."""
    found: list[tuple[int, str]] = []
    rest = text
    for topic in TOPICS:
        if match := topic.asked.search(rest):
            found.append((match.start(), topic.key))
            rest = f"{rest[:match.start()]}{'#' * len(match.group())}{rest[match.end():]}"
    return [key for _, key in sorted(found)]


def topic_label(key: str) -> str:
    return _BY_KEY[key].label if key in _BY_KEY else _LABELS.get(key, key.replace("_", " "))


def topic_score(course: CourseFacts, key: str) -> float:
    topic = _BY_KEY.get(key)
    return _text_score(course, topic.course) if topic else 0.0


def word_score(course: CourseFacts, words: list[str]) -> float:
    """Every word must occur; used for subjects without a topic entry."""
    scores = [_text_score(course, re.compile(rf"\b{re.escape(word)}", re.I)) for word in words]
    return min(scores) if scores else 0.0


def _text_score(course: CourseFacts, pattern: re.Pattern[str]) -> float:
    mentions = len(pattern.findall(course.description))
    return (3.0 if pattern.search(course.title) else 0.0) + min(mentions, 3) * 0.5
