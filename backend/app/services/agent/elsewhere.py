"""Courses a student took at another school, by the name of the subject.

"In my home university I completed Signals and Systems and Probability" names
no UIUC course, so every tool answered as if the student had finished nothing,
and an MS student was sent to ECE 110. Code finds the subjects, the LLM decides
together with the course ids whether the student completed them (see
``course_history``), and the answer says that the department decides on credit.
"""

from __future__ import annotations

import re

# Common course titles, with what students call them, and the UIUC course that covers the subject.
_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    ("Signals and Systems", "ECE 210", r"signals?(?: and| &|,)? systems?|\bsignals\b(?! processing)|信号与系统"),
    ("Digital Signal Processing", "ECE 310", r"digital signal processing|\bdsp\b|数字信号处理"),
    ("Probability", "ECE 313", r"\bprob(?:ability)?\b|概率"),
    ("Linear Algebra", "MATH 257", r"\blin(?:ear)? ?alg(?:ebra)?\b|线性代数|线代"),
    ("Differential Equations", "MATH 285", r"differential equations?|\bdiff ?eqs?\b|\bodes?\b|微分方程"),
    ("Discrete Mathematics", "CS 173", r"discrete (?:math\w*|structures?)|离散数学"),
    ("Data Structures", "CS 225", r"data structures?|\bdsa\b|数据结构"),
    ("Algorithms", "CS 374", r"\balgo?r?i?thms?\b|\balgos?\b|\bdsa\b|算法"),
    ("Computer Architecture", "CS 233", r"\bcomp(?:uter)? ?(?:arch(?:itecture)?|org(?:ani[sz]ation)?)\b|计算机(?:体系结构|组成(?:原理)?)|计组"),
    ("Operating Systems", "CS 341", r"operating systems?|\bos\b|操作系统"),
    ("Computer Networks", "CS 438", r"(?<!neural )\bnetwork(?:s|ing)\b|计算机网络|计网"),
    ("Databases", "CS 411", r"\b(?:databases?|dbms|db class|db course)\b|数据库"),
    ("Compilers", "CS 426", r"compilers?|编译原理"),
    ("Machine Learning", "CS 446", r"machine learning|\bml\b|机器学习"),
    ("Circuits", "ECE 205", r"\bcircuits?\b|电路"),
    # Not "E&M" or electromagnetism: that is the second physics course.
    ("Electromagnetics", "ECE 329", r"electromagnetics|(?:electromagnetic|\bem) (?:fields?|waves?|theory)|电磁场"),
    ("Semiconductor Devices", "ECE 340", r"semiconductors?\b|(?:solid[- ]state|microelectronic) (?:devices?|electronics)|半导体"),
    ("Control Systems", "ECE 486", r"\bcontrols?(?= (?:systems?|theory|class|course|engineering)\b|[.,;]|$)|(?:feedback|automatic|classical|modern) controls?\b|自动控制|自控|控制理论"),
)
_PATTERNS = tuple((name, item, re.compile(pattern, re.I)) for name, item, pattern in _SUBJECTS)
EQUIVALENT = {name: item for name, item, _ in _SUBJECTS}

# Without one of these a subject is an interest, and asking the model costs a second.
# Wide on purpose: this only nominates, the model decides.
_STUDIED = re.compile(
    r"\b(?:took|taken|did|done|had|have|completed?|finished|passed|studied|covered|learn(?:ed|t)|offered|was my|"
    r"equivalents?|background|transfer(?:red|ring)?|credits?|undergrad\w*|bachelor\w*|(?:home|previous|old|last|another|other) (?:uni\w*|school|college|institution))\b"
    r"|学过|修过|上过|修完|学完|上完|本科",
    re.I,
)


def subjects_named(said: str) -> list[str]:
    """Subjects the student may have completed: named, next to words about having studied."""
    if not _STUDIED.search(said):
        return []
    return [name for name, _, pattern in _PATTERNS if pattern.search(said)]


def note(counted: dict[str, str]) -> str:
    """For the LLM: what is assumed, and that it is an assumption. ``counted`` maps a UIUC course to the subject."""
    pairs = ", ".join(f"{subject} = {item}" for item, subject in counted.items())
    return (
        f"The student completed these subjects, probably at another school; count them as the UIUC course: {pairs}. "
        "Don't say they took the UIUC course. Say once that the department decides whether the credit counts."
    )
