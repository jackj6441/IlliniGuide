"""Does an answer fit the question? True facts about the wrong thing.

``grounding`` finds false statements, and an answer that keeps one is not shown.
What is found here is worth one rewrite only: these are guesses about what the
student wants, and a true answer that misses it is still better than none.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence

from app.services.advisor.phrases import requirements
from app.services.advisor.planning import same_term_outside
from app.services.agent.toolbox import Toolbox
from app.services.rag.normalize import extract_course_ids

# A question about exactly the courses of the last answer.
AMONG_THEM = re.compile(
    r"\b(?:either|which|both|neither) of (?:those|these|them|the two(?! \w))\b|\bthe other one\b|\b(?:do|did|take|took|taking|doing) both\b|"
    r"\b(?:one|two|which) (?:out )?of the (?:two|three)\b|"
    r"\bwhich (?:one )?(?:matters more|is (?:harder|easier|better|more (?:useful|relevant|important))|has (?:the )?(?:better|higher|lower)|should (?:come|go) first)\b",
    re.I,
)
_LIGHT = re.compile(
    r"\b(?:light(?:er)?|easy|easier|easiest|chill|not too hard|gpa boost\w*|(?:raise|boost|bring up|fix) my gpa|high(?:er)? averages?)\b|轻松|好拿分|给分好|水课|别太难", re.I
)
_UNDERGRAD = re.compile(r"\b(?:freshman|sophomore|junior|senior|undergrad(?:uate)?|(?:1st|2nd|3rd|4th|first|second|third|fourth)[- ]year)\b|大[一二三四]", re.I)
_GRADUATE = re.compile(r"\b(?:5\d\d|500|grad|graduate|graduate[- ]level|ph\.?d|ms|m\.s\.|master'?s?|meng|mcs|research|thesis)\b|研究生|硕士|博士", re.I)
# "also have cs 225 and math 257": no question, only something to add to the last one.
_ADDS = re.compile(r"\b(?:i(?:'ve| have|'m| am| had| did| already| also| forgot| should have| haven't| didn't)|also (?:have|did|took|done)|forgot)\b|我(?:还|已经|其实|也|没)", re.I)
_ASKS = re.compile(r"[?？]|\b(?:what|which|how|when|who|where|why|can|could|should|would|is|are|does|give|show|plan|suggest|recommend|list|find|put|swap|make|tell|help|compare|want|need|rather|looking|please|lay)\b|什么|哪|怎么|吗|想|推荐|帮", re.I)
_CHANGES = re.compile(r"\b(?:does|would|will) (?:that|this|it) change (?:your answer|anything|that|things)\b", re.I)
LOW, LOWEST = 0.7, 0.9  # share of courses with a higher average
_PLAN_HEADING = re.compile(r"\W*(?:(?:Spring|Summer|Fall) 20\d\d|(?:Semester|Term) \d|(?:First|Second|Third|Fourth) semester)\b(?!.*\b(?:ECE|CS) \d{3})", re.I)
_PLAN_ROW = re.compile(r"\s*(?:[-*\u2022]|\d[.)])\s+(?!.*\balready\b)\W*(?:take\W+)?(?P<id>(?:ECE|CS|MATH|STAT|PHYS) \d{3})", re.I)


def adds_to(question: str, history: Sequence[str]) -> str | None:
    """The earlier question that this message completes or corrects."""
    if re.search(r"\bchange[ds]? (?:my mind|of plans?)\b|\binstead\b", question, re.I):
        return None
    if history and (_CHANGES.search(question) or (_ADDS.search(question) and not _ASKS.search(question))):
        return history[-1]
    return None


def misses(text: str, question: str, box: Toolbox, among: Sequence[str], answers: Sequence[str]) -> list[str]:
    found = []
    if strays := _strays(text, among, box):
        found.append(f"the question is only about {' and '.join(among)}; leave out {', '.join(strays)}")
    if answers and len(text) > 80 and difflib.SequenceMatcher(None, text, answers[-1], autojunk=False).ratio() > 0.9:
        found.append("it repeats your last answer; the student has said something new, so say what that changes, or that it changes nothing and why")
    # What it suggests: not what the student or an earlier answer brought up.
    old = box.catalog.expand([i for t in (box.said or question, *answers) for i in extract_course_ids(t)])
    new = [i for i in dict.fromkeys(extract_course_ids(text)) if i not in old and i not in box.done_set and box.catalog.get(i)]
    if new and _LIGHT.search(question) and not extract_course_ids(question):
        shares = [(item, box.catalog.share_with_higher_gpa(box.catalog.get(item)) or 0) for item in new[:3]]
        if hard := next(((i, s) for n, (i, s) in enumerate(shares) if s >= (LOWEST if n else LOW)), None):
            found.append(f"the student wants something easier, but {hard[1]:.0%} of courses have a higher average than {hard[0]}; search with sort gpa_high and suggest a course with a high average")
    found += _out_of_order(text, box)
    said = box.said or question
    if _UNDERGRAD.search(said) and not _GRADUATE.search(said) and (high := [i for i in new if i.split()[1] >= "500"]):
        found.append(f"the student is an undergraduate and did not ask for graduate courses; leave out {', '.join(high[:4])} and suggest 400-level or lower")
    return found


def _out_of_order(text: str, box: Toolbox) -> list[str]:
    """A written plan with a course before its prerequisite, or beside it."""
    finished, term, terms = set(box.done_set), None, []
    for line in text.splitlines():
        if _PLAN_HEADING.match(line):
            terms.append(term := [])
        elif term is not None and (row := _PLAN_ROW.match(line)):
            term += extract_course_ids(row["id"])
    found = []
    for number, term in enumerate(terms, 1):
        for item in term:
            course = box.catalog.get(item)
            unmet = [c for c in box.catalog.unmet(course, finished, term) if not same_term_outside(box.catalog, c)] if course and item not in finished else []
            if unmet:
                found.append(f"{item} in semester {number} of the plan still needs {requirements(unmet)}, in an earlier semester; use check_plan")
        finished |= box.catalog.expand(term)
    return found


def _strays(text: str, among: Sequence[str], box: Toolbox) -> list[str]:
    """Courses an answer brings in although the student asked about ``among``. Their prerequisites are fine."""
    courses = [box.catalog.get(i) for i in among]
    # After an answer about one course, "both" and "the other one" mean something said earlier.
    if len({min([c.course_id, *c.aliases]) for c in courses if c}) not in (2, 3):
        return []
    fine = box.catalog.expand([*among, *(i for c in courses if c for clause in c.clauses for i in clause.course_ids())]) | box.done_set
    return [i for i in dict.fromkeys(extract_course_ids(text)) if i not in fine and box.catalog.get(i)]
