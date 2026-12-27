"""Check an LLM answer against the catalog before a student sees it.

The model writes the sentences, so it can also write a wrong fact. These can
be checked exactly: which courses appear in the evidence, their titles and
GPAs, which of two numbers is higher, "X is a prerequisite for Y", and whether
this student can take a course now. Opinions and wording are not checked.
"""

from __future__ import annotations

import re

from app.services.advisor.catalog import CourseFacts
from app.services.advisor.phrases import LETTERS, MATH_TOPICS, math_topic, requirements
from app.services.agent.background import next_term
from app.services.agent.toolbox import Toolbox
from app.services.rag.normalize import extract_course_ids

_GPA = re.compile(r"(?<![\d.])([0-4]\.\d{1,2})(?!\d|\.\d)")
_SPLIT = re.compile(r"\n+|(?<=[.!?。！？])\s+")
_CAN = re.compile(
    r"\byou(?:'re| are)? (?:can (?:already )?take|already meet|meet|already have|have) (?:it |this |all |the )?(?:now|right now|next semester|.{0,30}prerequisites?)"
    r"|\byou(?:'re| are) (?:eligible|ready) (?:for|to take)|\bopen to you (?:now|right now)",
    re.I,
)
# "Take it next semester" is only good advice when the student can.
_ADVISES = re.compile(
    r"\b(?:you should take|i'd (?:take|start with|go with|pick)|i(?: would)? recommend(?: taking)?|start with|(?:^|\W)take) it\b(?=.{0,60}\b(?:now|next (?:semester|term)|this (?:semester|term|spring|fall)|first)\b)", re.I)
# Not about the one course just named: "this plan ensures you meet all prerequisites".
_SEVERAL = re.compile(r"\b(?:plan|schedule|courses|classes|labs|these|those|both|each|make sure)\b", re.I)
_NO_PREREQUISITES = re.compile(r"\b(?:no|without(?: any)?|(?:has|have) no|(?:doesn't|does not) (?:have|list|need|require)(?: any)?) (?:listed |required |formal |strict |course )?prerequisites?\b", re.I)
_HEDGED = re.compile(r"\b(?:make sure|be sure|ensure|if|once|after|unless|until|when|not|can't|cannot|don't|need|needs|missing|except|then|still|compared|than)\b", re.I)


_LIMIT = re.compile(r"\b(?:above|below|under|over|between|at least|at most)\b", re.I)
_COMPLETED = re.compile(r"\byou(?:'ve| have) (?:already )?(?:completed|taken|finished|passed) it\b|\byou (?:already )?(?:completed|took|finished|passed) it\b", re.I)
_OTHER_NUMBER = re.compile(r"(?<![\d.,])[1-5]\d\d(?![\d,]|\.\d| (?:students|people))")
_TITLE = re.compile(r"\b((?:ECE|CS) \d{3})\W{0,4}(?::|\(|–|—|-)\s*\W{0,2}([A-Z][A-Za-z&,'/ -]{5,80})")
# Only the ids in a row are claimed: "for CS 225, which leads to ECE 391" says nothing about ECE 391.
_PREREQ_OF = re.compile(r"\bprerequisites? (?:for|of|to) (?:both |either )?((?:ECE|CS) \d{3}(?:(?:, (?:and |or )?| and | or | ?/ ?)(?:ECE|CS) \d{3})*)", re.I)
# "It averages 3.46, which is below a B+ (3.3)", "gentler, with 3.27 compared to 3.33".
_MORE = "higher|above|better|gentler|kinder|easier"
_LESS = "lower|below|worse|harder|tougher"
_NUMBER = r"([0-4]\.\d{1,2})(?!\d)"
_WITHIN = r"(?:(?!\b(?:and|but|while|others?)\b)[^\d;,.])"  # still the same comparison
_COMPARES = (
    re.compile(rf"{_NUMBER}{_WITHIN}{{0,30}}?\b({_MORE}|{_LESS})\b{_WITHIN}{{0,45}}?{_NUMBER}", re.I),
    re.compile(rf"\b({_MORE}|{_LESS})\b[^\d;.]{{0,60}}?{_NUMBER}[^\d;.]{{0,20}}?\b(?:than|compared (?:to|with)|while)\b[^\d;,.]{{0,40}}?{_NUMBER}", re.I),
)
_LETTER = re.compile(r"\b(above|below) an? ([ABC][+-]?)(?![\w+-])(?! \()")
# The same for two courses without their numbers, checked against the catalog.
_COMPARES_COURSES = re.compile(rf"((?:ECE|CS) \d{{3}})[^.;]{{0,60}}?\b({_MORE}|{_LESS})\b[^.;]{{0,50}}?\b(?:than|compared (?:to|with))\b[^.;]{{0,20}}?((?:ECE|CS) \d{{3}})", re.I)
_ABOUT_GRADES = re.compile(r"\b(?:grades?|graded|grading|GPA)\b", re.I)
_ONE_TERM = re.compile(r"\b(?:spring|summer|fall|terms?|semesters?)\b", re.I)
# "MATH 221 to fulfill the discrete math requirement"; "and" starts another item.
_TOPIC = rf"(?P<topic>{'|'.join(MATH_TOPICS)})"
_COUNTS_AS = (
    re.compile(rf"\b(?P<id>[A-Z]{{2,4}} \d{{3}})\b(?!, )(?:(?!\band\b|[A-Z]{{2,4}} \d{{3}})[^.;:]| or [A-Z]{{2,4}} \d{{3}}){{0,70}}?{_TOPIC}", re.I),
    re.compile(rf"{_TOPIC} requirement, (?:consider |try )?(?:take|taking) (?P<id>[A-Z]{{2,4}} \d{{3}})", re.I),
)
_NOT = re.compile(r"\b(?:not|isn't|no|never|neither)\b|n't\b", re.I)


def problems_in(answer: str, box: Toolbox, evidence: str) -> list[str]:
    """What is wrong, in words the model can act on. Empty when it is sound."""
    found: list[str] = ["it holds a broken character; write that word again"] if "\ufffd" in answer else []
    known = set(extract_course_ids(evidence)) | set(box.shown) | box.done_set
    for item in dict.fromkeys(extract_course_ids(answer)):
        if item not in known:
            found.append(f"{item} was not returned by any tool; look it up or leave it out")
    numbers = set(_GPA.findall(evidence))
    topic: CourseFacts | None = None
    before: list[str] = []
    for sentence in filter(None, _SPLIT.split(answer)):
        ids = extract_course_ids(sentence)
        # "CS 423 is a solid option. You have the prerequisites."
        if ids:
            topic = None if _HEDGED.search(sentence) and not _CAN.search(sentence) else _one_course(ids, box)
        elif _SEVERAL.search(sentence):
            topic = None
        # "ECE 538 fits best. It averages 3.79 and requires ECE 340."
        found += _wrong_gpas(sentence, [*before, *ids] if _ABOUT_THE_LAST.match(sentence) else ids, box, numbers)
        before = ids or before
        found += _wrong_no_delay(sentence, ids, box)
        if (who := _YOU_ARE.search(sentence)) and box.said is not None and who["who"].lower()[:8] not in box.said.lower():
            found.append(f"the student never said they are {who['who']}")
        found += _wrong_eligibility(sentence, topic, box)
        found += _wrong_no_prerequisites(sentence, topic)
        found += _wrong_comparisons(sentence)
        found += _wrong_course_comparison(sentence, box)
        found += _wrong_topics(sentence, box)
        found += _wrong_titles(sentence, box)
        found += _wrong_prerequisites(sentence, box)
        found += _planned_too_early(sentence, box)
        found += _never_done(sentence, box)
        found += _invented(sentence, ids, box)
    found += _outside_the_limit(answer, box)
    found += _past_terms(answer, evidence, next_term(box.today))
    if _BARE_REFUSAL.fullmatch(answer):
        found.append("it only refuses; say what the catalog does not hold, what it does say about the course, and where the student can ask")
    if _PROMISE.search(answer):
        found.append("it ends by promising to look something up; the student gets no second message, so give the result now")
    return list(dict.fromkeys(found))


_ABOUT_THE_LAST = re.compile(r"\W*(?:it|its|this|the course)\b", re.I)
# "Let me find some lighter options for you." and nothing after it.
_PROMISE = re.compile(r"(?:^|[.!?:]\s+|\n)\W*(?:let me|i['\u2019]ll|i will) (?:find|look|check|search|see|get)\b(?! (?:me )?know)[^\n?]*$", re.I)
# "Pushing CS 173 back won't delay anything important."
_NO_DELAY = re.compile(
    r"\b(?:nothing (?:\w+ )?(?:gets?|is|will be|would be) (?:pushed|delayed|blocked|affected)|"
    r"(?:won['\u2019]?t|will not|wouldn['\u2019]?t|doesn['\u2019]?t|does not) (?:really )?(?:delay|block|push back|hold up|affect) (?:anything|any|other|your other)|"
    r"without (?:delaying|affecting|blocking) (?:anything|any|other))\b", re.I)
_YOU_ARE = re.compile(r"(?<!\bif )\byou(?:['\u2019]re| are) an? (?P<who>undergrad(?:uate)?|grad(?:uate)? student|freshman|sophomore|junior|senior)\b(?! (?:who|level|course|thesis|design))", re.I)
_BARE_REFUSAL = re.compile(r"\W*(?:(?:i['\u2019]?m |i am )?sorry\W+(?:but )?)?i (?:can['\u2019]?t|cannot|can not) (?:help|assist|answer)\b[^.!]{0,30}[.!]?\s*", re.I)
_TERM = re.compile(r"\b(Spring|Summer|Fall)(?: of)? (20\d\d)\b")
_SEASONS = ("Spring", "Summer", "Fall")
_PLANS = re.compile(r"\b(?:earliest|eligible|take|taking|complet\w+|finish\w*|enroll(?:ing)?|semester \d)\b", re.I)
_RECORDS = re.compile(r"\b(?:average\w*|GPA|offered|taught|students|grades?|you took|you completed|you finished)\b", re.I)
_HOURS_A_WEEK = re.compile(r"\b(\d+)(?:\s*(?:-|\u2013|to)\s*(\d+))?\+? (?:hours?|hrs?)(?: of \w+)? (?:a|per|each|every) week\b", re.I)
_TWO_MAJORS = re.compile(r"\b(?:double|dual)[- ]?(?:major\w*|degrees?)\b[^.]{0,60}\b(?:allowed|possible|permitted|common)\b|\byou can (?:double|dual)[- ]major\b", re.I)
_UNSURE = re.compile(r"\b(?:whether|if|can['\u2019]?t|cannot|don['\u2019]?t|not|no|ask|advisor)\b", re.I)
_LOW_SO_EASY = re.compile(r"\blow(?:er)?\b[^.;,]{0,20}\b(?:GPA|average)\b[^.;]{0,50}\b(?:easy|easier|gentler?|manageable)\b", re.I)


_SEATS = re.compile(r"\b(?:open|available|free) seats?\b", re.I)
_NO_DATA = re.compile(r"\b(?:no|not|cannot|can['\u2019]?t|don['\u2019]?t|doesn['\u2019]?t)\b[^.;]{0,40}\b(?:data|information|access|see|show|know|tell|say|confirm|check|have (?:any )?(?:real|live|current))|\bcheck\b", re.I)
_HAS_DONE = re.compile(
    r"\byou(?:['\u2019]ve| have) (?:already )?(?:completed|taken|finished|passed) (?:\w+ ){0,2}?\**(?P<a>(?:ECE|CS) \d{3})|(?P<b>(?:ECE|CS) \d{3})(?:\**:[^()\n]{0,60}|\**) ?\(already (?:completed|taken|done)", re.I
)


def _never_done(sentence: str, box: Toolbox) -> list[str]:
    """"ECE 512 needs ECE 511 (already completed)", to a student who has not taken it."""
    if re.search(r"\b(?:if|once|after|when|unless|until|assuming)\b", sentence, re.I):
        return []
    ids = [extract_course_ids(m["a"] or m["b"])[0] for m in _HAS_DONE.finditer(sentence)]
    return [f"the student did not say they completed {i}" for i in ids if i not in box.done_set]


def _planned_too_early(sentence: str, box: Toolbox) -> list[str]:
    """In December: "the earliest you can take it is Fall" of the year that is ending."""
    if not _PLANS.search(sentence) or _RECORDS.search(sentence):
        return []
    season, year = next_term(box.today)
    early = [f"{s} {y}" for s, y in dict.fromkeys(_TERM.findall(sentence)) if (int(y), _SEASONS.index(s)) < (year, _SEASONS.index(season))]
    return [f"{' and '.join(early)} can't be planned any more; the next semester is {season} {year}"] if early else []


def _invented(sentence: str, ids: list[str], box: Toolbox) -> list[str]:
    """Claims about things the catalog does not hold, and one that turns a number round."""
    found = []
    if (hours := _HOURS_A_WEEK.search(sentence)) and not all(n in (box.said or "") for n in hours.groups() if n):
        found.append("there is no data on hours per week; leave that number out and say so")
    found += [f"the student never asked to avoid {topic}" for topic in box.not_avoided if re.search(rf"\b(?:avoid\w*|without|skip\w*|excluding) {re.escape(topic)}", sentence, re.I)]
    if _SEATS.search(sentence) and not _NO_DATA.search(sentence):
        found.append("there is no data on open seats; say so")
    if _TWO_MAJORS.search(sentence) and not _UNSURE.search(sentence):
        found.append("the catalog has no rules about double majors; say that an academic advisor can tell")
    if len(set(ids)) < 2 and _LOW_SO_EASY.search(sentence) and not _HEDGED.search(sentence):
        found.append("a low average GPA means a harder course, not an easier one")
    return found


def _wrong_no_delay(sentence: str, ids: list[str], box: Toolbox) -> list[str]:
    if not ids or not _NO_DELAY.search(sentence):
        return []
    waiting = {i: [c.course_id for c in box.catalog.dependents(i) if c.is_ordinary and not c.is_dormant][:5] for i in dict.fromkeys(ids) if box.catalog.get(i) and i not in box.done_set}
    if not waiting or not all(waiting.values()):  # it may be about the one nothing waits for
        return []
    item, courses = list(waiting.items())[-1]
    return [f"taking {item} later does delay the courses that need it, such as {', '.join(courses)}"]


def _past_terms(answer: str, evidence: str, coming: tuple[str, int]) -> list[str]:
    """Past semesters no tool named: a plan that starts in Fall 2024."""
    known = set(_TERM.findall(evidence))
    past = [f"{s} {y}" for s, y in dict.fromkeys(_TERM.findall(answer)) if (s, y) not in known and (int(y), _SEASONS.index(s)) < (coming[1], _SEASONS.index(coming[0]))]
    return [f"{' and '.join(past)} is in the past and in no tool result; the next semester to plan is {coming[0]} {coming[1]}"] if past else []


# "Courses with an average GPA over 3.5:" and then a list.
_GPA_LIMIT = re.compile(
    r"(?:average|GPA)\w*(?: \w+){0,2} (?:(?P<low>over|above|at least|higher than|greater than)|(?P<high>under|below|at most|lower than|less than)) \**(?P<n>[1-4]\.\d+|[34])\b", re.I
)
_NOT_WITHIN = re.compile(r"\b(?:no|none|not|n't|closest|just|slightly|almost|nearly|near|but|however|although|though|other|others|instead|while)\b", re.I)


def _outside_the_limit(answer: str, box: Toolbox) -> list[str]:
    """Courses listed under a heading that states a GPA limit they do not meet."""
    wrong, limit = [], None
    for line in filter(str.strip, answer.splitlines()):
        item = re.match(r"\s*(?:[-*•]|\d+[.)])\s", line)
        if not item:
            limit = None if _NOT_WITHIN.search(line) or not line.rstrip(" *").endswith((":", ".")) else _GPA_LIMIT.search(line)
            continue
        course = next((c for i in extract_course_ids(line)[:1] if (c := box.catalog.get(i))), None)
        if limit is None or course is None or course.gpa is None or _NOT_WITHIN.search(line):
            continue
        bound = float(limit["n"])
        if course.gpa < bound - 0.005 if limit["low"] else course.gpa > bound + 0.005:
            wrong.append(f"{course.course_id} averages {course.gpa:.2f}, so it does not belong under \"{limit.group().strip()}\"")
    return wrong


def _wrong_gpas(sentence: str, ids: list[str], box: Toolbox, evidence: set[str]) -> list[str]:
    wrong = []
    facts = [c for i in ids if (c := box.catalog.get(i))]
    own = {f"{value:.2f}" for c in facts for value in [c.gpa, *(t.gpa for t in c.terms)] if value is not None}
    for number in _GPA.findall(sentence):
        if number in evidence and (not facts or number in own or len(number) < 4):
            continue
        if number in own or _is_rounded(number, own):
            continue
        if number not in evidence and len(number) == 3 and (_is_rounded(number, evidence) or _LIMIT.search(sentence)):
            continue  # "around 3.3", "never above 3.5"
        if number not in evidence:
            wrong.append(f"the number {number} is in no tool result")
        elif len(facts) == 1 and not _OTHER_NUMBER.search(re.sub(r"(?:ECE|CS) \d{3}", "", sentence)):
            real = f"{facts[0].gpa:.2f}" if facts[0].gpa is not None else "not published"
            if re.search(r"gpa|average|grade", sentence, re.I) and not re.search(r"\b(?:above|below|under|over|than|least|vs|versus|compared|while|higher|lower)\b", sentence, re.I):
                wrong.append(f"{number} is not a GPA of {facts[0].course_id}; its average is {real}")
    return wrong


def _wrong_comparisons(sentence: str) -> list[str]:
    # The digits of course ids and years are not the numbers compared.
    plain = re.sub(r"\b(?:[A-Z]{2,5} \d{3}|(?:19|20)\d\d)\b", "it", sentence).replace(", which", " which")
    plain = _LETTER.sub(lambda m: f"{m[1]} {LETTERS[m[2]]:.2f}", plain)
    wrong = []
    for pattern in _COMPARES:
        for match in pattern.finditer(plain):
            if _NOT.search(plain[max(match.start() - 15, 0) : match.end()]):
                continue
            word = next(g for g in match.groups() if not g[0].isdigit()).lower()
            first, second = (g for g in match.groups() if g[0].isdigit())
            high, low = (first, second) if word in _MORE.split("|") else (second, first)
            if float(high) <= float(low):
                relation = "equal to" if float(high) == float(low) else "above" if high == second else "below"
                wrong.append(f'"{word}" is wrong for {first} and {second}: {first} is {relation} {second}')
    return wrong


def _wrong_course_comparison(sentence: str, box: Toolbox) -> list[str]:
    match = _COMPARES_COURSES.search(sentence.replace("*", ""))
    if match is None or _NOT.search(match[0]) or not _ABOUT_GRADES.search(sentence) or _ONE_TERM.search(sentence):
        return []
    first, second = (box.catalog.get(match[n].upper()) for n in (1, 3))
    if first is None or second is None or first.gpa is None or second.gpa is None:
        return []
    higher = f"{first.gpa:.2f}" > f"{second.gpa:.2f}"
    lower = f"{first.gpa:.2f}" < f"{second.gpa:.2f}"
    if higher if match[2].lower() in _MORE.split("|") else lower:
        return []
    return [f'"{match[2]}" is wrong: {first.course_id} averages {first.gpa:.2f} and {second.course_id} {second.gpa:.2f}; the higher average is the easier grade']


def _wrong_topics(sentence: str, box: Toolbox) -> list[str]:
    """A course said to cover a requirement that no prerequisite list accepts it for."""
    plain = sentence.replace("*", "")
    wrong = []
    for pattern in _COUNTS_AS:
        for match in pattern.finditer(plain):
            item, topic = match["id"], match["topic"].lower()
            accepted = {i for c in box.catalog.courses.values() for clause in c.clauses if math_topic(clause) == topic for i in clause.course_ids()}
            if item.split()[0] in ("ECE", "CS") or item in accepted or re.search(r"\bnot\W+(?:\w+\W+){0,3}$", match[0][: -len(topic)]):
                continue
            wrong.append(f"{item} does not count as {topic}; {MATH_TOPICS[topic]} does")
    return wrong


def _is_rounded(number: str, own: set[str]) -> bool:
    return len(number) == 3 and any(f"{float(item):.1f}" == number for item in own)


def _one_course(ids: list[str], box: Toolbox) -> CourseFacts | None:
    """The course a sentence is about; "CS 425 / ECE 428" is one course."""
    course = box.catalog.get(ids[0])
    return course if course and set(ids) <= {course.course_id, *course.aliases} else None


def _wrong_eligibility(sentence: str, course: CourseFacts | None, box: Toolbox) -> list[str]:
    if course is None or course.course_id in box.done_set or _HEDGED.search(sentence):
        return []
    plain = re.sub(r"\**(?:ECE|CS) \d{3}\**(?: / \**(?:ECE|CS) \d{3}\**)?", "it", sentence)
    if _COMPLETED.search(plain):
        return [f"the student did not say they completed {course.course_id}"]
    if not (_CAN.search(plain) or _ADVISES.search(plain)) or not (unmet := box.catalog.unmet(course, box.done_set)):
        return []
    return [f"the student can't take {course.course_id} yet: it still needs {requirements(unmet)}"]


def _wrong_no_prerequisites(sentence: str, course: CourseFacts | None) -> list[str]:
    claim = _NO_PREREQUISITES.search(sentence)
    if course is None or not course.clauses or not claim or extract_course_ids(sentence[claim.end():]):
        return []
    return [f"{course.course_id} has prerequisites: {requirements(course.clauses)}"]


def _words(text: str) -> set[str]:
    """Word starts, so "Programming" matches the catalog's "Progrmg"."""
    return {w[:4].lower() for w in re.findall(r"[A-Za-z]{3,}", text)} - {"and", "the", "for", "with", "intr"}


def _wrong_titles(sentence: str, box: Toolbox) -> list[str]:
    wrong = []
    for course_id, written in _TITLE.findall(sentence):
        course = box.catalog.get(course_id)
        words = _words(written)
        # Only text in Title Case can be meant as a title.
        capitals = sum(w[0].isupper() for w in written.split() if len(w) > 3)
        if course is None or len(words) < 2 or capitals < 2:
            continue
        if not words & _words(f"{course.title} {course.description}"):
            wrong.append(f"{course_id} is called {course.title}, not {written.strip()}")
        elif not words & _words(course.title) and capitals >= len([w for w in written.split() if len(w) > 3]):
            wrong.append(f"{course_id} is called {course.title}, not {written.strip()}")
    return wrong


def _wrong_prerequisites(sentence: str, box: Toolbox) -> list[str]:
    sentence = sentence.replace("*", "")
    match = _PREREQ_OF.search(sentence)
    if match is None or _NOT.search(sentence):
        return []
    before = extract_course_ids(sentence[: match.start()])
    targets = [c for i in extract_course_ids(match[1]) if i not in before and (c := box.catalog.get(i))]
    if len(before) != 1:
        return []
    names = box.catalog.expand(before)
    return [
        f"{before[0]} is not a listed prerequisite of {c.course_id}, which needs {requirements(c.clauses) or 'nothing listed'}"
        for c in targets if not any(names & clause.course_ids() for clause in c.clauses)
    ]
