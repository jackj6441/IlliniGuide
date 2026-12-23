"""Turn one message into a ``Turn``: tidy text, courses, references, limits."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from app.services.advisor.catalog import Catalog
from app.services.advisor.context import ConversationContext, Selection
from app.services.advisor.topics import find_topics
from app.services.rag.normalize import extract_course_ids, find_course_mentions
from app.services.tools.course_mentions import classify_course_mentions

_I = re.IGNORECASE
# How students type. Longer forms first.
_TIDY: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, _I), value)
    for pattern, value in (
        (r"[’`]", "'"),
        (r"\b(?:what's|whats|wats|wat's)\b", "what is"),
        (r"\bwat\b", "what"),
        (r"\bu\b", "you"),
        (r"\bn\b(?=\s)", "and"),
        (r"\bbtwn\b", "between"),
        (r"\bdiff\b", "difference"),
        (r"\bw/o\b", "without"),
        (r"\bw(?:/|\b)\s*(?=\w)", "with "),
        (r"\bsem(s?)\b", r"semester\1"),
        (r"\bhrs?\b", "hours"),
        (r"\bcalc\b", "calculus"),
        (r"\b(?:gonna|gunna)\b", "going to"),
        (r"\b(?:rn|lol|lmao|tbh|ngl|pls|plz|please|tho|though|btw)\b", " "),
        (r"\bprereqs?\b|\bpre-?reqs?\b|\bprerequsites?\b|\bprerequisits?\b", "prerequisites"),
        (r"\bive\b", "i've"),
        (r"\bim\b", "i'm"),
        (r"\b(have|had|has|did|do|does|is|are|was|ca|wo|could|should|would)nt\b", r"\1n't"),
        (r"\b(?:chill|light|laid[- ]back|gpa boosters?|easy a'?s?)\b", "easy"),
        (r"\btwo\b", "2"),
        (r"\bthree\b", "3"),
        (r"\bfour\b", "4"),
        (r"\s+", " "),
    )
)
# Enough Chinese to understand common questions; answers stay in English.
_CJK = re.compile(r"[\u3400-\u9fff]")
_CHINESE: tuple[tuple[str, str], ...] = (
    ("没学过", " never "), ("没有学过", " never "), ("没上过", " haven't taken "), ("没修过", " haven't taken "), ("大一", " freshman "),
    ("硕士", " master's student "), ("研究生", " graduate student "), ("博士", " phd "), ("编程", " programming "), ("写代码", " coding "),
    ("内容", " what is it about "), ("平均分", " average GPA "), ("多少人", " how many students "), ("人数", " how many students "),
    ("一起上", " take together "), ("同时上", " take at the same time "), ("同时", " at the same time "), ("有用", " useful "),
    ("先上", " take first "), ("选课", " choose courses "), ("实习", " internship "), ("找工作", " job "), ("数学", " math "),
    ("先修课", " prerequisites "), ("先修", " prerequisites "), ("前置课", " prerequisites "),
    ("有什么区别", " what is the difference "), ("区别", " difference "), ("比较", " compare "),
    ("自然语言处理", " natural language processing "), ("计算机视觉", " computer vision "),
    ("机器学习", " machine learning "), ("深度学习", " deep learning "),
    ("强化学习", " reinforcement learning "), ("人工智能", " artificial intelligence "),
    ("操作系统", " operating systems "), ("分布式", " distributed systems "),
    ("数据库", " databases "), ("计算机网络", " computer networks "), ("网络安全", " computer security "),
    ("网络", " networking "), ("安全", " security "), ("编译", " compilers "), ("密码", " cryptography "),
    ("芯片", " chip design "), ("电路", " integrated circuits "), ("半导体", " semiconductors "),
    ("信号处理", " signal processing "), ("机器人", " robotics "), ("图形", " computer graphics "),
    ("量子", " quantum "), ("并行", " parallel programming "), ("算法", " algorithms "),
    ("体系结构", " computer architecture "), ("电力", " power systems "), ("控制", " control systems "),
    ("数据科学", " data science "), ("数据挖掘", " data mining "), ("软件工程", " software engineering "),
    ("最难", " hardest "), ("更难", " harder "), ("难不难", " is it hard "), ("难", " hard "),
    ("最简单", " easiest "), ("最容易", " easiest "), ("简单", " easy "), ("容易", " easy "),
    ("推荐", " recommend courses "), ("规划", " plan "), ("计划", " plan "),
    ("学分", " credits "), ("平均绩点", " average GPA "), ("绩点", " GPA "), ("给分", " GPA "),
    ("可以上", " can I take "), ("能上", " can I take "), ("可以选", " can I take "), ("能选", " can I take "),
    ("学过", " I've taken "), ("修过", " I've taken "), ("上过", " I've taken "), ("修完", " I've taken "),
    ("下学期", " next semester "), ("这学期", " this semester "), ("春季", " spring "), ("秋季", " fall "),
    ("夏季", " summer "), ("暑假", " summer "), ("年", " "), ("学期", " semesters "), ("两个", " 2 "),
    ("什么时候开", " when is it offered "), ("谁教", " who teaches "), ("教授", " professor "),
    ("作业量", " workload "), ("有哪些课", " which courses "), ("哪些课", " which courses "),
    ("什么课", " which courses "), ("课程", " courses "), ("讲什么", " what is it about "),
    ("是什么", " what is "), ("想学", " I want to learn "), ("你好", " hello "), ("谢谢", " thanks "),
    ("哪个", " which one "), ("和", " and "), ("或", " or "), ("？", "? "), ("，", ", "), ("。", ". "),
)
CHINESE_NOTE = "（我能看懂常见的中文问题，但课程资料是英文的，所以用英文回答。）"

# "take 385", "worse than 210": a number alone borrows a subject.
_BARE_NUMBER = re.compile(
    r"(?<![\w$.,/-])([1-5]\d\d)\b(?!\s*[-+%]|\s*(?:level|students?|credits?|hours?|people|gpa|s\b|or (?:above|higher)))",
    _I,
)
_ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3,
             "4th": 3, "fifth": 4, "5th": 4, "sixth": 5, "6th": 5, "last": -1, "top": 0}
_ORDINAL = re.compile(
    rf"\bthe ({'|'.join(_ORDINALS)})(?: ([2-4]))?(?: (?:one|ones|course|class|option|courses|classes))?\b",
    _I,
)
_EXTREME_ONE = re.compile(
    r"\b(?:the|that) (?:(?P<low>lowest(?:[- ](?:average )?gpa)?|worst|hardest|toughest|heaviest)|"
    r"(?:highest(?:[- ](?:average )?gpa)?|best|easiest|lightest))(?: gpa)? (?:one|course|class)\b",
    _I,
)
_FIRST_ORDER = re.compile(r"\b(?:which|what|take|do|start)\b[^?.]*\bfirst\b", _I)
_ONE = re.compile(
    r"\b(?:it|its|that one|this one|that (?:course|class)|this (?:course|class)|(?:with|take|for|about|like) that)\b",
    _I,
)
_MANY = re.compile(
    r"\b(?:those|these|them|they|both|either|which (?:one|is|has|are|should|of|ones?)|any of|"
    r"all (?:2|3|4|of)|the (?:2|3|4|remaining|rest|other)|of the (?:remaining|2|3)|which)\b",
    _I,
)
_NOT_TAKEN = re.compile(
    r"(?:haven't|have not|didn't|did not|never|not) (?:yet )?(?:taken|take|done|finished|had|completed)", _I
)
_LEVEL = re.compile(r"\b([1-5])(?:00|xx)(?:[- ]?levels?|s)\b", _I)
_SUBJECT = re.compile(r"\b(ece|cs)\b", _I)
_MIN_GPA = re.compile(
    r"(?:above|over|at least|higher than|greater than|more than|>=?|minimum)\s*(?:a |of )?([2-4](?:\.\d+)?)(?!\d)"
    r"|\b([2-4]\.\d+)\s*(?:\+|or (?:above|higher|better|up))", _I)
_NOT_BELOW = re.compile(r"\b(?:nothing|not|no|never|none|don't want|avoid|without)\b[^.?!\d]{0,20}\b(?:below|under|lower than|less than)\s*(?:a )?([2-4](?:\.\d+)?)(?!\d)", _I)
_CREDITS = re.compile(r"\b([0-5])[- ](?:credits?|(?:credit )?hours?)\b(?!\s*(?:per|a|each|of|every)\b)", _I)
_STUDENTS = re.compile(r"(?:more than|over|at least|above|>=?|with)\s*(\d{2,4})\+?\s*(?:graded )?(?:students|people)", _I)
_LEVELS = re.compile(r"\b([1-5])00\s*(?:-|to|or|and|/)\s*([1-5])00\b", _I)
_UPPER = re.compile(r"\b(?:upper|advanced|higher)[- ](?:level|division)\b", _I)
_BEGINNER = re.compile(r"\b(?:intro(?:ductory)?|beginner|freshman|first[- ]year|lower[- ]level)\b", _I)
_MAX_GPA = re.compile(r"(?:below|under|lower than|less than|<=?)\s*(?:a )?([2-4](?:\.\d+)?)(?!\d)", _I)
_NO_MATH = re.compile(
    r"\b(?:no|not|less|without|avoid|avoiding|don't (?:love|like|want)|hate|little|bad at)\b[^.?!]{0,25}\bmath\w*",
    _I,
)
_NO_PROJECTS = re.compile(
    r"\b(?:no|not|less|without|avoid\w*|don't (?:like|want|do)|hate|isn't|aren't|can't stand|sick of)\b[^.?!]{0,25}\b(?:projects?|group ?work|team ?work|teams?|groups?)\b", _I)
_NO_LABS = re.compile(
    r"\b(?:no|not|without|avoid\w*|don't (?:like|want|do)|hate|isn't|aren't|can't stand|sick of)\b[^.?!]{0,20}\blabs?\b", _I)
_SAFE_GPA = re.compile(r"\b(?:tank|hurt|ruin|kill|wreck|protect|save|risk)\w*\b[^.?!]{0,15}\b(?:it|gpa|grades?)\b|\bgpa[- ](?:safe|friendly)\b", _I)
_GRADUATE = re.compile(r"\b(?:graduate[- ]level|grad(?:uate)? (?:students?|courses?|classes|level)|master'?s|phd)\b", _I)
_EASY = re.compile(r"\b(?:eas(?:y|ier|iest)|(?:highest|best|high|good) (?:average )?gpas?|raise (?:it|my gpa))\b", _I)
_HARD = re.compile(r"\b(?:hardest|toughest|lowest (?:average )?gpas?)\b", _I)
_COUNT = re.compile(r"\b(?:need|want|pick|give me|suggest|recommend|find|show me)\b[^.?!\d]{0,15}\b([1-8])\b(?!\s*(?:hours|semesters?|credits?|\.))", _I)


_WITH_ONLY = re.compile(r"\bwith (?:just|only) (?:(?:ECE|CS|MATH|STAT|PHYS) \d{3}(?:,? (?:and )?)?)+(?: (?:done|finished|completed|taken))?", _I)


@dataclass
class Turn:
    """One message, understood as far as the words allow."""

    text: str
    catalog: Catalog
    context: ConversationContext
    done: list[str]
    named: list[str] = field(default_factory=list)
    just_taken: list[str] = field(default_factory=list)
    not_taken: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    chinese: bool = False
    # The message as typed, for the intent model, and the ones before it.
    raw: str = ""
    history: tuple[str, ...] = ()
    # Courses the student named in earlier messages, the latest last.
    mentioned: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.assumed = sorted(self.catalog.implied(self.done) - set(self.not_taken))
        self.done_set = self.catalog.expand([*self.done, *self.assumed])

    def has(self, pattern: str) -> bool:
        return re.search(rf"\b(?:{pattern})\b", self.text, _I) is not None

    @property
    def ordinal(self) -> list[str]:
        """Courses picked by position: "the second one", "the first 2"."""
        match = _ORDINAL.search(self.text)
        shown = self.context.courses
        if extreme := _EXTREME_ONE.search(self.text):
            graded = [c for i in shown if (c := self.catalog.get(i)) and c.gpa is not None]
            low = bool(extreme.group("low"))
            return [sorted(graded, key=lambda c: c.gpa or 0, reverse=not low)[0].course_id] if graded else []
        if re.search(r"\bthe other (?:one|course|class)\b", self.text, _I) and len(shown) == 2 and self.context.focus:
            return [i for i in shown if i not in self.context.focus][:1]
        if match is None or not shown:
            return []
        start = _ORDINALS[match.group(1).lower()]
        if match.group(2):
            count = int(match.group(2))
            return shown[-count:] if start < 0 else shown[start : start + count]
        return [shown[start]] if start < len(shown) else []

    def one(self) -> str | None:
        """The single course meant: named, by position, or the current focus."""
        if self.named:
            return self.named[0]
        if picked := self.ordinal:
            return picked[0]
        if self.context.focus:
            return self.context.focus[0]
        return self.context.courses[0] if len(self.context.courses) == 1 else None

    def several(self) -> list[str]:
        """The courses meant when the question is about more than one."""
        if len(self.named) >= 2:
            return self.named
        if len(self.ordinal) >= 2:
            return self.ordinal
        focus = self.context.focus
        if len(self.named) == 1:
            other = [item for item in focus if item not in self.named][-1:]
            return [*other, *self.named]
        if len(focus) >= 2:
            return focus
        if self.context.kind == "courses" and self.has("those 2|the 2|these 2|both|either"):
            return self.context.courses[-2:]
        return self.context.courses

    @property
    def points_back(self) -> bool:
        return bool(_ONE.search(self.text) or _MANY.search(self.text) or _ORDINAL.search(self.text))

    @property
    def says_it(self) -> bool:
        return bool(_ONE.search(self.text))


def understand(
    message: str,
    completed: Sequence[str],
    history: Sequence[str],
    context: ConversationContext,
    catalog: Catalog,
) -> Turn:
    chinese = bool(_CJK.search(message))
    preferred = _preferred_subject(message, context, completed)
    earlier = [
        classify_course_mentions(_with_subjects(tidy(item), catalog, preferred)) for item in history
    ]
    recent = [*extract_course_ids(message), *context.focus, *context.courses, *completed]
    said = list(dict.fromkeys(i for item in earlier for i in reversed([*item.asked, *item.completed])))
    text = _with_subjects(tidy(message), catalog, preferred, recent, completed)
    asked = message
    if history:
        again = _same_question(text, _with_subjects(tidy(history[-1]), catalog, preferred, recent, completed))
        text, asked = (again, again) if again != text else (text, message)
    mentions = classify_course_mentions(_LEVEL.sub(" ", text))
    if match := _WITH_ONLY.search(text):  # "with just ECE 310 done"
        only = extract_course_ids(match.group())
        mentions = replace(mentions, completed=only, asked=[i for i in mentions.asked if i not in only])
    not_taken = _not_taken(text)
    record = [*completed, *(item for turn in earlier for item in turn.completed), *mentions.completed]
    return Turn(
        text=text,
        catalog=catalog,
        context=context,
        done=[item for item in dict.fromkeys(record) if item not in not_taken],
        named=[item for item in mentions.asked if item not in not_taken][:4],
        just_taken=mentions.completed,
        not_taken=not_taken,
        topics=_wanted_topics(_without_courses(text)),
        chinese=chinese,
        raw=asked,
        history=tuple(history),
        mentioned=[i for i in _by_last_use(history, catalog, preferred, said)],
    )


_KNOWN = re.compile(r"\b(?:already know|know (?:the )?basic\w*|not into|bored (?:of|with)|done with|enough of|forget|besides|other than)\b([^.?!,]*)", _I)


def _wanted_topics(text: str) -> list[str]:
    """Topics asked for; "I already know basic crypto" names one that isn't."""
    known = {t for match in _KNOWN.finditer(text) for t in find_topics(match.group(1))}
    return [t for t in find_topics(text) if t not in known]


def _by_last_use(history: Sequence[str], catalog: Catalog, preferred: str, known: Sequence[str]) -> list[str]:
    order: dict[str, None] = {}
    for item in history:
        for course_id in extract_course_ids(_with_subjects(tidy(item), catalog, preferred, known)):
            order.pop(course_id, None)
            order[course_id] = None
    return list(order)


def tidy(message: str) -> str:
    text = message
    if _CJK.search(text):
        for chinese, english in _CHINESE:
            text = text.replace(chinese, english)
        text = _CJK.sub(" ", text)
    for pattern, value in _TIDY:
        text = pattern.sub(value, text)
    return text.strip()


_WHAT_ABOUT = re.compile(r"^\W*(?:(?:ok|okay|and|so)\W+)*(?:(?:what|how) about|and|or)\b", _I)


def _same_question(text: str, previous: str) -> str:
    """"What about ECE 408?" asks the previous question about ECE 408."""
    found = find_course_mentions(text)
    before = find_course_mentions(previous)
    if len(found) != 1 or len(before) != 1 or not _WHAT_ABOUT.search(text):
        return text
    if len(_WHAT_ABOUT.sub("", _without_courses(text)).split()) > 1:
        return text
    start, end, _ = before[0]
    return f"{previous[:start]}{found[0][2]}{previous[end:]}"


def _not_taken(text: str) -> list[str]:
    match = _NOT_TAKEN.search(text)
    return extract_course_ids(text[match.end():].split(".")[0]) if match else []


def _preferred_subject(
    message: str, context: ConversationContext, completed: Sequence[str]
) -> str:
    """Which subject "385" belongs to: the one being talked about."""
    for ids in (extract_course_ids(message), [*context.focus, *context.courses], completed):
        subjects = [item.split()[0] for item in ids if item.split()[0] in ("ECE", "CS")]
        if subjects:
            return max(("ECE", "CS"), key=subjects.count)
    if match := re.search(r"\b(ece|ee|comp ?e|cs|computer science)\b", message, _I):
        return "CS" if match.group(1).lower() in ("cs", "computer science") else "ECE"
    return ""


def _with_subjects(
    text: str, catalog: Catalog, preferred: str, recent: Sequence[str] = (), done: Sequence[str] = ()
) -> str:
    """"385" becomes "ECE 385": the one just discussed, or the likely subject."""
    discussed = {item.split()[1]: item for item in reversed(recent)}
    known = [(start, end) for start, end, _ in find_course_mentions(text)]
    if not preferred:  # "124 or 101": 124 exists only in CS, so 101 is CS too
        for number in _BARE_NUMBER.findall(text):
            homes = [s for s in ("ECE", "CS") if catalog.get(f"{s} {number}")]
            if len(homes) == 1:
                preferred = homes[0]
                break

    def replace(match: re.Match[str]) -> str:
        number = match.group(1)
        if any(start <= match.start() < end for start, end in known) or number.endswith("00"):
            return match.group()
        if number in discussed:
            return discussed[number]
        taken = [i for i in done if i.split()[1] == number and catalog.get(i)]
        if len(taken) == 1:
            return taken[0]
        if catalog.get(f"{preferred} {number}"):
            return f"{preferred} {number}"
        homes = [c for s in ("ECE", "CS") if (c := catalog.get(f"{s} {number}"))]
        return max(homes, key=lambda c: c.students).course_id if homes else match.group()

    return _BARE_NUMBER.sub(replace, text)


def _without_courses(text: str) -> str:
    for start, end, _ in reversed(find_course_mentions(text)):
        text = f"{text[:start]} {text[end:]}"
    return text


def read_limits(turn: Turn, base: Selection | None = None) -> tuple[Selection, bool]:
    """Apply the limits in the message to ``base``. Also: was there any?"""
    selection = (base or Selection()).model_copy(deep=True)
    before = selection.model_copy(deep=True)
    text = turn.text
    plain = _without_courses(_LEVEL.sub(" ", text))
    if match := _LEVEL.search(text):
        selection.level = int(match.group(1))
    if match := _SUBJECT.search(plain):
        selection.subject = match.group(1).upper()  # type: ignore[assignment]
    if match := _LEVELS.search(text):
        selection.level, selection.max_level = sorted((int(match.group(1)), int(match.group(2))))
    elif _LEVEL.search(text):
        selection.max_level = None
    elif _UPPER.search(text):
        selection.level, selection.max_level = 3, 4
    elif _BEGINNER.search(text):
        selection.level, selection.max_level = 1, 2
    if match := _CREDITS.search(text):
        selection.credits = int(match.group(1))
    if match := _STUDENTS.search(text):
        selection.min_students = min(5000, int(match.group(1)))
    if match := _NOT_BELOW.search(text):
        selection.min_gpa = min(4.0, float(match.group(1)))
    elif match := _MIN_GPA.search(text):
        selection.min_gpa = min(4.0, float(match.group(1) or match.group(2)))
    if not _NOT_BELOW.search(text) and (match := _MAX_GPA.search(text)):
        selection.max_gpa = min(4.0, float(match.group(1)))
    if _NO_MATH.search(text) or re.search(r"\bless math", text, _I):
        selection.no_math = True
    if _NO_PROJECTS.search(text):
        selection.no_projects = True
    if _NO_LABS.search(text):
        selection.no_labs = True
    if _SAFE_GPA.search(text) and selection.min_gpa is None:
        selection.min_gpa = 3.5
    if _GRADUATE.search(text) and not re.search(r"undergrad", text, _I):
        selection.graduate = True
    if _EASY.search(text):
        selection.order = "gpa_high"
    elif _HARD.search(text):
        selection.order = "gpa_low"
    if match := _COUNT.search(text):
        selection.limit = int(match.group(1))
    if re.search(r"\b(?:can i take|eligible|i can take|am ready for|next semester)\b", text, _I) and turn.done:
        selection.open_only = True
    return selection, selection != before
