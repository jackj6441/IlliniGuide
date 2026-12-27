"""The functions the LLM may call.

Every tool reads the in-memory catalog, so a model that thinks for seconds
holds no database connection. A tool returns short text and never raises for
bad arguments: the model reads the message and can try again.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.services.advisor.catalog import Catalog, CourseFacts
from app.services.advisor.context import PlanOptions
from app.services.advisor.goals import find_goal
from app.services.advisor.phrases import (
    fact_line, gpa, letter, listing, named, readiness, requirements, restrictions, term_name,
)
from app.services.advisor.planning import build_plan, courses_needed, in_semesters, only_opens, same_term_outside
from app.services.advisor.topics import find_topics, topic_score, word_score
from app.services.rag.normalize import extract_course_ids

MAX_RESULTS = 10
_GRADUATE_LEVEL = 500
_MIN_STUDENTS_FOR_GPA_ORDER = 100
# A search with fewer results also names what the student cannot take yet.
_FEW = 5
_FEW_SHOWN = 3
# "coding" names no topic, and the first courses for it hardly use the word.
_FIRST_CODING = re.compile(r"\W*(?:(?:learn(?:ing)?|to|intro\w*|basic|beginner|first|how) )*(?:cod(?:e|ing)|programming|python)(?: (?:basics|fundamentals|class(?:es)?|courses?))?\W*", re.I)
_FIRST_CODING_COURSES = ("CS 124", "CS 101", "CS 102", "CS 107", "ECE 220", "CS 128")
# "ECE 400-level courses" and "computer science" name no topic.
_NO_TOPIC = re.compile(r"\b(?:computer science|electrical engineering|computer engineering|ece|cs|(?:upper|lower|\d{3})[- ]?levels?|levels?|undergraduate|graduate|grad|electives?|easy|hard|good|best|(?:high|low|good)?[- ]*(?:average )?(?:gpas?|grades?)|(?:no|less|without|heavy) math)\b", re.I)
# Too common in course texts to stand for a topic someone wants to avoid.
_GENERIC = frozenset("computer computing computational engineering electrical electronic electronics systems system design processing theory math introduction advanced applied topics science".split())
_FILLER = frozenset("a an and are about any class classes course courses for good in learn of on or some the to with".split())


# Words a student uses to turn something down. The model fills in "avoid" even
# when nobody asked, whatever the schema says, and that hides courses silently.
_TURNS_DOWN = re.compile(
    r"\b(?:no|not|non|never|none|nothing|without|avoid\w*|skip\w*|hat(?:e|es|ed|ing)|dislik\w*|except|besides|less|minimum|"
    r"instead of|rather than|tired|sick|bore[sd]?|boring|too much|kill(?:s|ed)|(?:keep|leave|stay)\b.*\b(?:out|away|off)|"
    r"other than|anything but|done with|zero interest|can'?t stand|\w+n['\u2019]t|dont|doesnt|didnt|cant|wont|isnt)\b"
    r"|不|没兴趣|没意思|(?<![特级类区分个])别(?!的)|讨厌|避开|除了|以外|之外|受够|太难|太卷",
    re.I,
)
# Negative words that turn nothing down.
_NOT_TURNED_DOWN = re.compile(
    r"\b(?:have\s*n['\u2019o]t|haven['\u2019]?t|not|never|didn['\u2019]?t|don['\u2019]?t)\s+(?:yet\s+)?"
    r"(?:taken?|took|done|finished|completed|know|sure|mind|(?:want to |wanna )?miss)\b"
    r"|\b(?:i['\u2019]?m|i am|we['\u2019]?re|we are|am i) not in\b"  # "I'm not in ECE"
    r"|\bnot only\b|\bno (?:idea|clue|problem|experience|background)\b|不知道|不了解|不太懂|不只|不仅|不错|不想错过",
    re.I,
)
_CLAUSE = re.compile(r"[.!?;,\n，。！？；、]+|\b(?:but|though|however|and)\b|但是?|不过|然后", re.I)
_REFERS_BACK = re.compile(r"\b(?:it|that|this|them|those|these)\b|这|那|它", re.I)


def asked_to_avoid(topic: str, said: str) -> bool:
    """Did the student turn ``topic`` down, in the clause that names it or the next?"""
    words = [word[:5] for word in re.findall(r"[a-z]{4,}", topic.lower()) if word not in _GENERIC] or [topic.lower()]
    keys = set(find_topics(topic))
    clauses = [c for c in _CLAUSE.split(said) if c.strip()]
    named_in = [n for n, c in enumerate(clauses) if any(re.search(rf"\b{re.escape(w)}", c, re.I) for w in words) or keys & set(find_topics(c))]
    down = [bool(_TURNS_DOWN.search(_NOT_TURNED_DOWN.sub(" ", c))) for c in clauses]
    if not named_in:  # another name for it, perhaps in Chinese: trust the model if anything was turned down
        return any(down)
    # "signal processing? I hate it", "no thanks to ..."
    return any(down[n] or (n + 1 < len(clauses) and down[n + 1] and _REFERS_BACK.search(clauses[n + 1])) for n in named_in)


def _how_low(share_higher: float) -> str:
    """Say it in words: "lower than in 87% of courses" became "easier than 87%" in 2 of 3 uses on new questions."""
    return "among the lowest" if share_higher >= 0.8 else "on the low side" if share_higher >= 0.6 else "about average" if share_higher > 0.4 else "on the high side" if share_higher > 0.2 else "among the highest"


def _is_about(course: CourseFacts, topic: str) -> bool:
    words = [w for w in re.findall(r"[a-z]{3,}", topic.lower()) if w not in _FILLER]
    # Seven letters: "lasers" must find "laser", "robotics" "robotic".
    stems = [w.rstrip("s")[:7] for w in words if w not in _GENERIC] or [topic.lower()] * bool(words)
    text = f"{course.title} {course.description}"
    return any(re.search(rf"\b{re.escape(w)}", text, re.I) for w in stems) or any(topic_score(course, key) for key in find_topics(topic))


# Which filter to drop first when a search finds nothing.
_LOOSER: tuple[tuple[str, dict[str, Any]], ...] = (
    ("can_take_now", {"can_take_now": False}),
    ("GPA", {"min_gpa": None, "max_gpa": None}),
    ("credits", {"credits": None}),
    ("no_math and no_projects", {"no_math": False, "no_projects": False}),
    ("level", {"min_level": 100, "max_level": 500}),
    ("subject", {"subject": ""}),
    ("topic", {"about": ""}),
)


class _Args(BaseModel):
    model_config = ConfigDict(extra="ignore")


def _course_ids(value: Any) -> Any:
    """Accept "CS225", "CS 225" and one string instead of a list."""
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list):
        return value
    return [found for item in items for found in (extract_course_ids(str(item)) or [str(item)])]


def _named_courses(about: str) -> list[str]:
    return extract_course_ids(re.sub(r"\d{3}[- ]?level", "", about, flags=re.I))


def _only_course(about: str) -> str:
    """The course id, if ``about`` names one course."""
    found = _named_courses(about)
    return found[0] if len(found) == 1 else ""


class SearchCourses(_Args):
    about: str = Field(default="", max_length=120, description="Topic or career, e.g. 'computer vision' or 'quant finance'. A course id finds the courses that need it. Leave empty to filter only.")
    subject: Literal["ECE", "CS", ""] = Field(default="", description="Only courses with this prefix.")
    min_level: int = Field(default=100, ge=100, le=500, description="400 means 400-level and above. For '400-level courses' set both levels to 400.")
    max_level: int = Field(default=500, ge=100, le=500, description="400 means nothing above the 400 level.")
    min_gpa: float | None = Field(default=None, ge=0, le=4)
    max_gpa: float | None = Field(default=None, ge=0, le=4)
    credits: int | None = Field(default=None, ge=0, le=5)
    can_take_now: bool = Field(default=False, description="Only courses whose prerequisites the student already has.")
    no_math: bool = Field(default=False, description="Leave out math-heavy courses.")
    avoid: str = Field(default="", max_length=80, description="Topic the student does NOT want, e.g. 'signal processing'.")
    no_projects: bool = Field(default=False, description="Leave out courses with projects or teamwork.")
    exclude: list[str] = Field(default_factory=list, max_length=30, description="Course ids to leave out.")
    sort: Literal["relevance", "gpa_high", "gpa_low", "enrollment"] = "relevance"

    _ids = field_validator("exclude", mode="before")(_course_ids)


class CourseDetails(_Args):
    course_ids: list[str] = Field(min_length=1, max_length=8, description="Such as ['CS 225', 'ECE 391'].")

    _ids = field_validator("course_ids", mode="before")(_course_ids)


class OneCourse(_Args):
    course_id: str = Field(description="Such as 'CS 225'.")

    @field_validator("course_id", mode="before")
    @classmethod
    def _id(cls, value: Any) -> Any:
        found = extract_course_ids(str(value))
        return found[0] if found else value


class MakePlan(_Args):
    wanted: list[str] = Field(min_length=1, max_length=20, description="Courses to fit in, most important first. Missing prerequisites are added.")
    semesters: int = Field(default=2, ge=1, le=6)
    courses_per_semester: int = Field(default=2, ge=1, le=5)
    max_credits: int | None = Field(default=None, ge=1, le=24, description="Most credit hours in one semester.")

    _ids = field_validator("wanted", mode="before")(_course_ids)


class CheckPlan(_Args):
    semesters: list[Annotated[list[str], Field(max_length=7)]] = Field(min_length=1, max_length=6, description="Course ids per semester, e.g. [['CS 225'], ['CS 341', 'CS 361']].")

    @field_validator("semesters", mode="before")
    @classmethod
    def _ids(cls, value: Any) -> Any:
        return [_course_ids(item) for item in value] if isinstance(value, list) else value


@dataclass
class Toolbox:
    """The tools, bound to one student."""

    catalog: Catalog
    done: list[str]
    # What the student wrote in this conversation, in their own words.
    said: str | None = None
    # UIUC courses that stand for a subject completed at another school.
    counted: dict[str, str] = field(default_factory=dict)
    today: date = field(default_factory=date.today)
    # Topics the model filled in as "avoid" although the student never said so.
    not_avoided: set[str] = field(default_factory=set)
    # Everything a tool showed. The answer may only use facts from here.
    shown: dict[str, CourseFacts] = field(default_factory=dict)

    @property
    def done_set(self) -> set[str]:
        return self.catalog.expand([*self.done, *self.catalog.implied(self.done)])

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in _TOOLS:
            return f"There is no tool named {name}. Use one of: {', '.join(_TOOLS)}."
        schema, _, function = _TOOLS[name]
        try:
            parsed = schema.model_validate(arguments)
        except ValidationError as exc:
            first = exc.errors()[0]
            return f"Bad arguments for {name}: {'.'.join(map(str, first['loc']))}: {first['msg']}."
        ignored = [key for key in arguments if key not in schema.model_fields]
        note = f"There is no argument {listing(ignored)} in {name}, so it was not used. It takes: {', '.join(schema.model_fields)}.\n" if ignored else ""
        return note + function(self, parsed)

    # --- tools -------------------------------------------------------------

    def search_courses(self, args: SearchCourses) -> str:
        if args.avoid and self.said is not None and not asked_to_avoid(args.avoid, self.said):
            unclear = args.avoid
            self.not_avoided.add(unclear)
            args = args.model_copy(update={"avoid": ""})
        else:
            unclear = ""
        lines = []
        # "ECE 210" may ask about the course itself or about what needs it: show both.
        if (one := _only_course(args.about)) in self.catalog.courses:
            lines += [self._details(one), f"\nCourses that need {one}:"]
        elif several := [c for i in _named_courses(args.about) if (c := self.catalog.get(i))][:_FEW]:
            lines += ["The courses you named:", *(self._line(c) for c in several), "Courses that need them:"]
        found = self._matches(args)
        # The check reads words, not intentions, and is wrong about one time in
        # three. So whatever it decides is said, and the model can correct it.
        if args.avoid and (hidden := len(self._matches(args.model_copy(update={"avoid": ""}))) - len(found)):
            lines.append(f"Left out {hidden} courses about {args.avoid}.")
        shown = found[:MAX_RESULTS]
        if found:
            lines.append(f"{len(found)} courses match" + (f", the first {MAX_RESULTS}:" if len(found) > MAX_RESULTS else ":"))
            lines += [self._result(course, args, unclear) for course in shown]
            if args.can_take_now and args.about and len(found) < _FEW:
                # Otherwise "error correction" finds one weak match and never mentions Coding Theory.
                later = [c for c in self._matches(args.model_copy(update={"can_take_now": False})) if c not in found][:_FEW_SHOWN]
                if later:
                    lines += [f"Also about {args.about}, but the student lacks a prerequisite:", *(self._result(c, args, unclear) for c in later)]
                    shown = shown + later
        else:
            # An empty result makes a small model fill the gap from memory, so
            # say which filter blocks it and show what is there without it.
            without = self._without_a_filter(args)
            if not without:
                nothing = f"No course to show that lists {needed} as a prerequisite." if (needed := _only_course(args.about)) else "No course matches. Tell the student so."
                return "\n".join([*lines, f"{nothing} Don't name courses from memory."])
            lines.append("No course matches all of these filters.")
            # Only a few are shown, so first those the student can take: "no
            # programming experience" once got CS 128 and not CS 102.
            without = [(names, sorted(courses, key=lambda c: not self.catalog.is_open(c, self.done_set))) for names, courses in without]
            without.sort(key=lambda item: "can_take_now" in item[0])
            for names, courses in without:
                shown = courses[: MAX_RESULTS if len(without) == 1 and "topic" not in names else _FEW_SHOWN]
                lines.append(f"Without the {names} filter, {len(courses)} match" + (f", the first {len(shown)}:" if len(shown) < len(courses) else ":"))
                lines += [self._result(course, args, unclear) for course in shown]
        if others := self._for_other_majors(args):
            lines += ["Only for students outside ECE and CS (no credit for ECE/CS majors):", *(self._line(c) for c in others)]
        if unclear and any(_is_about(course, unclear) for course in shown):
            lines.append(f"The student did not clearly turn down {unclear}, so those courses are marked, not left out. Skip them only if the student said so.")
        if (goal := find_goal(args.about)) and goal.note:
            lines.append(f"Note: {goal.note}")
        return "\n".join(lines)

    def _result(self, course: CourseFacts, args: SearchCourses, unclear: str) -> str:
        line = self._line(course)
        if args.sort.startswith("gpa") and 0 < course.students < _MIN_STUDENTS_FOR_GPA_ORDER:
            line += f" Only {course.students} graded students."
        return line + (f" [about {unclear}]" if unclear and _is_about(course, unclear) else "")

    def _without_a_filter(self, args: SearchCourses) -> list[tuple[str, list[CourseFacts]]]:
        """What each filter alone hides. If none does, drop the first two, the first three, and the topic last."""
        used = [(names, change) for names, change in _LOOSER if not change.items() <= args.model_dump().items()]
        topic = [item for item in used if item[0] == "topic" and not _only_course(args.about)]
        used = [item for item in used if item[0] != "topic"]
        alone = [(names, found) for names, change in used if (found := self._matches(args.model_copy(update=change)))]
        if alone:
            return alone
        together = [used[:n] for n in range(2, len(used) + 1)] + [topic] * bool(topic) + [used + topic] * bool(topic)
        for items in together:
            if found := self._matches(args.model_copy(update={key: value for _, change in items for key, value in change.items()})):
                return [(listing([names for names, _ in items]), found)]
        return []

    def _for_other_majors(self, args: SearchCourses) -> list[CourseFacts]:
        """Searches leave these out. A business major who asked for an easy first course never heard of CS 105."""
        if any(i.startswith(("ECE ", "CS ")) for i in self.done) or _named_courses(args.about):
            return []
        scores = self._relevance(args.about)
        return [
            c for c in self.catalog.courses.values()
            if c.is_for_other_majors and not c.is_dormant and c.course_id not in self.catalog.expand(args.exclude)
            and args.subject in ("", c.department) and args.min_level <= c.number // 100 * 100 + 100 and args.max_level >= c.number // 100 * 100
            and (scores is None or c.course_id in scores or args.max_level <= 200)
        ]

    def _matches(self, args: SearchCourses) -> list[CourseFacts]:
        scores = self._relevance(args.about)
        left_out = self.catalog.expand(args.exclude) | self.done_set
        found = []
        for course in self.catalog.courses.values():
            level = course.number // 100 * 100
            if scores is not None and course.course_id not in scores:
                continue
            if course.course_id in left_out or not course.is_ordinary or course.is_dormant:
                continue
            if args.subject and course.department != args.subject or not args.min_level <= level <= args.max_level:
                continue
            if args.min_gpa is not None and (course.gpa is None or course.gpa < args.min_gpa):
                continue
            if args.max_gpa is not None and (course.gpa is None or course.gpa > args.max_gpa):
                continue
            if args.credits is not None and not (course.credits and course.credits[0] <= args.credits <= course.credits[1]):
                continue
            if args.can_take_now and not self.catalog.is_open(course, self.done_set):
                continue
            if args.avoid and _is_about(course, args.avoid):
                continue
            if args.no_math and course.is_math_heavy or args.no_projects and course.has_projects:
                continue
            found.append(course)

        def order(course: CourseFacts) -> tuple[float, float]:
            if args.sort.startswith("gpa"):
                # An average over few students says little: those come after the others, not left out.
                group = 2 if course.gpa is None else int(course.students < _MIN_STUDENTS_FOR_GPA_ORDER)
                return group, (course.gpa or 0) * (1 if args.sort == "gpa_low" else -1)
            graduate = 1.5 if course.number >= _GRADUATE_LEVEL and args.min_level < _GRADUATE_LEVEL else 0
            if args.sort == "enrollment" or scores is None:
                return graduate, -course.students
            return graduate - scores[course.course_id], -course.students

        return self.catalog.merge_cross_listed(sorted(found, key=order))

    def course_details(self, args: CourseDetails) -> str:
        return "\n\n".join(self._details(item) for item in args.course_ids)

    def grades_by_term(self, args: OneCourse) -> str:
        course = self.catalog.get(args.course_id)
        if course is None:
            return self._unknown(args.course_id)
        self._show(course)
        if not course.terms:
            return f"{course.course_id} has no published grade data."
        rows = [f"{term_name(t.term)}: {t.gpa:.2f}, {t.students} students" for t in course.terms]
        return f"{course.course_id} overall {gpa(course)} over {course.students} graded students (not official enrollment).\n" + "\n".join(rows)

    def path_to_course(self, args: OneCourse) -> str:
        course = self.catalog.get(args.course_id)
        if course is None:
            return self._unknown(args.course_id)
        if course.course_id in self.done_set:
            return f"The student already completed {course.course_id}."
        needed = courses_needed(self.catalog, course.course_id, self.done_set, self._subject(course.department))
        terms = in_semesters(self.catalog, needed, self.done_set)
        lines = [f"Shortest order to {course.course_id}: {len(terms)} semester(s), counting its own."]
        lines += [f"Semester {n}: {', '.join(self._short(i) for i in term)}" for n, term in enumerate(terms, 1)]
        if note := only_opens(self.catalog, terms):
            lines.append(note)
        lines.append(f"{course.course_id} requires {requirements(course.clauses) or 'nothing listed'}.")
        # "What if I take it a year later?" was answered with what it needs, not with what needs it.
        if waiting := [c.course_id for c in self.catalog.dependents(course.course_id) if c.is_ordinary and not c.is_dormant]:
            lines.append(f"Taking {course.course_id} later also delays the courses that list it as a prerequisite: {', '.join(waiting[:8])}{' and others' if len(waiting) > 8 else ''}.")
        return "\n".join(lines)

    def make_plan(self, args: MakePlan) -> str:
        options = PlanOptions(terms=args.semesters, per_term=args.courses_per_semester, max_credits=args.max_credits)
        known = [i for i in args.wanted if self.catalog.get(i) and i not in self.done_set]
        if not known:
            return "None of these can be planned: they are completed or not ECE/CS courses in the catalog."
        plan = build_plan(self.catalog, known, self.done_set, options, self._subject(known[0].split()[0]))
        if not plan.terms:
            return "Nothing fits these limits. Allow more semesters, courses or credit hours."
        left = [i for i in known if i not in plan.courses]
        note = f"\nDid not fit: {', '.join(left)}." if left else ""
        return self.check_plan(CheckPlan(semesters=plan.terms)) + note

    def check_plan(self, args: CheckPlan) -> str:
        finished = set(self.done_set)
        lines, problems = [], []
        for number, term in enumerate(args.semesters, 1):
            low = high = 0
            rows = []
            for item in term:
                course = self.catalog.get(item)
                if course is None:
                    rows.append(f"  {item}: not in the ECE/CS catalog, assumed 3 hours")
                    low, high = low + 3, high + 3
                    continue
                self._show(course)
                hours = course.credits or (3, 3)
                low, high = low + hours[0], high + hours[1]
                unmet = self.catalog.unmet(course, finished, term)
                blocking = [c for c in unmet if not same_term_outside(self.catalog, c)]
                beside = [c for c in unmet if c not in blocking]
                status = "prerequisites met by then"
                if item in self.done_set:
                    problems.append(f"{item} is already completed")
                    status = "already completed"
                elif blocking:
                    problems.append(f"{item} in semester {number} still needs {requirements(blocking)}")
                    status = "NOT possible yet"
                elif beside:
                    status = f"also needs {requirements(beside)}"
                if other := restrictions(course):
                    status += f"; {other}"
                rows.append(f"  {named(course).replace('**', '')}, {course.credit_hours}, GPA {gpa(course)}, {status}")
            hours_text = f"{low}" if low == high else f"{low}-{high}"
            lines += [f"Semester {number} ({hours_text} credit hours):", *rows]
            finished |= self.catalog.expand(term)
        verdict = f"PROBLEMS: {'; '.join(problems)}." if problems else "The order is valid: every listed prerequisite comes first."
        return "\n".join([*lines, verdict])

    # --- helpers -----------------------------------------------------------

    def _relevance(self, about: str) -> dict[str, float] | None:
        if named := self.catalog.expand(_named_courses(about)):
            return {c.course_id: 1.0 for c in self.catalog.courses.values() if any(named & clause.course_ids() for clause in c.clauses)}
        about = _NO_TOPIC.sub(" ", about).strip(" ,-")
        if not [w for w in about.lower().split() if w not in _FILLER]:
            return None
        goal = find_goal(about)
        topics = list(dict.fromkeys([*find_topics(about), *(goal.topics if goal else ())]))
        words = [w for w in about.lower().replace(",", " ").split() if w not in _FILLER and len(w) > 2]
        scores: dict[str, float] = {}
        for course in self.catalog.courses.values():
            score = sum(topic_score(course, t) for t in topics) + (2 * word_score(course, words) if words else 0)
            if score > 0:
                scores[course.course_id] = score
        for item in _FIRST_CODING_COURSES if _FIRST_CODING.fullmatch(about.strip()) else ():
            scores[item] = scores.get(item, 0) + 20
        for place, item in enumerate(goal.core if goal else ()):
            scores[item] = scores.get(item, 0) + 40 - 3 * place
        if not scores:  # no course has every word: count the ones it has
            for course in self.catalog.courses.values():
                hits = sum(word_score(course, [w]) > 0 for w in words)
                if hits:
                    scores[course.course_id] = float(hits)
        return scores

    def _line(self, course: CourseFacts) -> str:
        self._show(course)
        return f"{fact_line(self.catalog, course, self.done_set).replace('**', '')} {course.credit_hours}."

    def _details(self, course_id: str) -> str:
        course = self.catalog.get(course_id)
        if course is None:
            return self._unknown(course_id)
        self._show(course)
        lines = [
            named(course).replace("**", ""), f"Description: {course.description}", f"Credit: {course.credit_hours}",
            f"Prerequisites: {requirements(course.clauses) or 'none listed'}",
        ]
        if other := restrictions(course):
            lines.append(f"Other conditions: {other}")
        if course.course_id in self.done_set:
            lines.append("The student: already completed it")
        elif self.done:
            lines.append(f"The student: {readiness(self.catalog, course, self.done_set)}")
        if course.gpa is None:
            lines.append("Grades: none published")
        else:
            harder = self.catalog.share_with_higher_gpa(course) or 0
            last = course.regular_terms[-1]
            lines.append(f"Grades: average GPA {gpa(course)} ({letter(course.gpa)}) over {course.students} students; {harder:.0%} of ECE/CS courses have a higher average, so its grades are {_how_low(harder)}; {term_name(last.term)}: {last.gpa:.2f}")
            seasons = sorted({term_name(t.term).split()[0] for t in course.terms if t.term[:4] >= "2023"})
            lines.append(f"Ran since 2023 in: {listing(seasons) or 'no term'}")
        if course.aliases:
            lines.append(f"Same class as {listing(course.aliases)}")
        if course.no_credit_with:
            lines.append(f"No credit together with {listing(course.no_credit_with)}")
        after = [c.course_id for c in self.catalog.dependents(course.course_id) if c.is_ordinary and not c.is_dormant][:8]
        if after:
            lines.append(f"Listed as a prerequisite option by: {', '.join(after)}")
        return "\n".join(lines)

    def _short(self, course_id: str) -> str:
        course = self.catalog.get(course_id)
        if course is None:
            return f"{course_id} (outside ECE/CS)"
        self._show(course)
        return f"{course_id} (GPA {gpa(course)})"

    def _show(self, course: CourseFacts) -> None:
        for item in (course.course_id, *course.aliases):
            self.shown[item] = self.catalog.courses[item]

    def _subject(self, default: str) -> str:
        counts = {s: sum(i.startswith(s + " ") for i in self.done) for s in ("ECE", "CS")}
        return default if counts["ECE"] == counts["CS"] else max(counts, key=lambda s: counts[s])

    @staticmethod
    def _unknown(course_id: str) -> str:
        return f"{course_id} is not in the Fall 2026 ECE/CS catalog. Nothing is known about it."


_TOOLS: dict[str, tuple[type[_Args], str, Callable[[Toolbox, Any], str]]] = {
    "search_courses": (SearchCourses, "Find courses by topic or career and by filters. Use it whenever the student wants suggestions or a list.", Toolbox.search_courses),
    "course_details": (CourseDetails, "Description, credit, prerequisites, whether this student can take it, grades and what it leads to, for up to 8 courses. Use it before comparing or judging courses.", Toolbox.course_details),
    "grades_by_term": (OneCourse, "Average GPA and student count of one course for every term since 2021.", Toolbox.grades_by_term),
    "path_to_course": (OneCourse, "The shortest semester order from what the student has completed to one target course.", Toolbox.path_to_course),
    "make_plan": (MakePlan, "Arrange chosen courses into semesters in a valid order. First pick courses that fit the student's goal, then call this.", Toolbox.make_plan),
    "check_plan": (CheckPlan, "Check a semester plan, or courses in one semester: order of prerequisites, credit hours and grades. Use it after changing a plan.", Toolbox.check_plan),
}

TOOL_NAMES = frozenset(_TOOLS)


def tool_schemas() -> list[dict[str, Any]]:
    """The tools in the OpenAI ``tools`` format."""
    return [
        {"type": "function", "function": {"name": name, "description": text, "parameters": _plain(schema.model_json_schema())}}
        for name, (schema, text, _) in _TOOLS.items()
    ]


def _plain(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop pydantic's titles: they cost prompt tokens and say nothing."""
    if isinstance(schema, dict):
        return {k: _plain(v) for k, v in schema.items() if k != "title" or isinstance(v, dict)}
    return [_plain(item) for item in schema] if isinstance(schema, list) else schema
