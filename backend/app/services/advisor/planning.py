"""Prerequisite chains and semester plans, computed from the parsed catalog."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from app.services.advisor.catalog import Catalog, CourseFacts, is_school_level
from app.services.advisor.context import PlanOptions
from app.services.advisor.phrases import listing
from app.services.tools.prereq_parser import AllOf, AnyOf, CourseReq, Expr, PrereqClause

# A rough line: about a quarter of the courses are below it.
HARD_GPA = 3.2
# Prefer a course we know over one from another department or an old number.
_OUTSIDE_COST = 1.2
_UNUSUAL_COST = 4.0
_RETIRED_COST = 6.0
# When several outside courses would do, name the one students usually take.
_USUAL = ("MATH 257", "STAT 400", "MATH 285", "PHYS 212", "MATH 241", "MATH 221", "MATH 231")
_MAX_TERMS = 10


def is_hard(course: CourseFacts | None) -> bool:
    return course is not None and course.gpa is not None and course.gpa < HARD_GPA


def courses_needed(catalog: Catalog, target: str, done: set[str], subject: str) -> set[str]:
    """The smallest set of courses that makes ``target`` possible, itself
    included. Empty when it is already completed."""
    return _need(catalog, target, done, subject, frozenset())


def _need(
    catalog: Catalog, course_id: str, done: set[str], subject: str, path: frozenset[str]
) -> set[str]:
    course = catalog.get(course_id)
    if course_id in done:
        return set()
    if course is None or course_id in path:
        return {course_id}
    needed = {course_id}
    for clause in course.clauses:
        if not is_school_level(clause):
            needed |= _cheapest(catalog, clause.expr, done, subject, path | {course_id})
    return needed


def _cheapest(
    catalog: Catalog, expr: Expr, done: set[str], subject: str, path: frozenset[str]
) -> set[str]:
    if isinstance(expr, CourseReq):
        return _need(catalog, expr.course_id, done, subject, path)
    parts = [_cheapest(catalog, part, done, subject, path) for part in expr.parts]
    if isinstance(expr, AllOf):
        return set().union(*parts)
    assert isinstance(expr, AnyOf)
    return min(parts, key=lambda ids: (_cost(catalog, ids, subject), not ids & set(_USUAL), sorted(ids)))


def _cost(catalog: Catalog, ids: set[str], subject: str) -> float:
    total = 0.0
    for item in ids:
        department = item.split()[0]
        if catalog.get(item) is not None:
            total += 0 if catalog.courses[item].is_ordinary else 8.0  # not open to majors
            total += _RETIRED_COST if catalog.courses[item].is_dormant else 0  # CS 125 no longer runs
            total += 1.0 if department == subject else 1.1
            if department != subject and catalog.courses[item].is_restricted:
                total += 1.5  # reserved for the other major
        else:
            total += (
                _RETIRED_COST if department in ("ECE", "CS")
                else _OUTSIDE_COST if item in _USUAL
                else _UNUSUAL_COST
            )
    return total


def in_semesters(
    catalog: Catalog, courses: set[str], done: set[str], per_term: int = 4
) -> list[list[str]]:
    """Order courses so that every prerequisite comes first."""
    remaining = set(courses)
    finished = set(done)
    terms: list[list[str]] = []
    while remaining and len(terms) < _MAX_TERMS:
        term = _ready(catalog, remaining, finished)[:per_term]
        if not term:
            terms.append(sorted(remaining))
            break
        terms.append(term)
        remaining -= set(term)
        finished |= catalog.expand(term)
    return terms


def only_opens(catalog: Catalog, steps: Sequence[Sequence[str]]) -> str:
    """Say which first steps outside ECE/CS the goal itself does not ask for.

    "You need discrete math. Take MATH 221 next" reads as if MATH 221 were discrete math.
    """
    goal, later = steps[-1][-1], [course for step in steps[1:] for item in step if (course := catalog.get(item))]
    groups: dict[str, list[str]] = {}
    for item in steps[0]:
        asking = [c.course_id for c in later if any(item in clause.course_ids() for clause in c.clauses)]
        if catalog.get(item) is None and asking and goal not in asking:
            groups.setdefault(listing(asking), []).append(item)
    return " ".join(
        f"{listing(items)} {'is' if len(items) == 1 else 'are'} for {asking}, not for {goal} itself." for asking, items in groups.items()
    )


def _ready(catalog: Catalog, courses: set[str], finished: set[str]) -> list[str]:
    ready: list[str] = []
    for allow_concurrent in (False, True):
        for item in sorted(courses - set(ready)):
            course = catalog.get(item)
            alongside = ready if allow_concurrent else ()
            if course is None or not catalog.unmet(course, finished, alongside):
                ready.append(item)
    return ready


@dataclass
class Plan:
    terms: list[list[str]] = field(default_factory=list)

    @property
    def courses(self) -> list[str]:
        return [item for term in self.terms for item in term]


def build_plan(
    catalog: Catalog,
    wanted: list[str],
    done: set[str],
    options: PlanOptions,
    subject: str,
) -> Plan:
    """Fill each term with the best wanted courses that are open by then.

    When a wanted course is blocked, its missing prerequisites are added
    first. At most ``max_hard`` low-GPA courses share a term.
    """
    finished = set(done)
    plan = Plan()
    for number in range(options.terms):
        term: list[str] = []
        passed: set[str] = set()
        while True:
            picked = sum(catalog.get(i) is not None for i in term)
            queue = _with_prerequisites(catalog, wanted, finished, subject, max(0, options.per_term - 1 - picked), term, options.terms - number)
            course_id = next((i for i in queue if i not in passed and i not in term), None)
            if course_id is None:
                break
            passed.add(course_id)
            course = catalog.get(course_id)
            taken = finished | catalog.expand(term)
            # Math from another department comes on top of the classes asked for.
            inside = [i for i in term if catalog.get(i)]
            if course is None and (len(term) > len(inside) or number + 1 == options.terms):
                continue  # one per term, and none when no later term needs it
            if course is not None and len(inside) >= options.per_term:
                continue
            if course_id in taken or (course and _blocked(catalog, course, finished, term)):
                continue
            if options.max_credits and _hours(catalog, [*term, course_id]) > options.max_credits:
                continue
            if is_hard(course) and sum(is_hard(catalog.get(i)) for i in term) >= options.max_hard:
                continue
            term.append(course_id)
        if not term:
            break
        term.sort(key=lambda item: catalog.get(item) is None)  # outside courses last
        plan.terms.append(term)
        finished |= catalog.expand(term)
    return Plan([term for term in _useful(catalog, plan.terms, done) if term])


def _useful(catalog: Catalog, terms: list[list[str]], done: set[str]) -> list[list[str]]:
    """Leave out math that was added for a course that found no room."""
    planned = [c for term in terms for item in term if (c := catalog.get(item))]
    missing = [clause.course_ids() for course in planned for clause in catalog.unmet(course, done)]
    return [[item for item in term if catalog.get(item) or any(item in ids for ids in missing)] for term in terms]


def _hours(catalog: Catalog, ids: list[str]) -> int:
    """Lowest total; courses outside the catalog are assumed to be 3 hours."""
    return sum(c.credits[0] if (c := catalog.get(item)) and c.credits else 3 for item in ids)


def first_conflict(
    catalog: Catalog, terms: list[list[str]], done: set[str]
) -> tuple[str, list[PrereqClause]] | None:
    """The first planned course whose prerequisites come too late, if any."""
    finished = set(done)
    for term in terms:
        for item in term:
            course = catalog.get(item)
            unmet = catalog.unmet(course, finished, term) if course else []
            blocking = [clause for clause in unmet if not same_term_outside(catalog, clause)]
            if blocking:
                return item, blocking
        finished |= catalog.expand(term)
    return None


def same_term_outside(catalog: Catalog, clause: PrereqClause) -> bool:
    """A math or physics course that may be taken in the same semester. The
    plan mentions it instead of giving it a slot."""
    return clause.concurrent_ok and not any(catalog.get(item) for item in clause.course_ids())


def _blocked(
    catalog: Catalog, course: CourseFacts, finished: set[str], alongside: list[str] | tuple[()] = ()
) -> bool:
    unmet = catalog.unmet(course, finished, alongside)
    return any(not same_term_outside(catalog, clause) for clause in unmet)


def _with_prerequisites(
    catalog: Catalog, wanted: list[str], finished: set[str], subject: str, ahead: int = 2, term: Sequence[str] = (), left: int = 0
) -> list[str]:
    """``ahead`` open courses in order of preference, then what unlocks the
    others, so that every term leaves room for a prerequisite."""
    joining: list[str] = []  # possible only next to a course already in the term
    open_now: list[str] = []
    unlocks: list[str] = []
    shortest: list[str] = []
    for course_id in wanted:
        course = catalog.get(course_id)
        if course is None or course_id in finished:
            continue
        if not _blocked(catalog, course, finished):
            open_now.append(course_id)
            continue
        if term and not _blocked(catalog, course, finished, list(term)):
            joining.append(course_id)
            continue
        beside = {
            item for clause in course.clauses if same_term_outside(catalog, clause)
            for item in clause.course_ids()
        }
        needed = courses_needed(catalog, course_id, finished, subject) - beside
        if any(catalog.get(i) is None and i.split()[0] in ("ECE", "CS") for i in needed):
            continue  # its only way in is a number that no longer exists
        # What may share a semester with its course is less urgent.
        flexible = {
            i for item in needed if (c := catalog.get(item)) for clause in c.clauses if clause.concurrent_ok for i in clause.course_ids()
        }
        way = [*sorted(needed - {course_id}, key=lambda i: (i in flexible, i)), course_id]
        # Far enough away to fit: start on it now.
        if len(needed) <= 3 or len(in_semesters(catalog, needed, finished)) <= left:
            unlocks += way
        elif not shortest or len(way) < len(shortest):
            shortest = way
    if not open_now and not unlocks and not joining:
        unlocks = shortest  # a long way: start on the nearest goal
    return list(dict.fromkeys([*joining, *open_now[:ahead], *unlocks, *open_now[ahead:]]))
