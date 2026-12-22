"""Parse UIUC catalog prerequisite prose into an AND/OR expression.

Catalog text is semi-regular English, for example::

    ECE 385 and either ECE 391 or CS 341.
    CS 225; one of MATH 225, MATH 257, or MATH 415; MATH 241.
    One of CS 241, CS 341 or ECE 391, or a combination of CS 233 and CS 340.

The text is split into *clauses* (joined by AND) and each clause is parsed by
a small recursive-descent parser. Precedence, loosest first::

    ", and"  >  "or"  >  "and"  >  parentheses / "one of ..." lists

A comma on its own is ambiguous. It means OR when an "or" follows it
("A, B or C") and AND otherwise ("A or B, C").

Whatever cannot be expressed as course ids (class standing, consent, high
school math) is kept as text in ``other_requirements`` or marks the clause as
having a non-course alternative, so callers can answer "unknown" instead of
guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from app.services.rag.normalize import find_course_mentions


@dataclass(frozen=True)
class CourseReq:
    course_id: str

    def satisfied(self, completed: set[str]) -> bool:
        return self.course_id in completed

    def __str__(self) -> str:
        return self.course_id


@dataclass(frozen=True)
class AllOf:
    parts: tuple["Expr", ...]

    def satisfied(self, completed: set[str]) -> bool:
        return all(part.satisfied(completed) for part in self.parts)

    def __str__(self) -> str:
        return " and ".join(_wrap(part, AnyOf) for part in self.parts)


@dataclass(frozen=True)
class AnyOf:
    parts: tuple["Expr", ...]

    def satisfied(self, completed: set[str]) -> bool:
        return any(part.satisfied(completed) for part in self.parts)

    def __str__(self) -> str:
        return " or ".join(_wrap(part, AllOf) for part in self.parts)


Expr = CourseReq | AllOf | AnyOf


def _course_ids(expr: Expr) -> set[str]:
    if isinstance(expr, CourseReq):
        return {expr.course_id}
    return set().union(*(_course_ids(part) for part in expr.parts))


@dataclass(frozen=True)
class PrereqClause:
    expr: Expr
    # "credit or concurrent registration in ...": may be taken the same term.
    concurrent_ok: bool = False
    # e.g. "Three years of high school mathematics or MATH 112".
    has_other_alternative: bool = False
    # "A and B or C" without parentheses: the catalog does not say which.
    ambiguous: bool = False

    def course_ids(self) -> set[str]:
        return _course_ids(self.expr)

    def __str__(self) -> str:
        suffix = " (concurrent enrollment allowed)" if self.concurrent_ok else ""
        return f"{self.expr}{suffix}"


@dataclass(frozen=True)
class ParsedPrerequisites:
    clauses: list[PrereqClause] = field(default_factory=list)
    other_requirements: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


_CONCURRENT = re.compile(
    r"(?:must be\s+)?(?:credit\s+(?:or|in)\s+)?concurrent(?:ly)?\s+"
    r"(?:registration|enrollment|enrolled)\s+in",
    re.IGNORECASE,
)
_OR_CREDIT_IN = re.compile(r"\bor\s+credit\s+in\b", re.IGNORECASE)
_CREDIT_IN = re.compile(r"\bcredit\s+in\b", re.IGNORECASE)
_SOFT = re.compile(
    r"\b(recommend(?:ed|s)?|encouraged|beneficial|helpful|suggested"
    r"|cannot be taken|no previous)\b",
    re.IGNORECASE,
)
_EQUIVALENT = re.compile(
    r"\(\s*or\s+equivalent[^)]*\)|,?\s*\bor\s+(?:an?\s+)?equivalent(?:\s+(?:courses?|background))?",
    re.IGNORECASE,
)
_LIST_OR_EQUIVALENT = re.compile(r",[^,;(/]*,?\s*\bor\s+equivalent", re.IGNORECASE)
# Sentence end: a period followed by a capital letter or the end of the text.
# Abbreviations such as "(e.g., ECE 391)" do not match.
_CLAUSE_BREAK = re.compile(r";|\.(?=\s+[A-Z(])|\.\s*$")
_MARK = "\u241e"

_TOKEN = re.compile(
    r"(?P<comb>\bcombination\s+of\b)|(?P<oneof>\bone\s+of\b)|(?P<either>\beither\b)"
    r"|(?P<commaand>,\s*and\b)|(?P<commaor>,\s*or\b)|(?P<and>\band\b)|(?P<or>\bor\b)|(?P<slash>/)"
    r"|(?P<comma>,)|(?P<lp>\()|(?P<rp>\))",
    re.IGNORECASE,
)


def parse_prerequisites(text: str) -> ParsedPrerequisites:
    clauses: list[PrereqClause] = []
    other: list[str] = []
    recommendations: list[str] = []

    for raw in _split_clauses(text):
        concurrent = raw.startswith(_MARK)
        clause = raw.lstrip(_MARK).strip(" ,.:")
        if not clause:
            continue
        if _SOFT.search(clause):
            recommendations.append(clause)
            continue
        parsed = _parse_clause(clause, concurrent)
        if parsed is None:
            other.append(clause)
            if clause.lower().startswith("or "):
                # "...; or consent of instructor" is an alternative to everything.
                clauses = [replace(item, has_other_alternative=True) for item in clauses]
            continue
        clauses.extend(_split_required(parsed))
        if re.search(r"\band\s+(?:consent|permission|approval)\b", clause, re.IGNORECASE):
            other.append(clause)
    return ParsedPrerequisites(clauses, other, recommendations)


def _split_required(clause: PrereqClause) -> list[PrereqClause]:
    """Turn "A and (B or C)" into two clauses, so a student who has A is told
    only about B or C."""
    if not isinstance(clause.expr, AllOf) or clause.has_other_alternative or clause.ambiguous:
        return [clause]
    return [replace(clause, expr=part) for part in clause.expr.parts]


def _split_clauses(text: str) -> list[str]:
    # "Concurrent enrollment in X or credit in Y" is one OR clause.
    text = _OR_CREDIT_IN.sub(" or ", text)
    text = _CONCURRENT.sub(f";{_MARK}", text)
    text = _CREDIT_IN.sub(";", text)
    return [part.strip() for part in _CLAUSE_BREAK.split(text) if part.strip()]


def _parse_clause(clause: str, concurrent: bool) -> PrereqClause | None:
    list_or = bool(_LIST_OR_EQUIVALENT.search(clause))
    tokens = _tokenize(_EQUIVALENT.sub(" ", clause))
    if not any(kind == "course" for kind, _ in tokens):
        return None

    tokens, dangling = _drop_dangling(tokens)
    # "A, B or consent of instructor": the final "or" makes this an OR list.
    parser = _Parser(tokens, comma_is_or=list_or or "or" in dangling)
    expr = parser.parse()
    return PrereqClause(
        expr,
        concurrent_ok=concurrent,
        has_other_alternative=bool({"or", "commaor"} & dangling),
        ambiguous=parser.ambiguous,
    )


def _tokenize(clause: str) -> list[tuple[str, str]]:
    found = [(start, "course", course_id) for start, _, course_id in find_course_mentions(clause)]
    found += [
        (match.start(), match.lastgroup or "", match.group())
        for match in _TOKEN.finditer(clause)
    ]
    return [(kind, value) for _, kind, value in sorted(found)]


_CONNECTORS = {"and", "or", "slash", "comma", "commaand", "commaor"}


def _drop_dangling(
    tokens: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], set[str]]:
    """Remove connectors left behind by non-course text and report their kinds.

    A dangling "or" means the catalog accepts something that is not a course
    ("or junior standing"), which must not be reported as a missing course.
    """
    result = list(tokens)
    dangling: set[str] = set()
    while result and result[0][0] in _CONNECTORS:
        dangling.add(result.pop(0)[0])
    while result and result[-1][0] in _CONNECTORS | {"oneof", "either", "comb", "lp"}:
        dangling.add(result.pop()[0])
    return result, dangling


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], *, comma_is_or: bool) -> None:
        self._tokens = tokens
        self._pos = 0
        self._comma_is_or = comma_is_or
        self.ambiguous = False

    def parse(self) -> Expr:
        parts: list[Expr] = []
        while self._pos < len(self._tokens):
            before = self._pos
            part = self._any()
            if part is not None:
                parts.append(part)
            if self._pos == before or self._peek() in {"commaand", "comma", "rp"}:
                self._pos += 1  # separator between AND parts, or a stray token
        return _combine(AllOf, parts)

    def _peek(self) -> str | None:
        return self._tokens[self._pos][0] if self._pos < len(self._tokens) else None

    def _or_follows(self) -> bool:
        """True when this comma belongs to an "A, B or C" list."""
        for kind, _ in self._tokens[self._pos + 1 :]:
            if kind in {"or", "commaor"}:
                return True
            if kind not in {"course", "comma"}:
                return False
        return self._comma_is_or

    def _any(self) -> Expr | None:
        start = self._pos
        parts = [self._all()]
        while (kind := self._peek()) is not None:
            if kind in {"or", "commaor"} or (kind == "comma" and self._or_follows()):
                self._pos += 1
                parts.append(self._all())
            else:
                break
        if len(parts) > 1 and self._has_bare_and(start, self._pos):
            self.ambiguous = True
        return _combine_optional(AnyOf, parts)

    def _has_bare_and(self, start: int, end: int) -> bool:
        """An "and" beside an "or" at the same level, not made explicit by
        parentheses or a "combination of" phrase."""
        depth = 0
        for kind, _ in self._tokens[start:end]:
            if kind == "comb":
                return False
            depth += {"lp": 1, "rp": -1}.get(kind, 0)
            if kind == "and" and depth == 0:
                return True
        return False

    def _all(self) -> Expr | None:
        parts = [self._atom()]
        while self._peek() == "and":
            self._pos += 1
            parts.append(self._atom())
        return _combine_optional(AllOf, parts)

    def _atom(self) -> Expr | None:
        kind = self._peek()
        if kind == "course":
            course_id = self._tokens[self._pos][1]
            self._pos += 1
            if self._peek() == "slash":  # "ECE 411/CS 433" binds tightest
                self._pos += 1
                return _combine_optional(AnyOf, [CourseReq(course_id), self._atom()])
            return CourseReq(course_id)
        if kind == "lp":
            self._pos += 1
            expr = self._any()
            if self._peek() == "rp":
                self._pos += 1
            return expr
        if kind in {"oneof", "either"}:
            self._pos += 1
            return self._choice_list()
        if kind == "comb":
            self._pos += 1
            return self._all()
        return None

    def _choice_list(self) -> Expr | None:
        """Items of "one of A, B or C"; every separator except AND means OR."""
        parts: list[Expr | None] = []
        while (kind := self._peek()) is not None:
            if kind == "course":
                parts.append(self._atom())
            elif kind in {"comma", "or", "commaor"}:
                following = (
                    self._tokens[self._pos + 1][0]
                    if self._pos + 1 < len(self._tokens)
                    else None
                )
                if following != "course":
                    break  # e.g. "..., or a combination of ..."
                self._pos += 1
            else:
                break
        return _combine_optional(AnyOf, parts)


def _combine(kind: type[AllOf] | type[AnyOf], parts: list[Expr]) -> Expr:
    flat: list[Expr] = []
    for part in parts:
        flat.extend(part.parts if isinstance(part, kind) else (part,))
    unique = tuple(dict.fromkeys(flat))
    return unique[0] if len(unique) == 1 else kind(unique)


def _combine_optional(
    kind: type[AllOf] | type[AnyOf], parts: list[Expr | None]
) -> Expr | None:
    present = [part for part in parts if part is not None]
    return _combine(kind, present) if present else None


def _wrap(part: Expr, kind: type[AllOf] | type[AnyOf]) -> str:
    return f"({part})" if isinstance(part, kind) else str(part)
