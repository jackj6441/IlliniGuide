"""Turn tool results into user-visible sources, for every intent."""

from __future__ import annotations

from collections.abc import Iterator

from app.schemas import Citation
from app.services.rag.chunker import DEFAULT_CATALOG_SOURCE, DEFAULT_GPA_SOURCE
from app.services.tools.dispatcher import DispatchedResults


MAX_CITATIONS = 16  # up to 8 courses, each with a catalog and a grade source
MAX_SNIPPET_CHARS = 320


def citations_from_results(results: DispatchedResults) -> list[Citation]:
    """One citation per (course, source), in the order evidence was found."""
    unique: dict[tuple[str | None, str], Citation] = {}
    for citation in _all_citations(results):
        unique.setdefault((citation.course_id, citation.source_name), citation)
    return list(unique.values())[:MAX_CITATIONS]


def _all_citations(results: DispatchedResults) -> Iterator[Citation]:
    if results.search_result is not None:
        for doc in results.search_result.docs:
            yield _citation(doc.course_id, doc.source_name, doc.source_url, doc.snippet)
    for profile in results.course_profiles.values():
        if profile is not None:
            yield _catalog(profile.course_id, profile.source_url, profile.description)
    if results.comparison is not None:
        for item in results.comparison.courses:
            yield _catalog(item.course_id, item.source_url, item.description)
    for check in results.prereq_checks.values():
        if check is not None:
            text = next((n for n in check.notes if n.startswith("Catalog text:")), None)
            yield _catalog(check.target_course, check.source_url, text)
    if results.recommendations is not None:
        for rec in results.recommendations.recommendations:
            yield _catalog(rec.course_id, rec.source_url, rec.description)
    if results.course_list is not None:
        for item in results.course_list.courses:
            yield _catalog(item.course_id, item.source_url, item.description)
    for gpa in results.gpa_stats.values():
        if gpa is not None and gpa.average_gpa is not None:
            snippet = f"{gpa.course_id}: average GPA {gpa.average_gpa:.2f}"
            yield _citation(gpa.course_id, DEFAULT_GPA_SOURCE, gpa.source_url, snippet)


def _catalog(course_id: str, url: str | None, text: str | None) -> Citation:
    return _citation(course_id, DEFAULT_CATALOG_SOURCE, url, text or course_id)


def _citation(course_id: str, name: str, url: str | None, text: str) -> Citation:
    snippet = " ".join(text.split())
    if len(snippet) > MAX_SNIPPET_CHARS:
        snippet = snippet[: MAX_SNIPPET_CHARS - 1].rstrip() + "…"
    return Citation(course_id=course_id, source_name=name, source_url=url or "", snippet=snippet)
