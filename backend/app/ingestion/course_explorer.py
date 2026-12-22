"""Read ECE/CS catalog data from the official UIUC Course Explorer API.

``/catalog/{year}/{term}/{subject}.xml?mode=cascade`` returns every course of
a subject in one response, with title, description, credit hours and the
prerequisite sentence. It replaces scraping catalog.illinois.edu, which now
answers scripted requests with a bot challenge that we must not work around.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from app.ingestion.catalog_details import CatalogCourseRecord
from app.ingestion.course_catalog import normalize_whitespace


API_ROOT = "https://courses.illinois.edu/cisapp/explorer/catalog"
# Resolves to the most recent term that offers the course.
COURSE_PAGE = "https://courses.illinois.edu/schedule/DEFAULT/DEFAULT/{subject}/{number}"
_PREREQUISITE = re.compile(r"\bPrerequisite(?:\(s\)|s)?\s*:\s*", re.IGNORECASE)


def catalog_url(year: int, term: str, subject: str) -> str:
    return f"{API_ROOT}/{year}/{term}/{subject}.xml?mode=cascade"


def course_page_url(course_id: str) -> str:
    subject, number = course_id.split()
    return COURSE_PAGE.format(subject=subject, number=number)


def fetch_catalog_xml(year: int, term: str, subject: str) -> str:
    request = Request(
        catalog_url(year, term, subject), headers={"User-Agent": "course-catalog-client/1.0"}
    )
    with urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def parse_catalog_xml(xml_text: str, *, subject: str) -> list[CatalogCourseRecord]:
    """Parse one cascade response; raise if it holds no course of ``subject``.

    An empty result means the endpoint changed or returned an error page.
    Failing loudly keeps such a response from replacing a good snapshot.
    """
    records = list(_records(ElementTree.fromstring(xml_text).iter(), subject))
    if not records:
        raise ValueError(f"No {subject} courses found in the Course Explorer response")
    return records


def _records(
    elements: Iterable[ElementTree.Element], subject: str
) -> Iterable[CatalogCourseRecord]:
    for element in elements:
        if not element.tag.endswith("cascadingCourse"):
            continue
        course_id = normalize_whitespace(element.get("id") or "")
        title = normalize_whitespace(element.findtext("label") or "")
        department, _, number = course_id.partition(" ")
        if department != subject or not number or not title:
            continue
        body = normalize_whitespace(element.findtext("description") or "")
        description, prerequisites = split_prerequisites(body)
        credit_hours = normalize_whitespace(element.findtext("creditHours") or "")
        yield CatalogCourseRecord(
            course_id=course_id,
            department=department,
            course_number=number,
            title=title,
            prerequisites=prerequisites,
            description=description,
            credit_hours=credit_hours.rstrip(".") or None,
        )


def split_prerequisites(body: str) -> tuple[str | None, str | None]:
    match = _PREREQUISITE.search(body)
    if match is None:
        return body or None, None
    return body[: match.start()].strip() or None, body[match.end() :].strip() or None
