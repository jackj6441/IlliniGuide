"""Build the versioned corpus snapshot that deployments load.

    python -m scripts.build_corpus_snapshot --year 2026 --term fall

Sources: the official Course Explorer API (catalog) and the public UIUC GPA
dataset. The output is committed, so a deployment never depends on either
site being reachable, and a data change is reviewable as a diff.

GPA rows are aggregated per course and term. Cross-listed ids ("Same as
CS 425.") are one class, so they share the pooled grades of all their ids, and an id that only says "See
MATH 413." gets its description and prerequisites from that listing. Instructor
names are dropped on purpose: v1 has no feature that needs them.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from app.ingestion.cross_listing_stubs import missing_primary_subjects, resolve_stubs
from app.ingestion.course_explorer import (
    catalog_url,
    course_page_url,
    fetch_catalog_xml,
    parse_catalog_xml,
)
from app.services.tools.cross_listing import cross_listed_ids


SUBJECTS = ("ECE", "CS")
GPA_CSV_URL = (
    "https://raw.githubusercontent.com/wadefagen/datasets/main/gpa/uiuc-gpa-dataset.csv"
)
GPA_PAGE_URL = "https://github.com/wadefagen/datasets/tree/main/gpa"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "corpus.v1.json"
GRADE_POINTS = {
    "A+": 4.0, "A": 4.0, "A-": 3.67, "B+": 3.33, "B": 3.0, "B-": 2.67, "C+": 2.33,
    "C": 2.0, "C-": 1.67, "D+": 1.33, "D": 1.0, "D-": 0.67, "F": 0.0,
}


def aggregate_gpa(
    csv_text: str, *, same_class: dict[str, set[str]], since_year: int
) -> list[dict[str, Any]]:
    """Student-weighted GPA per (course, term). Withdrawals carry no grade.

    ``same_class`` maps each catalog course to every id it is graded under,
    itself included.
    """
    courses_by_graded_id: dict[str, set[str]] = defaultdict(set)
    for course_id, graded_ids in same_class.items():
        for graded_id in graded_ids:
            courses_by_graded_id[graded_id].add(course_id)

    points: dict[tuple[str, str], float] = defaultdict(float)
    students: dict[tuple[str, str], int] = defaultdict(int)
    for row in csv.DictReader(StringIO(csv_text)):
        course_ids = courses_by_graded_id.get(f"{row['Subject']} {row['Number']}")
        if not course_ids or int(row["Year"]) < since_year:
            continue
        counts = {grade: int(row[grade] or 0) for grade in GRADE_POINTS}
        row_points = sum(GRADE_POINTS[grade] * count for grade, count in counts.items())
        for course_id in course_ids:
            points[course_id, row["YearTerm"]] += row_points
            students[course_id, row["YearTerm"]] += sum(counts.values())
    return [
        {
            "course_id": course_id,
            "term": term,
            "average_gpa": round(points[course_id, term] / count, 4),
            "num_students": count,
        }
        for (course_id, term), count in sorted(students.items())
        if count > 0
    ]


def build_snapshot(
    catalog_xml: dict[str, str],
    gpa_csv: str,
    *,
    fetch_subject: Callable[[str], str],
    year: int,
    term: str,
    gpa_since: int,
    fetched_at: datetime,
) -> dict[str, Any]:
    records = [
        record
        for subject, xml_text in catalog_xml.items()
        for record in parse_catalog_xml(xml_text, subject=subject)
    ]
    listings = {record.course_id: record for record in records}
    for subject in missing_primary_subjects(records):
        for record in parse_catalog_xml(fetch_subject(subject), subject=subject):
            listings[record.course_id] = record
    records = resolve_stubs(records, listings)
    courses = [
        {**asdict(record), "source_url": course_page_url(record.course_id)}
        for record in sorted(records, key=lambda item: item.course_id)
    ]
    course_ids = {course["course_id"] for course in courses}
    if len(course_ids) != len(courses):
        raise ValueError("Duplicate course ids in the catalog response")
    same_class = {
        course["course_id"]: {course["course_id"], *cross_listed_ids(course["description"])}
        for course in courses
    }
    return {
        "schema_version": 1,
        "catalog_term": f"{term.capitalize()} {year}",
        "fetched_at": fetched_at.isoformat(timespec="seconds"),
        "sources": {
            "catalog": [catalog_url(year, term, subject) for subject in catalog_xml],
            "gpa": GPA_PAGE_URL,
        },
        "gpa_since_year": gpa_since,
        "courses": courses,
        "gpa": aggregate_gpa(gpa_csv, same_class=same_class, since_year=gpa_since),
    }


def fetch_gpa_csv(url: str = GPA_CSV_URL) -> str:
    request = Request(url, headers={"User-Agent": "course-catalog-client/1.0"})
    with urlopen(request, timeout=120) as response:
        # Instructor names are Windows-1252 encoded in the published file.
        return response.read().decode("cp1252")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the versioned corpus snapshot.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--term", choices=("spring", "summer", "fall", "winter"), required=True)
    parser.add_argument("--gpa-since", type=int, default=2021)
    parser.add_argument("--min-courses", type=int, default=300)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    def fetch_subject(subject: str) -> str:
        return fetch_catalog_xml(args.year, args.term, subject)

    snapshot = build_snapshot(
        {subject: fetch_subject(subject) for subject in SUBJECTS},
        fetch_gpa_csv(),
        fetch_subject=fetch_subject,
        year=args.year,
        term=args.term,
        gpa_since=args.gpa_since,
        fetched_at=datetime.now(UTC),
    )
    if len(snapshot["courses"]) < args.min_courses:
        raise SystemExit(
            f"Refusing to write: only {len(snapshot['courses'])} courses "
            f"(minimum {args.min_courses})."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(snapshot['courses'])} courses and {len(snapshot['gpa'])} GPA rows "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
