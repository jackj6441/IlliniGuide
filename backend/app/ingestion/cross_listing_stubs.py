"""Fill in catalog entries that only point at another listing.

The catalog describes a cross-listed class once. Its other ids just say
"Same as CSE 408 and ECE 408. See ECE 408." and list no prerequisites. Taken
literally, CS 483 would look like a course anyone may take.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import replace

from app.ingestion.catalog_details import CatalogCourseRecord


# Parses to "other requirement", so the prerequisite check answers "unknown".
UNRESOLVED_PREREQUISITES = "Not shown in this listing; check the primary listing."
_STUB = re.compile(r"^(?P<same>Same as [^.]+\.) See (?P<primary>[A-Z]{2,4} \d{3})\.")
_SAME_AS = re.compile(r"\s*\bSame as [^.]+\.")


def primary_listing(record: CatalogCourseRecord) -> str | None:
    """Return the id a stub points at, or ``None`` for a normal entry."""
    match = _STUB.match(record.description or "")
    return match["primary"] if match and not record.prerequisites else None


def missing_primary_subjects(records: Iterable[CatalogCourseRecord]) -> list[str]:
    """Departments outside ``records`` that hold a stub's primary listing."""
    records = list(records)
    known = {record.department for record in records}
    primaries = filter(None, map(primary_listing, records))
    return sorted({primary.split()[0] for primary in primaries} - known)


def resolve_stubs(
    records: Iterable[CatalogCourseRecord], listings: Mapping[str, CatalogCourseRecord]
) -> list[CatalogCourseRecord]:
    return [_resolve(record, listings) for record in records]


def _resolve(
    record: CatalogCourseRecord, listings: Mapping[str, CatalogCourseRecord]
) -> CatalogCourseRecord:
    primary_id = primary_listing(record)
    if primary_id is None:
        return record
    primary = listings.get(primary_id)
    if primary is None:
        return replace(record, prerequisites=UNRESOLVED_PREREQUISITES)
    # The primary's own "Same as" names this id, not the primary's.
    same_as = _STUB.match(record.description or "")["same"]
    text = _SAME_AS.sub("", primary.description or "").strip()
    return replace(
        record,
        description=f"{text} {same_as}".strip(),
        prerequisites=primary.prerequisites,
    )
