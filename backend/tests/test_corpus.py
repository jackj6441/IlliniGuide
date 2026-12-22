import json

import pytest

from app.ingestion.career_tags import tags_by_course
from app.ingestion.catalog_details import CatalogCourseRecord
from app.ingestion.corpus_snapshot import read_snapshot
from app.ingestion.course_explorer import parse_catalog_xml, split_prerequisites
from app.ingestion.cross_listing_stubs import missing_primary_subjects, resolve_stubs
from app.services.tools.directions import DIRECTION_LABELS
from app.services.tools.prereq_parser import parse_prerequisites
from app.services.tools.prereq_tools import evaluate_prerequisites
from scripts.bootstrap import DEFAULT_SNAPSHOT


_XML = """<ns2:subject xmlns:ns2="http://rest.cis.illinois.edu" id="ECE">
  <cascadingCourses>
    <cascadingCourse id="ECE 391">
      <label>Computer Systems Engineering</label>
      <description>Concepts of   systems. Prerequisite: ECE 220.</description>
      <creditHours>4 hours.</creditHours>
    </cascadingCourse>
    <cascadingCourse id="ECE 100"><label></label></cascadingCourse>
  </cascadingCourses>
</ns2:subject>"""


def test_course_explorer_response_is_parsed() -> None:
    (record,) = parse_catalog_xml(_XML, subject="ECE")

    assert record.course_id == "ECE 391"
    assert record.description == "Concepts of systems."
    assert record.prerequisites == "ECE 220."
    assert record.credit_hours == "4 hours"


def test_response_without_the_subject_fails_loudly() -> None:
    with pytest.raises(ValueError, match="No CS courses"):
        parse_catalog_xml(_XML, subject="CS")


def test_split_prerequisites_without_any() -> None:
    assert split_prerequisites("Just a description.") == ("Just a description.", None)
    assert split_prerequisites("") == (None, None)


@pytest.mark.parametrize(
    ("change", "message"), [({"schema_version": 2}, "schema_version"), ({"courses": []}, "no courses")]
)
def test_invalid_snapshot_is_rejected(tmp_path, change, message) -> None:
    payload = {
        "schema_version": 1,
        "catalog_term": "t",
        "sources": {"gpa": "u"},
        "courses": [{}],
        "gpa": [],
    }
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps({**payload, **change}))

    with pytest.raises(ValueError, match=message):
        read_snapshot(path)


# --- the committed snapshot ------------------------------------------------


@pytest.fixture(scope="module")
def snapshot():
    return read_snapshot(DEFAULT_SNAPSHOT)


def test_snapshot_rows_are_complete_and_consistent(snapshot) -> None:
    ids = [course["course_id"] for course in snapshot.courses]

    assert len(ids) == len(set(ids)) > 300
    assert all(course["title"] and course["source_url"] for course in snapshot.courses)
    assert {row["course_id"] for row in snapshot.gpa} <= set(ids)
    assert all(0 < row["average_gpa"] <= 4 and row["num_students"] > 0 for row in snapshot.gpa)


def test_snapshot_contains_no_instructor_names(snapshot) -> None:
    assert not any("instructor" in key.lower() for row in snapshot.gpa for key in row)


def test_every_career_tag_points_at_a_real_course_and_direction(snapshot) -> None:
    ids = {course["course_id"] for course in snapshot.courses}
    tags = tags_by_course()

    assert set(tags) <= ids
    used = {tag for values in tags.values() for tag in values}
    # gpu_programming only adds wording for retrieval; it is not a UI direction.
    assert used - {"gpu_programming"} == set(DIRECTION_LABELS)


def test_every_catalog_prerequisite_parses_without_losing_all_information(snapshot) -> None:
    for course in snapshot.courses:
        if course["prerequisites"]:
            parsed = parse_prerequisites(course["prerequisites"])
            assert parsed.clauses or parsed.other_requirements or parsed.recommendations, course


# --- entries that only say "See <primary listing>" --------------------------


def _record(course_id: str, description: str, prerequisites: str | None = None):
    department, number = course_id.split()
    return CatalogCourseRecord(
        course_id=course_id,
        department=department,
        course_number=number,
        title=course_id,
        description=description,
        prerequisites=prerequisites,
        credit_hours="4 hours",
    )


def test_stub_takes_content_from_its_primary_listing() -> None:
    stub = _record("CS 483", "Same as CSE 408 and ECE 408. See ECE 408.")
    primary = _record("ECE 408", "GPU programming. Same as CS 483 and CSE 408.", "ECE 220 or CS 225.")

    resolved, untouched = resolve_stubs([stub, primary], {"ECE 408": primary})

    assert resolved.prerequisites == "ECE 220 or CS 225."
    # Its own cross-listings, so CS 483 and ECE 408 still know each other.
    assert resolved.description == "GPU programming. Same as CSE 408 and ECE 408."
    assert untouched == primary


def test_primary_in_another_department_is_requested() -> None:
    stub = _record("CS 413", "Same as MATH 413. See MATH 413.")
    normal = _record("CS 429", "Identical to CS 428. See CS 428.", "CS 427.")

    assert missing_primary_subjects([stub, normal]) == ["MATH"]


def test_unresolvable_stub_never_looks_prerequisite_free() -> None:
    (resolved,) = resolve_stubs([_record("CS 413", "Same as MATH 413. See MATH 413.")], {})

    check = evaluate_prerequisites("CS 413", resolved.prerequisites, ["CS 225"])

    assert check.readiness == "unknown"


def test_committed_snapshot_has_no_stub_left(snapshot) -> None:
    assert not [c["course_id"] for c in snapshot.courses if "See " in (c["description"] or "")
                and (c["description"] or "").startswith("Same as")]
