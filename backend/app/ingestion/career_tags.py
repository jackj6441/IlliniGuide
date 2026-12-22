"""Curated career-direction tags for ECE/CS courses.

Tags are an editorial judgement by this project, not official UIUC data. They
are listed by direction so a reviewer can audit one direction at a time.
Seminars, individual study, special topics and thesis courses are left
untagged on purpose: their content changes, so recommending them by direction
would be a guess.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Course


COURSES_BY_DIRECTION: dict[str, tuple[str, ...]] = {
    "ai_infra": (
        "ECE 408", "ECE 411", "ECE 423", "ECE 492", "ECE 508", "ECE 511", "ECE 527",
        "CS 420", "CS 425", "CS 433", "CS 483", "CS 484", "CS 508", "CS 533", "ECE 428",
    ),
    "ai_ml": (
        "ECE 364", "ECE 423", "ECE 448", "ECE 449", "ECE 494", "ECE 543", "ECE 566",
        "CS 307", "CS 440", "CS 441", "CS 442", "CS 443", "CS 444", "CS 446", "CS 447",
        "CS 540", "CS 542", "CS 545", "CS 546", "CS 547", "CS 562", "CS 568", "CS 582",
    ),
    "data_science": (
        "ECE 313", "ECE 365", "ECE 434", "ECE 449", "ECE 471", "ECE 561",
        "CS 107", "CS 277", "CS 307", "CS 361", "CS 410", "CS 411", "CS 412", "CS 416",
        "CS 434", "CS 470", "CS 510", "CS 511", "CS 512", "CS 513", "CS 514",
    ),
    "systems": (
        "ECE 385", "ECE 391", "ECE 408", "ECE 411", "ECE 428", "ECE 522", "ECE 541",
        "CS 233", "CS 340", "CS 341", "CS 411", "CS 421", "CS 423", "CS 424", "CS 425",
        "CS 426", "CS 431", "CS 435", "CS 511", "CS 523", "CS 525", "CS 526",
    ),
    "computer_architecture": (
        "ECE 385", "ECE 411", "ECE 425", "ECE 462", "ECE 511", "ECE 512", "ECE 522", "ECE 527",
        "CS 233", "CS 433", "CS 533", "CS 534",
    ),
    "software_engineering": (
        "ECE 220", "ECE 391", "ECE 478",
        "CS 126", "CS 128", "CS 222", "CS 225", "CS 341", "CS 409", "CS 411", "CS 421",
        "CS 427", "CS 428", "CS 429", "CS 465", "CS 476", "CS 477", "CS 497", "CS 527",
    ),
    "security": (
        "ECE 407", "ECE 419", "ECE 422", "ECE 424", "ECE 524",
        "CS 407", "CS 442", "CS 460", "CS 461", "CS 463", "CS 507", "CS 562", "CS 563",
    ),
    "networking": (
        "ECE 434", "ECE 435", "ECE 438", "ECE 439", "ECE 453", "ECE 479", "ECE 509", "ECE 567",
        "CS 434", "CS 435", "CS 436", "CS 437", "CS 438", "CS 439", "CS 537", "CS 538",
    ),
    "robotics_cv": (
        "ECE 426", "ECE 470", "ECE 484", "ECE 486", "ECE 489", "ECE 494", "ECE 515", "ECE 549",
        "ECE 587", "CS 444", "CS 445", "CS 452", "CS 543", "CS 544", "CS 588",
    ),
    "hardware": (
        "ECE 340", "ECE 342", "ECE 343", "ECE 385", "ECE 395", "ECE 423", "ECE 425", "ECE 427",
        "ECE 437", "ECE 441", "ECE 444", "ECE 462", "ECE 482", "ECE 483", "ECE 519", "ECE 527",
        "ECE 581", "ECE 582", "ECE 585", "CS 431",
    ),
    "signals": (
        "ECE 210", "ECE 310", "ECE 311", "ECE 401", "ECE 402", "ECE 403", "ECE 417", "ECE 418",
        "ECE 420", "ECE 459", "ECE 461", "ECE 463", "ECE 513", "ECE 537", "ECE 551", "ECE 562",
        "ECE 563", "CS 448", "CS 545",
    ),
    "power_energy": (
        "ECE 330", "ECE 333", "ECE 431", "ECE 443", "ECE 464", "ECE 469", "ECE 476", "ECE 530",
        "ECE 568", "ECE 573", "ECE 576", "ECE 588",
    ),
    "theory": (
        "ECE 374", "ECE 490", "ECE 526", "ECE 556", "ECE 563", "ECE 579",
        "CS 173", "CS 374", "CS 407", "CS 413", "CS 473", "CS 474", "CS 475", "CS 478", "CS 539",
        "CS 571", "CS 574", "CS 579", "CS 580", "CS 583", "CS 586",
    ),
    # Finer-grained evidence label; not a direction users pick.
    "gpu_programming": ("ECE 408", "ECE 508", "CS 483", "CS 508"),
}


def tags_by_course(
    courses_by_direction: Mapping[str, tuple[str, ...]] = COURSES_BY_DIRECTION,
) -> dict[str, list[str]]:
    tags: dict[str, list[str]] = {}
    for direction, course_ids in courses_by_direction.items():
        for course_id in course_ids:
            tags.setdefault(course_id, []).append(direction)
    return {course_id: sorted(values) for course_id, values in sorted(tags.items())}


CORE_COURSE_TAGS: dict[str, list[str]] = tags_by_course()


@dataclass(frozen=True)
class CareerTagSeedResult:
    rows_seen: int
    rows_updated: int
    rows_missing: int
    missing_course_ids: list[str]


def seed_core_career_tags(
    session: Session,
    tag_map: dict[str, list[str]] | None = None,
    *,
    commit: bool = True,
) -> CareerTagSeedResult:
    course_tags = tag_map or CORE_COURSE_TAGS
    rows_updated = 0
    missing_course_ids: list[str] = []

    for course_id, career_tags in course_tags.items():
        course = session.scalar(select(Course).where(Course.course_id == course_id))
        if course is None:
            missing_course_ids.append(course_id)
            continue

        course.career_tags = sorted(set(career_tags))
        rows_updated += 1

    if commit:
        session.commit()
    return CareerTagSeedResult(
        rows_seen=len(course_tags),
        rows_updated=rows_updated,
        rows_missing=len(missing_course_ids),
        missing_course_ids=missing_course_ids,
    )
