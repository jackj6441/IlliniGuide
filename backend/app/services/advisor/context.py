"""What the last answer showed. The client sends it back with the next question.

The server stays stateless. The content is untrusted input like any other
request field: it is validated and bounded, and holds only course ids and
filters, never text that is shown or put in a prompt.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

CourseId = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2,4} \d{3}$")]
Key = Annotated[str, StringConstraints(pattern=r"^[a-z_]{1,40}$")]


class Selection(BaseModel):
    """Filters and order of a course list. Follow-ups change one field."""

    model_config = ConfigDict(extra="forbid")

    direction: Key | None = None
    # A career such as "quant", see goals.py. Its topics are in ``topics``.
    goal: Key | None = None
    topics: list[Key] = Field(default_factory=list, max_length=4)
    # Courses on any of the topics, instead of on all of them.
    any_topic: bool = False
    words: list[Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]{2,30}$")]] = Field(
        default_factory=list, max_length=4
    )
    subject: Literal["ECE", "CS"] | None = None
    level: int | None = Field(default=None, ge=1, le=5)
    max_level: int | None = Field(default=None, ge=1, le=5)
    credits: int | None = Field(default=None, ge=0, le=5)
    min_students: int | None = Field(default=None, ge=0, le=5000)
    graduate: bool = False
    min_gpa: float | None = Field(default=None, ge=0, le=4)
    max_gpa: float | None = Field(default=None, ge=0, le=4)
    no_math: bool = False
    no_projects: bool = False
    no_labs: bool = False
    # Must mention projects; must list no prerequisites; size of the last term.
    projects: bool = False
    no_prereqs: bool = False
    # Every listed prerequisite is met by this one course.
    only_needs: CourseId | None = None
    unwanted: list[Key] = Field(default_factory=list, max_length=4)
    recent_students: int | None = Field(default=None, ge=0, le=5000)
    open_only: bool = False
    requires: CourseId | None = None
    order: Literal["fit", "gpa_high", "gpa_low", "enrollment"] = "fit"
    limit: int = Field(default=5, ge=1, le=8)
    excluded: list[CourseId] = Field(default_factory=list, max_length=60)


class PlanOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    terms: int = Field(default=2, ge=1, le=6)
    per_term: int = Field(default=2, ge=1, le=5)
    max_hard: int = Field(default=1, ge=0, le=5)
    max_credits: int | None = Field(default=None, ge=1, le=24)


class ConversationContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["courses", "list", "plan"] = "courses"
    # In the order they were shown, so "the second one" can be resolved.
    courses: list[CourseId] = Field(default_factory=list, max_length=24)
    # What "it" and "that one" refer to, the most likely course first.
    focus: list[CourseId] = Field(default_factory=list, max_length=4)
    selection: Selection | None = None
    plan: list[Annotated[list[CourseId], Field(max_length=6)]] = Field(
        default_factory=list, max_length=6
    )
    options: PlanOptions | None = None
