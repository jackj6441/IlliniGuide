from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.services.advisor.context import ConversationContext
from app.services.rag.normalize import normalize_course_id


# Bounds exist because these endpoints are public: they cap prompt size, DB
# work per request, and what an abusive client can make us embed.
MAX_MESSAGE_CHARS = 2000
MAX_HISTORY_TURNS = 6
MAX_COMPLETED_COURSES = 60
MAX_COMPARE_COURSES = 4
MAX_ANSWER_CHARS = 4000

Message = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS)
]


def _valid_course_ids(values: list[str]) -> list[str]:
    """Normalize ids; a ValueError here becomes a readable 422."""
    return list(dict.fromkeys(normalize_course_id(value) for value in values))


class Citation(BaseModel):
    source_name: str
    source_url: str
    course_id: str | None = None
    snippet: str


class ChatRequest(BaseModel):
    message: Message
    # The student's saved list of completed courses.
    completed_courses: list[str] = Field(default_factory=list, max_length=MAX_COMPLETED_COURSES)
    # Earlier questions in this conversation, oldest first. The client owns
    # them so the backend stays stateless; they only resolve references.
    history: list[Message] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)
    # The answers to the newest of those questions, oldest first. Only an LLM
    # reads them, so that "the second one" means something to it. The client
    # could change them, which affects nobody else's conversation.
    answers: list[Annotated[str, StringConstraints(max_length=MAX_ANSWER_CHARS)]] = Field(
        default_factory=list, max_length=MAX_HISTORY_TURNS
    )
    # ``context`` from the previous response, unchanged. It resolves "the second
    # one" and "anything else?". Optional.
    context: ConversationContext | None = None
    debug: bool = False

    _normalize_completed = field_validator("completed_courses")(_valid_course_ids)


class DebugTrace(BaseModel):
    intent: str
    tool_calls: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    recommendation_scores: list[dict[str, Any]]
    notes: list[str] = Field(default_factory=list)


AnswerMode = Literal["llm", "evidence_only", "llm_truncated"]


class ChatResponse(BaseModel):
    answer: str
    # How the text was produced, so a client never presents a template or a
    # cut-off answer as a complete LLM answer.
    answer_mode: AnswerMode
    citations: list[Citation]
    used_tools: list[str]
    debug_trace: DebugTrace | None
    latency_ms: int
    # Send this back with the next question.
    context: ConversationContext


class CompareRequest(BaseModel):
    course_ids: list[str] = Field(min_length=2, max_length=MAX_COMPARE_COURSES)
    dimension: str | None = Field(default=None, max_length=64)
    completed_courses: list[str] = Field(default_factory=list, max_length=MAX_COMPLETED_COURSES)

    _normalize_completed = field_validator("completed_courses")(_valid_course_ids)

    @field_validator("course_ids")
    @classmethod
    def _distinct_courses(cls, values: list[str]) -> list[str]:
        course_ids = _valid_course_ids(values)
        if len(course_ids) < 2:
            raise ValueError("Choose two different courses to compare")
        return course_ids


class CourseSummary(BaseModel):
    course_id: str
    title: str
    notes: list[str]


class CompareResponse(BaseModel):
    summary: str
    courses: list[CourseSummary]
    comparison: dict[str, Any]
    citations: list[Citation]


class RecommendRequest(BaseModel):
    target_direction: str = Field(min_length=1, max_length=64)
    completed_courses: list[str] = Field(default_factory=list, max_length=MAX_COMPLETED_COURSES)
    max_results: int = Field(default=5, ge=1, le=10)
    debug: bool = False

    _normalize_completed = field_validator("completed_courses")(_valid_course_ids)


class Recommendation(BaseModel):
    course_id: str
    title: str
    reason: str
    description: str | None = None
    average_gpa: float | None = None
    citations: list[Citation]


class RecommendResponse(BaseModel):
    recommendations: list[Recommendation]
    debug_scores: list[dict[str, Any]] | None


class DirectionOption(BaseModel):
    key: str
    label: str


class MetaResponse(BaseModel):
    """Facts the UI needs so it never hard-codes them."""

    catalog_term: str | None
    course_count: int
    directions: list[DirectionOption]
    debug_available: bool


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    # Component name -> "ok" or a short reason.
    checks: dict[str, str]
