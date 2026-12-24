from contextvars import ContextVar
from dataclasses import dataclass


# True while the current call may be refused when the servers are full: the first
# call of an agent turn. Later ones carry work that a refusal would throw away.
sheddable: ContextVar[bool] = ContextVar("sheddable", default=False)


class LLMBusyError(Exception):
    """The servers are full and refused the call at once. Not a failure of theirs."""


VALID_ROLES = frozenset({"system", "user", "assistant"})


@dataclass(frozen=True)
class LLMMessage:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(
                f"Invalid message role {self.role!r}; expected one of "
                f"{sorted(VALID_ROLES)}."
            )
        if not isinstance(self.content, str):
            raise TypeError(
                f"LLMMessage.content must be str, got {type(self.content).__name__}."
            )


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    backend: str
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class ToolCall:
    """A function the model wants to run. ``arguments`` is its raw JSON text."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatMessage:
    """One model turn that may ask for tools."""

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cut_off: bool = False  # stopped at max_tokens, not where the model wanted to
