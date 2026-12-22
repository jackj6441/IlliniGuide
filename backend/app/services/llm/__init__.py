"""LLM client abstraction.

This package defines the unified interface all backend LLM calls must go
through. The rest of the codebase depends on the ``LLMClient`` protocol and
never talks to a specific provider SDK directly. Backends are chosen at
construction time via ``create_llm_client`` (reads ``LLM_BACKEND`` env var).

Backends:

- ``vllm_remote``: self-hosted vLLM over its OpenAI-compatible HTTP API.
- ``evidence_only``: no LLM; answers are rendered from tool results.
- ``mock``: deterministic echo for tests and local development.
- ``external_debug``: public provider, debugging only, never production.
"""

from app.services.llm.client import (
    LLMClient,
    MockLLMClient,
    create_llm_client,
)
from app.services.llm.schemas import LLMMessage, LLMResponse
from app.services.llm.vllm_backend import (
    VLLMBackendError,
    VLLMClientError,
    VLLMRemoteClient,
    VLLMServerError,
)

__all__ = [
    "LLMClient",
    "LLMMessage",
    "LLMResponse",
    "MockLLMClient",
    "VLLMBackendError",
    "VLLMClientError",
    "VLLMRemoteClient",
    "VLLMServerError",
    "create_llm_client",
]
