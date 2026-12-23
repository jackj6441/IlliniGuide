"""Conversation engine: answers that need the whole catalog or the last answer.

``respond`` returns a finished reply, or ``None`` when the ordinary
router -> tools -> LLM pipeline should answer. See docs/advisor_engine.md.
"""

from app.services.advisor.engine import Reply, respond

__all__ = ["Reply", "respond"]
