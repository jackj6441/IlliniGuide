"""Tests of the planning. They need no GPU and no vLLM.

    python -m pytest kernels/test_grammar_draft.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
from ig_grammar_draft import draft_for, forced_tokens, rows_to_write  # noqa: E402


class Grammar:
    def __init__(self, forced, valid=None, terminated=False):
        self.matcher = SimpleNamespace(find_jump_forward_tokens=lambda: list(forced))
        self.valid, self.terminated = len(forced) if valid is None else valid, terminated

    def is_terminated(self):
        return self.terminated

    def validate_tokens(self, tokens):
        return tokens[: self.valid]


def request(grammar, drafted=(9, 9), finished=False):
    return SimpleNamespace(
        spec_token_ids=list(drafted), is_finished=lambda: finished,
        structured_output_request=SimpleNamespace(grammar=grammar),
    )


def test_forced_tokens_fit_the_draft():
    assert forced_tokens(Grammar([1, 2, 3]), 2) == [1, 2]
    assert forced_tokens(Grammar([1, 2, 3], valid=1), 4) == [1]
    assert forced_tokens(Grammar([]), 4) == []
    assert forced_tokens(Grammar([1], terminated=True), 4) == []
    assert forced_tokens(object(), 4) == []  # a grammar of another backend


def test_the_ngram_draft_stays_where_the_grammar_leaves_a_choice():
    assert draft_for(request(Grammar([1, 2])), 4, True) == [1, 2]
    assert draft_for(request(Grammar([])), 4, True) == [9, 9]
    assert draft_for(request(Grammar([1, 2])), 4, False) == [9, 9]  # still reasoning
    assert draft_for(request(Grammar([1, 2]), finished=True), 4, True) == [9, 9]


def test_only_real_tokens_overwrite_the_buffer():
    drafts = {"json": [1, 2], "text": [-1, -1, -1, -1], "none": [], "full": [1, 2, 3, 4]}
    assert rows_to_write(drafts, 4) == {"json": [1, 2, -1, -1], "full": [1, 2, 3, 4]}
