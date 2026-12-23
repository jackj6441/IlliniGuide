"""What does the student want? A small trained classifier.

Rules matched the phrasings they were written for and little else: in blind
tests they scored no better than before. This model reads character and word
n-grams plus the MiniLM sentence vector that retrieval already uses, and
returns probabilities for 44 intents in about two milliseconds. It never
writes text: the answers are computed from the catalog.

Training: ``python -m scripts.train_intents`` (data in ``data/intents.v1.jsonl``).
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.services.rag.embeddings import BACKEND_MOCK, EmbeddingClient, get_default_embedding_client

MODEL_PATH = Path(__file__).with_name("intents.npz")
CONTEXTS = ("none", "one", "several", "plan")
HASH_SIZE = 1 << 14
EMBEDDING_WEIGHT = 3.0

_COURSE = re.compile(r"\b(?:ece|cs|math|stat|phys|cse|asrm|ie)\s*-?\s*\d{3}\b", re.IGNORECASE)
CHINESE = re.compile(r"[\u3400-\u9fff]")
# "What about CS 447?" says nothing alone.
_AND_THIS = re.compile(r"\s*(?:(?:and|ok|so)\s+)*(?:what|how) about\b", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])[1-5]\d\d(?!\d)(?!\s*-?level)")


def plain(text: str) -> str:
    """Hide which course is meant; only the phrasing matters here."""
    text = _NUMBER.sub(" crs ", _COURSE.sub(" crs ", text))
    # Chinese has no spaces: each character counts as a word.
    text = CHINESE.sub(r" \g<0> ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def hashed(text: str) -> dict[int, float]:
    """Word 1-3-grams and character 2-5-grams, hashed, each group unit length."""
    words = re.findall(r"[\w']+|\?", text)
    word_grams = [" ".join(words[i : i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)]
    char_grams = [
        f" {word} "[i : i + n] for word in text.split() for n in (2, 3, 4, 5) for i in range(len(word) + 3 - n)
    ]
    vector: dict[int, float] = {}
    for prefix, grams in (("w", word_grams), ("c", char_grams)):
        counts = Counter(zlib.crc32(f"{prefix}{gram}".encode()) % HASH_SIZE for gram in grams)
        values = {key: 1 + math.log(count) for key, count in counts.items()}
        norm = math.sqrt(sum(value * value for value in values.values())) or 1.0
        for key, value in values.items():
            vector[key] = vector.get(key, 0.0) + value / norm
    return vector


class IntentModel:
    """Linear weights over [hashed n-grams, context, sentence vector]."""

    def __init__(self, path: Path = MODEL_PATH) -> None:
        with np.load(path, allow_pickle=False) as saved:
            self.labels = [str(item) for item in saved["labels"]]
            # English with the sentence vector; English without it, for setups
            # whose embedding client is the hash mock; and Chinese, which
            # MiniLM does not understand.
            self._sets = {
                name: (saved[f"{name}_w"].astype(np.float32), saved[f"{name}_b"], saved[f"{name}_idf"].astype(np.float32))
                for name in ("full", "text", "chinese")
            }

    def predict(
        self, text: str, context: str, embedder: EmbeddingClient | None = None
    ) -> list[tuple[str, float]]:
        """Intents from the most to the least likely."""
        cleaned = plain(text)
        grams = hashed(cleaned)
        keys = np.fromiter(grams.keys(), dtype=np.int64, count=len(grams))
        chinese = bool(CHINESE.search(cleaned))
        real_vector = not chinese and embedder is not None and embedder.backend_name != BACKEND_MOCK
        weights, bias, idf = self._sets["chinese" if chinese else "full" if real_vector else "text"]
        values = np.fromiter(grams.values(), dtype=np.float32, count=len(grams)) * idf[keys]
        scores = weights[:, keys] @ values + bias + weights[:, HASH_SIZE + CONTEXTS.index(context)]
        if real_vector:
            assert embedder is not None
            vector = np.asarray(embedder.embed([cleaned])[0], dtype=np.float32)
            scores = scores + weights[:, HASH_SIZE + len(CONTEXTS) :] @ vector * EMBEDDING_WEIGHT
        scores = np.exp(scores - scores.max())
        scores /= scores.sum()
        order = np.argsort(-scores)
        return [(self.labels[i], float(scores[i])) for i in order]


@lru_cache(maxsize=1)
def _model() -> IntentModel:
    return IntentModel()


def predict(text: str, context: str) -> list[tuple[str, float]]:
    """The question is usually the last sentence, after some background, so
    that sentence is also read alone and the two opinions are averaged."""
    embedder = get_default_embedding_client()
    whole = _model().predict(text, context, embedder)
    parts = [part for part in re.split(r"[.?!。？！]+\s*|\n+", text) if len(part.strip()) > 3]
    if len(parts) < 2 or len(parts[-1].split()) < 4 and not CHINESE.search(parts[-1]) or _AND_THIS.match(parts[-1]):
        return whole
    asked = [part for part, mark in re.findall(r"([^.?!。？！\n]+)([.?!。？！]*)", text) if "?" in mark or "？" in mark]
    last = dict(_model().predict((asked or parts)[-1], context, embedder))
    merged = [(label, (chance + last[label]) / 2) for label, chance in whole]
    return sorted(merged, key=lambda item: -item[1])
