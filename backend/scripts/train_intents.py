"""Train and evaluate the intent classifier.

    python -m scripts.train_intents --onnx-dir DIR [--evaluate]

``--evaluate`` reports leave-one-author-out accuracy: the examples were
written by several authors, and each is tested by a model that never saw that
author's phrasing. Needs scikit-learn (part of the ``embeddings`` extra).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression

from app.services.advisor.intents import CHINESE, CONTEXTS, EMBEDDING_WEIGHT, HASH_SIZE, MODEL_PATH, hashed, plain
from app.services.rag.embeddings import OnnxBackend

CHATTER_PATH = MODEL_PATH.with_name("chatter.txt")
DATA = Path(__file__).resolve().parents[1] / "data" / "intents.v1.jsonl"


def features(rows: list[dict], vectors: np.ndarray, idf: np.ndarray | None):
    grams = [hashed(plain(row["text"])) for row in rows]
    pointers = np.cumsum([0, *(len(item) for item in grams)])
    keys = np.array([key for item in grams for key in item])
    values = np.array([value for item in grams for value in item.values()])
    text = csr_matrix((values, keys, pointers), shape=(len(rows), HASH_SIZE))
    if idf is None:
        seen = np.asarray((text > 0).sum(axis=0)).ravel()
        idf = np.log((1 + len(rows)) / (1 + seen)) + 1
        idf /= idf.mean()
    text = csr_matrix(text.multiply(idf))
    context = csr_matrix([[float(row["context"] == name) for name in CONTEXTS] for row in rows])
    return hstack([text, context]).tocsr(), csr_matrix(vectors * EMBEDDING_WEIGHT), idf


def fit(rows: list[dict], x, strength: float = 3):
    """A row with two intents is one example of each."""
    index = [i for i, row in enumerate(rows) for _ in row["intents"]]
    labels = [label for row in rows for label in row["intents"]]
    weight = [1 / len(row["intents"]) for row in rows for _ in row["intents"]]
    model = LogisticRegression(C=strength, max_iter=200, tol=1e-3, class_weight="balanced")
    return model.fit(x[index], labels, sample_weight=weight)


def score(rows: list[dict], vectors: np.ndarray, train: np.ndarray, test: np.ndarray, strength: float) -> dict[str, float]:
    some = lambda index: [rows[i] for i in index]  # noqa: E731
    text, vector, idf = features(some(train), vectors[train], None)
    text_test, vector_test, _ = features(some(test), vectors[test], idf)
    result = {}
    for name, a, b in (("text", text, text_test), ("full", hstack([text, vector]).tocsr(), hstack([text_test, vector_test]).tocsr())):
        model = fit(some(train), a, strength)
        ranked = model.classes_[np.argsort(-model.predict_proba(b), axis=1)]
        wanted = [set(rows[i]["intents"]) for i in test]
        result[f"{name}_top1"] = float(np.mean([r[0] in w for r, w in zip(ranked, wanted)]))
        result[f"{name}_top3"] = float(np.mean([bool(set(r[:3]) & w) for r, w in zip(ranked, wanted)]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    vectors = np.array(OnnxBackend(args.onnx_dir).embed([plain(row["text"]) for row in rows]))
    if args.evaluate:
        chinese = np.array([bool(CHINESE.search(row["text"])) for row in rows])
        author = np.array([row["author"] for row in rows])
        for name in sorted(set(author)):
            for language, mask in (("English", ~chinese), ("Chinese", chinese)):
                test = np.where((author == name) & mask)[0]
                if len(test) >= 50:
                    result = score(rows, vectors, np.where((author != name) & mask)[0], test, 10 if language == "Chinese" else 3)
                    print(f"{language}, author {name}, n={len(test)}", {k: round(v, 3) for k, v in result.items()}, flush=True)
        return
    chinese = np.array([bool(CHINESE.search(row["text"])) for row in rows])
    saved = {}
    for name, mask in (("full", ~chinese), ("text", ~chinese), ("chinese", chinese)):
        index = np.where(mask)[0]
        chosen = [rows[i] for i in index]
        x, vector, idf = features(chosen, vectors[index], None)
        model = fit(chosen, hstack([x, vector]).tocsr() if name == "full" else x, 10 if name == "chinese" else 3)
        saved |= {
            "labels": np.array(model.classes_, dtype="U20"), f"{name}_idf": idf.astype(np.float16),
            f"{name}_w": model.coef_.astype(np.float16), f"{name}_b": model.intercept_.astype(np.float32),
        }
    np.savez_compressed(MODEL_PATH, **saved)
    # Words students use in every kind of question say nothing about a subject.
    uses = Counter(word for row in rows for word in set(re.findall(r"[a-z][a-z-]{4,}", row["text"].lower())))
    CHATTER_PATH.write_text("\n".join(sorted(word for word, count in uses.items() if count >= 3)) + "\n", encoding="utf-8")
    print(f"{len(rows)} examples, {len(saved["labels"])} intents, {MODEL_PATH.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
