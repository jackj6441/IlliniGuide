"""Mix two answer files into a blind A/B sheet for judges.

    python -m scripts.blind_pairs first.json second.json --out DIR --seed 7

Writes DIR/sheet_<persona>.json, where each conversation shows the systems as
A and B in random order, and DIR/key.json, which the judges must not see.
A conversation keeps one order, because a follow-up refers to that system's own
earlier answer. ``score`` reads the judges' files back.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def make(first: Path, second: Path, out: Path, seed: int) -> None:
    pick = random.Random(seed)
    systems = [{c["id"]: c for c in json.loads(p.read_text())} for p in (first, second)]
    sheets: dict[str, list] = {}
    key = {}
    for item in sorted(systems[0]):
        order = [0, 1]
        pick.shuffle(order)
        key[item] = dict(zip("AB", order))
        a, b = (systems[n][item] for n in order)
        sheets.setdefault(a["persona"], []).append({
            "id": item, "completed": a["completed"],
            "A": [{"student": t["question"], "answer": t["answer"]} for t in a["turns"]],
            "B": [{"student": t["question"], "answer": t["answer"]} for t in b["turns"]],
        })
    out.mkdir(parents=True, exist_ok=True)
    for persona, rows in sheets.items():
        (out / f"sheet_{persona}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (out / "key.json").write_text(json.dumps(key))


def score(out: Path) -> dict[str, dict[str, float]]:
    """Judges write scores_<name>.json: [{"id", "turn", "A", "B"}]."""
    key = json.loads((out / "key.json").read_text())
    totals: dict[str, list[tuple[float, float]]] = {}
    for path in sorted(out.glob("scores_*.json")):
        for row in json.loads(path.read_text()):
            by_system = {key[row["id"]][side]: float(row[side]) for side in "AB"}
            totals.setdefault(path.stem, []).append((by_system[0], by_system[1]))
    totals["all"] = [pair for pairs in list(totals.values()) for pair in pairs]
    return {
        name: {
            "turns": len(pairs), "first": round(sum(p[0] for p in pairs) / len(pairs), 3),
            "second": round(sum(p[1] for p in pairs) / len(pairs), 3),
            "second_better": sum(p[1] > p[0] for p in pairs), "first_better": sum(p[0] > p[1] for p in pairs),
        }
        for name, pairs in totals.items() if pairs
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, nargs="?")
    parser.add_argument("second", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.first and args.second:
        make(args.first, args.second, args.out, args.seed)
    else:
        print(json.dumps(score(args.out), indent=1))


if __name__ == "__main__":
    main()
