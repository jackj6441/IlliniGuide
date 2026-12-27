"""Mix two answer files into a blind A/B sheet for judges.

    python -m scripts.blind_pairs first.json second.json --out DIR --seed 7

Writes DIR/sheet_<persona>.json, where each conversation shows the systems as
A and B in random order, and DIR/key.json, which the judges must not see.
A conversation keeps one order, because a follow-up refers to that system's own
earlier answer. ``score`` reads the judges' files back.

    python -m scripts.blind_pairs --gain first.json second.json DIR [first.json second.json DIR ...]

prints the mean gain of the second system per turn, in total and by persona, with a 95%
interval from resampling whole conversations, because the turns of one are not
independent. Turns with the same answer from both need no judge: their gain is 0. With
several rounds of the same questions, each turn counts with its mean over the rounds.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean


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


def turn_gains(first: Path, second: Path, out: Path) -> dict[tuple[str, str, int], float]:
    """Gain of the second system for each (persona, conversation, turn), mean of the judges."""
    key = json.loads((out / "key.json").read_text())
    judged: dict[tuple[str, int], list[float]] = {}
    for path in sorted(out.glob("scores_*.json")):
        for row in json.loads(path.read_text()):
            by_system = {key[row["id"]][side]: float(row[side]) for side in "AB"}
            judged.setdefault((row["id"], row["turn"]), []).append(by_system[1] - by_system[0])
    other = {c["id"]: c["turns"] for c in json.loads(second.read_text())}
    gains = {}
    for conversation in json.loads(first.read_text()):
        item = conversation["id"]
        for turn, (a, b) in enumerate(zip(conversation["turns"], other[item], strict=True), 1):
            same = a["answer"] == b["answer"]
            if not same and (item, turn) not in judged:
                raise ValueError(f"no judge for {item}, turn {turn}")
            gains[conversation["persona"], item, turn] = 0.0 if same else mean(judged[item, turn])
    return gains


def interval(gains: dict[tuple[str, str, int], float], draws: int = 10_000) -> dict[str, float]:
    conversations: dict[str, list[float]] = {}
    for (_, item, _), value in gains.items():
        conversations.setdefault(item, []).append(value)
    groups = list(conversations.values())
    pick = random.Random(0)
    means = sorted(mean(g for c in pick.choices(groups, k=len(groups)) for g in c) for _ in range(draws))
    return {
        "turns": len(gains), "gain": round(mean(gains.values()), 3),
        "low": round(means[round(0.025 * draws)], 3), "high": round(means[round(0.975 * draws) - 1], 3),
        "second_better": sum(g > 0 for g in gains.values()), "first_better": sum(g < 0 for g in gains.values()),
    }


def gain(rounds: list[tuple[Path, Path, Path]], draws: int = 10_000) -> dict[str, dict[str, float]]:
    """For all turns and for each persona; a turn counts with its mean over the rounds."""
    each = [turn_gains(*paths) for paths in rounds]
    gains = {turn: mean(one[turn] for one in each) for turn in each[0]}
    result = {"all": interval(gains, draws)}
    for persona in sorted({turn[0] for turn in gains}):
        result[persona] = interval({turn: g for turn, g in gains.items() if turn[0] == persona}, draws)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gain", action="store_true")
    args = parser.parse_args()
    if args.gain:
        if not args.files or len(args.files) % 3:
            parser.error("--gain needs: first.json second.json DIR, for each round")
        rounds = [tuple(args.files[n:n + 3]) for n in range(0, len(args.files), 3)]
        for name, row in gain(rounds).items():
            print(name, json.dumps(row))
    elif args.out is None or len(args.files) not in (0, 2):
        parser.error("give two answer files and --out DIR, or only --out DIR to score")
    elif args.files:
        make(*args.files, args.out, args.seed)
    else:
        print(json.dumps(score(args.out), indent=1))


if __name__ == "__main__":
    main()
