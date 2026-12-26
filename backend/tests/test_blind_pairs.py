import json

import pytest

from scripts.blind_pairs import gain, make


def _files(tmp_path):
    paths = []
    for n in (0, 1):
        rows = [{"id": f"c{i}", "persona": "p", "completed": [], "turns": [
            {"question": "q", "answer": "same"}, {"question": "q", "answer": f"system {n}"}]} for i in range(20)]
        paths.append(tmp_path / f"{n}.json")
        paths[n].write_text(json.dumps(rows))
    make(*paths, tmp_path, 7)
    return paths


def test_the_gain_belongs_to_the_system_and_not_to_the_letter(tmp_path) -> None:
    paths = _files(tmp_path)
    sheet = json.loads((tmp_path / "sheet_p.json").read_text())
    assert {row["A"][1]["answer"] for row in sheet} == {"system 0", "system 1"}  # the order is mixed
    scores = [{"id": row["id"], "turn": 2} | {side: 4 if row[side][1]["answer"] == "system 1" else 3 for side in "AB"} for row in sheet]
    (tmp_path / "scores_judge.json").write_text(json.dumps(scores))
    result = gain(*paths, tmp_path, draws=200)
    assert result["turns"] == 40 and result["same_answer"] == 20
    assert result["gain"] == result["low"] == result["high"] == 0.5 and result["second_better"] == 20


def test_a_turn_without_a_judge_is_an_error(tmp_path) -> None:
    with pytest.raises(ValueError, match="no judge"):
        gain(*_files(tmp_path), tmp_path)
