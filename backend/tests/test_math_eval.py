import json

import pytest

from scripts.math_eval import by_chance, compare, final_number


@pytest.mark.parametrize(("text", "number"), [
    ("so 3 + 4 = 7\n#### 7", 7), ("#### $1,250.50 in total, not 3", 1250.5), ("The answer is **18**.", 18), ("#### -4", -4), ("I do not know", None), ("it is 12\n####", 12),
])
def test_the_final_number(text, number) -> None:
    assert final_number(text) == number


def test_only_changed_results_count(tmp_path) -> None:
    assert by_chance(5, 5) == 1 and by_chance(0, 10) == pytest.approx(2 / 1024) and by_chance(0, 0) == 1
    for name, rights in (("a", [1, 1, 0, 1]), ("b", [1, 0, 1, 1])):
        (tmp_path / name).write_text("".join(json.dumps({"right": bool(r), "text": name * i, "tokens": 10}) + "\n" for i, r in enumerate(rights)))
    row = compare(tmp_path / "a", tmp_path / "b")
    assert "| 75.0% | 75.0% | 1 | 1 | +0.0" in row and "| 25% | 10 |" in row  # both empty texts are equal
    (tmp_path / "c").write_text("")
    with pytest.raises(ValueError, match="different numbers"):
        compare(tmp_path / "a", tmp_path / "c")
