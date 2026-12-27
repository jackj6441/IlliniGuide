from datetime import date

import pytest

from app.services.agent.background import about_policy, calendar, courses_by_name, names_of, next_term
from app.services.agent.grounding import _invented, _planned_too_early
from app.services.agent.loop import _repeats
from app.services.agent.toolbox import Toolbox


def box(said="", today=date(2026, 12, 27)):
    return Toolbox(catalog=None, done=[], said=said, today=today)


def test_the_next_semester_follows_the_calendar():
    assert next_term(date(2026, 12, 27)) == ("Spring", 2027)
    assert next_term(date(2027, 1, 5)) == ("Fall", 2027)
    assert "December 2026" in calendar(date(2026, 12, 27))


@pytest.mark.parametrize("question, found", [
    ("could I continue on to the data structures course afterwards?", {"Data Structures": "CS 225"}),
    ("which one first, that or data structures", {"Data Structures": "CS 225"}),
    ("机器学习这门课难吗", {"Machine Learning": "CS 446"}),
    ("I'm interested in machine learning, what now?", {}),
    ("what uses probability a lot?", {}),
])
def test_a_course_named_by_its_subject(question, found):
    assert courses_by_name(question) == found


def test_math_courses_get_their_names():
    assert names_of("needs MATH 112") == "Names of courses outside the catalog: MATH 112 = Algebra, not calculus."
    assert names_of("needs CS 225") is None


def test_questions_about_rules_get_no_rule():
    assert about_policy("i want to double major in cs and ece is that allowed")
    assert about_policy("can I switch into CS later")
    assert about_policy("is CS 225 a major commitment") is None


@pytest.mark.parametrize("sentence, wrong", [
    ("The earliest you can take ECE 210 is Fall 2026.", True),
    ("The earliest you can take ECE 210 is Fall 2027.", False),
    ("Spring 2026 had an average GPA of 3.59.", False),
])
def test_no_plan_for_a_semester_that_is_over(sentence, wrong):
    assert bool(_planned_too_early(sentence, box())) == wrong


@pytest.mark.parametrize("sentence, ids, said, wrong", [
    ("Students often report 10–15 hours per week.", [], "", True),
    ("With your job of 15 hours per week, take one course.", [], "i work 15 hrs", False),
    ("Yes, double-majoring in CS and ECE is allowed at UIUC.", [], "", True),
    ("An advisor can tell you whether a double major is allowed.", [], "", False),
    ("CS 173 has a lower average GPA, which suggests it is relatively easy.", ["CS 173"], "", True),
    ("ECE 210 has a lower average GPA, so ECE 220 is the easier one.", ["ECE 210", "ECE 220"], "", False),
])
def test_claims_the_catalog_cannot_support(sentence, ids, said, wrong):
    assert bool(_invented(sentence, ids, box(said))) == wrong


def test_the_same_answer_twice_is_noticed():
    text = "The best fit for you is **CS 105**, which is designed for students without programming experience. It requires **MATH 112**."
    assert _repeats(text, [text])
    assert not _repeats(text, ["Take CS 124."]) and not _repeats(text, [])
