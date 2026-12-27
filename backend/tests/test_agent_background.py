from datetime import date

import pytest
from sqlalchemy.orm import Session

from app.db.session import create_db_engine
from app.services.advisor.catalog import load_catalog
from app.services.agent.background import about_policy, calendar, courses_by_name, gpa_target, names_of, next_term
from app.services.agent.fit import AMONG_THEM, adds_to, misses
from app.services.agent.grounding import _invented, _never_done, _planned_too_early
from app.services.agent.loop import _ABOUT_THE_CHECK, _courses_spoken_of
from app.services.agent.toolbox import Toolbox
from app.services.rag.embeddings import MockEmbeddingClient
from scripts.build_serverless_db import build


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
    ("Students often report 10–15 hours per week.", [], "a part time job like 15 hrs", True),
    ("None of them currently have open seats.", ["CS 410"], "", True),
    ("I can't see open seats.", [], "", False),
    ("Yes, double-majoring in CS and ECE is allowed at UIUC.", [], "", True),
    ("An advisor can tell you whether a double major is allowed.", [], "", False),
    ("CS 173 has a lower average GPA, which suggests it is relatively easy.", ["CS 173"], "", True),
    ("ECE 210 has a lower average GPA, so ECE 220 is the easier one.", ["ECE 210", "ECE 220"], "", False),
])
def test_claims_the_catalog_cannot_support(sentence, ids, said, wrong):
    assert bool(_invented(sentence, ids, box(said))) == wrong


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    path = tmp_path_factory.mktemp("fit") / "corpus.sqlite"
    build(path, MockEmbeddingClient())
    with Session(create_db_engine(f"sqlite:///{path}")) as session:
        return load_catalog(session)


def missed(catalog, text, question, *, among=(), answers=(), done=(), said=None):
    return "; ".join(misses(text, question, Toolbox(catalog, list(done), said=said or question), among, answers))


def test_the_same_answer_twice_is_noticed(catalog):
    text = "The best fit for you is **CS 105**, which is designed for students without programming experience. It requires **MATH 112**."
    assert "repeats" in missed(catalog, text, "I haven't taken math", answers=[text])
    assert not missed(catalog, text, "I haven't taken math", answers=["Take CS 124."])


def test_something_easier_is_not_the_hardest_course(catalog):
    assert "easier" in missed(catalog, "**ECE 391** fits best.", "i need a lighter one after this fall")
    assert not missed(catalog, "**CS 416** fits best.", "i need a lighter one after this fall")
    assert not missed(catalog, "**ECE 391** is hard.", "is ECE 391 easy")


def test_graduate_courses_only_for_those_who_ask(catalog):
    assert "undergraduate" in missed(catalog, "Take **ECE 534**.", "3rd year EE, what has high averages")
    assert not missed(catalog, "Take **ECE 534**.", "3rd year EE, any 500 level course")
    assert not missed(catalog, "Take **ECE 534**.", "first year PhD student, what next")


def test_which_of_them_is_about_them(catalog):
    among = ["ECE 476", "ECE 464"]
    assert AMONG_THEM.search("so which matters more?") and AMONG_THEM.search("if i only want two of the three")
    assert not AMONG_THEM.search("which is the best class for robotics")
    assert "ECE 431" in missed(catalog, "**ECE 476**, and also **ECE 431**.", "which matters more?", among=among)


@pytest.mark.parametrize("message, adds", [
    ("also have cs 225 and math 257", True),
    ("I already took 220, and I'm doing math 241 and phys 212 for sure so count those in the 12", True),
    ("I should have said that I haven't taken any college math either. Does that change your answer?", True),
    ("I haven't done 233 yet, does that matter for either of them?", False),
    ("ok and what about CS 374", False),
    ("Actually I changed my mind, security instead. Does that change anything?", False),
])
def test_a_message_that_only_adds_a_fact(message, adds):
    assert bool(adds_to(message, ["can i take cs 446?"])) == adds
    assert adds_to(message, []) is None


def test_courses_nobody_completed(catalog):
    student = Toolbox(catalog, ["ECE 411"], said="i did 411")
    assert _never_done("**ECE 512** requires **ECE 511** (already completed).", student)
    assert _never_done("You've completed **ECE 511**, so you can go on.", student)
    assert not _never_done("Once you've completed **ECE 511**, take **ECE 512**.", student)
    assert not _never_done("You have already completed **ECE 411**.", student)


def test_the_student_does_not_hear_about_the_check():
    assert _ABOUT_THE_CHECK.sub("", "You're right - I missed that you need more. Start with CS 124.") == "Start with CS 124."
    kept = "You're right — ECE 411 is not a prerequisite."
    assert _ABOUT_THE_CHECK.sub("", kept) == kept


def test_a_written_plan_keeps_prerequisites_first(catalog):
    plan = "**Spring 2027 (8 hours):**\n- **ECE 220: Computer Systems & Programming** (4 hours)\n- **ECE 391: Computer Systems Engrg** (4 hours)\n**Fall 2027:**\n- **ECE 385** (3 hours)"
    done = ["ECE 110", "ECE 120"]
    assert "ECE 391 in semester 1" in missed(catalog, plan, "put a plan together", done=done)
    fixed = plan.replace("- **ECE 391: Computer Systems Engrg** (4 hours)\n", "") + "\n- **ECE 391** (4 hours)"
    assert "in semester" not in missed(catalog, fixed, "put a plan together", done=done)


def test_a_light_answer_does_not_add_the_hardest_course(catalog):
    assert "ECE 391" in missed(catalog, "Take **CS 416** or **ECE 391**.", "i need a lighter one after this fall")


def test_both_of_them_means_the_pair_the_student_named(catalog):
    box = Toolbox(catalog, [])
    history, answers = ["Which is harder, ECE 476 or ECE 464?"], ["**ECE 464** is; it also needs **ECE 342**. **ECE 476** is easier."]
    assert _courses_spoken_of(box, answers, history, "Could I take both of them?") == ["ECE 476", "ECE 464"]
    assert _courses_spoken_of(box, answers, history, "which of those is best?") == ["ECE 464", "ECE 342", "ECE 476"]


def test_whether_two_as_are_enough():
    note = gpa_target("My GPA is 2.7 and I need to bring it up", "If I take two of those and get A's in both will I be over 3.0?")
    assert "6 new hours, only if they have at most 20" in note
    assert gpa_target("My GPA is 2.7", "which has a GPA above 3.5?") is None
    assert gpa_target("i want a course", "will I be over 3.0?") is None


def test_open_seats_are_not_a_search_result(catalog):
    box = Toolbox(catalog, [])
    assert _invented("Neither CS 431 nor CS 475 currently have open seats, as no course matches your filters.", [], box)
    assert not _invented("I don't have data on open seats.", [], box)
    assert _never_done("- **ECE 511: Computer Architecture** (already completed, so not included here).", box)
