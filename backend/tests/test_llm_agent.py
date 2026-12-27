"""The LLM tool loop, with a scripted model instead of a real one."""

import asyncio
import json
from datetime import date

import httpx
import pytest
from sqlalchemy.orm import Session

from app.db.session import create_db_engine
from app.observability.metrics import REGISTRY, observe_tool_calls
from app.observability.request_log import current_request_id, logger
from app.schemas import ChatRequest
from app.services.advising_service import build_chat_response
from app.services.advisor.catalog import load_catalog
from app.services.agent import run_agent, to_chinese
from app.services.advisor.phrases import letter
from app.services.advising_service import _choices
from app.services.advisor.phrases import Reply
from app.services.agent.grounding import _outside_the_limit, problems_in
from app.services.agent.toolbox import Toolbox, tool_schemas
from app.services.llm.schemas import ChatMessage, ToolCall
from app.services.llm.vllm_backend import VLLMRemoteClient, VLLMServerError
from app.services.rag.embeddings import MockEmbeddingClient, set_default_embedding_client
from app.services.tools.trace import ToolTraceCollector
from scripts.build_serverless_db import build


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    path = tmp_path_factory.mktemp("agent") / "corpus.sqlite"
    build(path, MockEmbeddingClient())
    return create_db_engine(f"sqlite:///{path}")


@pytest.fixture(scope="module")
def catalog(engine):
    with Session(engine) as session:
        return load_catalog(session)


@pytest.fixture
def box(catalog):
    return Toolbox(catalog, ["ECE 110", "ECE 120", "ECE 220", "CS 225"])


class ScriptedModel:
    backend_name = "vllm_remote"
    model_name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    async def chat(self, messages, tools, *, tool_choice, max_tokens):
        self.seen.append((list(messages), tool_choice))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, **arguments):
    return ChatMessage("", (ToolCall("c1", name, json.dumps(arguments)),))


def ask(model, box, question="what should I take", **more):
    trace = ToolTraceCollector()
    return asyncio.run(run_agent(model, box, question, trace, **more)), trace


# --- tools -----------------------------------------------------------------


def test_search_keeps_every_filter(box):
    text = box.call("search_courses", {"min_level": 500, "subject": "ECE", "max_gpa": 3.5})
    assert "ECE 512" in text and "ECE 585" in text and "ECE 428:" not in text and "/ ECE 428" not in text


def test_search_by_career_starts_with_the_core_course(box):
    lines = box.call("search_courses", {"about": "firmware", "can_take_now": True}).splitlines()
    assert "ECE 391" in lines[1]
    later = next((n for n, line in enumerate(lines) if line.startswith("Also about firmware")), len(lines))
    assert all("you have the listed prerequisites" in line or "no prerequisites" in line for line in lines[1:later])
    assert all("you still need" in line for line in lines[later + 1:])


@pytest.mark.parametrize("about", ["computer science", "CS 500-level courses", ""])
def test_a_topic_without_content_does_not_filter(box, about):
    text = box.call("search_courses", {"about": about, "subject": "CS", "min_level": 500, "max_gpa": 3.5})
    assert "CS 512" in text and "Without the" not in text


def test_search_by_course_id_finds_what_it_opens(box):
    text = box.call("search_courses", {"about": "ECE 210"})
    assert "ECE 310" in text and "ECE 316" not in text


def test_search_leaves_out_an_unwanted_topic(box):
    wanted = {"subject": "ECE", "min_level": 400, "max_level": 400, "min_gpa": 3.3}
    assert "ECE 486" in box.call("search_courses", wanted)
    text = box.call("search_courses", {**wanted, "avoid": "signals math"})
    assert text.startswith("Left out ") and "signal" not in text.split("\n", 1)[1].lower()


def test_an_empty_search_says_which_filter_blocks_it(catalog):
    text = Toolbox(catalog, []).call("search_courses", {"about": "video games", "can_take_now": True})
    assert "Without the can_take_now filter" in text and "CS 415" in text


def test_sorting_by_gpa_does_not_hide_small_courses(box):
    """It said that no 500-level ECE course averages under 3.5; five do, all with few students."""
    text = box.call("search_courses", {"subject": "ECE", "min_level": 500, "max_level": 500, "max_gpa": 3.5, "sort": "gpa_low"})
    assert text.startswith("5 courses match") and "ECE 512" in text and "Only 26 graded students" in text


def test_sorting_by_gpa_puts_small_courses_last(box):
    lines = box.call("search_courses", {"subject": "ECE", "min_level": 400, "max_level": 400, "sort": "gpa_high"}).splitlines()[1:]
    assert "Only" not in lines[0]


def test_a_search_for_a_course_id_describes_that_course_too(catalog):
    """"is 210 hard" was searched like this, found nothing, and the student read that ECE 210 does not exist."""
    text = Toolbox(catalog, []).call("search_courses", {"about": "ECE 210", "subject": "ECE", "min_level": 200, "max_level": 200, "can_take_now": True})
    assert text.startswith("ECE 210: Analog Signal Processing") and "average GPA 2.69" in text
    assert "No course matches. " not in text and "ECE 310" in text


def test_a_course_that_opens_nothing_still_exists(catalog):
    text = Toolbox(catalog, []).call("search_courses", {"about": "CS 525"})
    assert text.startswith("CS 525: Advanced Distributed Systems") and "No course matches" not in text


def test_a_prerequisite_outside_the_catalog_is_not_a_topic(box):
    text = box.call("search_courses", {"about": "MATH 417", "subject": "ECE"})
    assert "ECE 556" in text and "ECE 480" not in text


def test_a_search_says_what_can_be_taken_later(catalog):
    text = Toolbox(catalog, []).call("search_courses", {"about": "error correction", "can_take_now": True})
    assert "lacks a prerequisite" in text and "ECE 556" in text.split("lacks a prerequisite")[1]


def test_an_empty_search_shows_what_each_filter_hides(catalog):
    text = Toolbox(catalog, []).call("search_courses", {"about": "coding", "subject": "CS", "no_math": True, "credits": 3, "can_take_now": True})
    for part in ("Without the can_take_now filter", "CS 128", "Without the credits filter", "Without the no_math and no_projects filter", "CS 124"):
        assert part in text


def test_two_filters_that_block_together_are_dropped_together(catalog):
    text = Toolbox(catalog, []).call("search_courses", {"about": "MATH 417", "credits": 3, "can_take_now": True})
    assert "Without the can_take_now and credits filter" in text and "ECE 556" in text


@pytest.mark.parametrize("about", ["coding", "programming", "learn to code", "intro to programming classes", "Python"])
def test_a_beginner_who_wants_to_code_finds_the_first_course(catalog, about):
    assert "CS 124" in Toolbox(catalog, []).call("search_courses", {"about": about, "can_take_now": True})


def test_other_programming_topics_are_not_for_beginners(catalog):
    assert "CS 124" not in Toolbox(catalog, []).call("search_courses", {"about": "parallel programming"})


def test_an_unknown_argument_is_reported(box):
    text = box.call("search_courses", {"subject": "ECE", "prerequisites": "ECE 342"})
    assert text.startswith("There is no argument prerequisites in search_courses")


def test_a_course_named_from_memory_is_looked_up_for_the_rewrite(box):
    model = ScriptedModel(ChatMessage("Take **CS 361** for games."), ChatMessage("**CS 361** is about statistics."))
    answer, _ = ask(model, box)
    assert answer.text == "**CS 361** is about statistics."
    assert "CS 361" in model.seen[1][0][-1]["content"].split("\n\n", 1)[1]


def test_details_say_whether_this_student_can_take_it(box):
    text = box.call("course_details", {"course_ids": ["ece391", "CS 421", "CS 999"]})
    assert "The student: you have the listed prerequisites" in text
    assert "you still need" in text and "CS 999 is not in" in text


def test_check_plan_finds_a_wrong_order(catalog):
    box = Toolbox(catalog, ["CS 124", "CS 128", "MATH 221"])
    bad = box.call("check_plan", {"semesters": [["CS 225"], ["CS 173"]]})
    good = box.call("check_plan", {"semesters": [["CS 173"], ["CS 225"]]})
    assert "PROBLEMS: CS 225 in semester 1 still needs" in bad
    assert "PROBLEMS" not in good


def test_make_plan_respects_the_credit_limit(box):
    text = box.call("make_plan", {"wanted": ["ECE 391", "ECE 385", "CS 341"], "semesters": 2, "courses_per_semester": 3, "max_credits": 7})
    assert "The order is valid" in text
    hours = [int(line.split("(")[1].split()[0].split("-")[0]) for line in text.splitlines() if line.startswith("Semester")]
    assert hours and max(hours) <= 7


@pytest.mark.parametrize(
    ("name", "arguments"),
    [("search_courses", {"min_level": 9000}), ("course_details", {}), ("path_to_course", {"course_id": "hello"}), ("rm", {}), ("make_plan", {"wanted": "nothing"})],
)
def test_bad_calls_return_text_instead_of_raising(box, name, arguments):
    assert isinstance(box.call(name, arguments), str)


@pytest.mark.parametrize("value, words", [
    (4.0, "exactly A"), (3.46, "between B+ and A-"), (3.21, "between B and B+"), (3.0, "exactly B"), (1.5, "below C"),
])
def test_a_gpa_comes_with_its_place_among_the_letters(value, words):
    assert letter(value) == words


def test_a_first_step_says_which_course_it_is_for(catalog):
    # "You need discrete math. Take MATH 221 next" was read as: MATH 221 is discrete math.
    path = Toolbox(catalog, done=["CS 124"]).call("path_to_course", {"course_id": "CS 225"})
    assert "MATH 221 is for CS 173, not for CS 225 itself." in path
    assert "not for" not in Toolbox(catalog, done=["CS 124"]).call("path_to_course", {"course_id": "CS 173"})


def test_schemas_are_openai_functions():
    for item in tool_schemas():
        assert item["type"] == "function"
        assert item["function"]["parameters"]["type"] == "object"


# --- grounding ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ("Take **ECE 391** now.", None),
        ("**ECE 391** averages 2.82.", None),
        ("**ECE 391** averages about 2.8.", None),
        ("**ECE 391** averages 3.91.", "3.91"),
        ("**ECE 391** is harder than 411, which averages 2.99.", None),
        ("问 ECE \ufffd 助理。", "broken character"),
        ("Grades stay above 3.4 in recent terms.", None),
        ("You already meet its prerequisites, and it is easier compared to CS 421.", None),
        ("You have already completed **CS 374**, so relax.", "did not say they completed CS 374"),
        ("Once you have completed **CS 374**, take CS 421.", None),
        ("You have completed **CS 225**.", None),
        ("**CS 999** is great.", "CS 999"),
        ("**ECE 391: Digital Signal Magic** is next.", "is called Computer Systems Engineering"),
        ("**ECE 220** is a prerequisite for **ECE 391**.", None),
        ("**ECE 391** is a prerequisite for **ECE 470**.", "not a listed prerequisite of ECE 470"),
        ("**ECE 391** is not a prerequisite for **ECE 470**.", None),
        # The claim often comes one sentence after the course.
        ("**ECE 411** is a solid option. You have the prerequisites.", "can't take ECE 411 yet"),
        ("**ECE 411** is a solid option.\nIt averages well, and you meet the prerequisites.", "can't take ECE 411 yet"),
        ("**ECE 391** is a solid option. You have the prerequisites.", None),
        ("**ECE 411** is a solid option later. This plan ensures you meet all prerequisites.", None),
        ("After **ECE 391** you can take **ECE 411**. You have the prerequisites then.", None),
        ("You can take **ECE 411** next semester, a course with no prerequisites.", "ECE 411 has prerequisites: ECE 385"),
        ("It has no prerequisites and prepares you for **ECE 411**.", None),
        # Correct sentences of the model that were rejected: only the list right after "for" is claimed.
        ("**CS 173** is a prerequisite for **CS 225**, and you need to complete **CS 173** first.", None),
        ("Take **CS 173** to satisfy the prerequisites for **CS 225**, which is a prerequisite for **ECE 470**.", None),
        ("You can take **CS 225** if you have the prerequisites for **CS 225** (which you do, with **CS 173**).", None),
        ("**ECE 391** is a prerequisite for both **ECE 411** and **ECE 470**.", "not a listed prerequisite of ECE 470"),
        ("You can take **CS 421** now.", "can't take CS 421 yet"),
        ("You should take **CS 421** next semester.", "can't take CS 421 yet"),
        ("You should take **ECE 391** next semester.", None),
        ("You can take **CS 421** once you finish CS 374.", None),
        # Written by the model in the evaluation of December 2026.
        ("**ECE 391** averages 2.82, which is slightly above a B (3.0).", "2.82 is below 3.0"),
        ("**ECE 391** averages 2.82, which is above a B, but it's not unusually hard.", "2.82 is below 3.00"),
        ("**ECE 391** averages 2.82, which is below a B.", None),
        ("**ECE 391** has been gentler, with an average GPA of **2.82** compared to ECE 411's **2.99**.", "2.82 is below 2.99"),
        ("**ECE 411** has been gentler, with an average GPA of **2.99** compared to ECE 391's **2.82**.", None),
        ("**ECE 391** (2.82) is not gentler than **ECE 411** (2.99).", None),
        ("Some terms have higher averages (like 2.99) and others lower (like 2.82).", None),
        ("**ECE 391** has been gentler on grades compared to **ECE 411**.", "ECE 391 averages 2.82"),
        ("**ECE 411** has been gentler on grades compared to **ECE 391**.", None),
        ("**ECE 391** is easier to like than **ECE 411**.", None),
        ("Then take **MATH 221** or **MATH 220** to satisfy the discrete math requirement.", "MATH 221 does not count as discrete math; CS 173 does"),
        ("To fulfill the discrete math requirement, consider taking **MATH 221**.", "MATH 221 does not count"),
        ("You need MATH 221, linear algebra (such as MATH 257), and CS 225.", None),
        ("You'll need **MATH 221** and linear algebra like **MATH 257**.", None),
        ("**MATH 221** is not discrete math.", None),
    ],
)
def test_grounding_check(box, answer, problem):
    evidence = box.call("course_details", {"course_ids": ["ECE 391", "ECE 411", "ECE 470", "CS 421", "CS 374", "ECE 220"]})
    found = "; ".join(problems_in(answer, box, evidence))
    assert (problem in found) if problem else not found, found


# --- loop --------------------------------------------------------------------


def test_the_model_looks_up_then_answers(box):
    model = ScriptedModel(call("search_courses", about="embedded"), ChatMessage("Take **ECE 391** next."))
    answer, trace = ask(model, box)
    assert answer.text == "Take **ECE 391** next." and answer.courses == ["ECE 391"]
    assert trace.tool_names() == ["llm_chat", "search_courses", "llm_chat"]
    assert model.seen[1][0][-1]["role"] == "tool"


def test_a_wrong_fact_is_rewritten_once(box):
    model = ScriptedModel(ChatMessage("**ECE 391** averages 3.99."), ChatMessage("**ECE 391** averages 2.82."))
    answer, _ = ask(model, box, "is ECE 391 hard")
    assert answer.text == "**ECE 391** averages 2.82."
    assert "3.99" in model.seen[1][0][-1]["content"]


def test_half_an_answer_is_not_shown(box):
    half = ChatMessage("Take **ECE 391** because it", cut_off=True)
    answer, _ = ask(ScriptedModel(half, ChatMessage("Take **ECE 391**.")), box)
    assert answer.text == "Take **ECE 391**."
    assert ask(ScriptedModel(half, half), box)[0] is None


@pytest.mark.parametrize("reason, cut", [("stop", False), ("length", True)])
def test_the_client_reports_a_cut_answer(reason, cut):
    body = {"choices": [{"message": {"content": "Take"}, "finish_reason": reason}]}
    client = VLLMRemoteClient(base_url="http://vllm.test", model_name="m", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)))
    assert asyncio.run(client.chat([{"role": "user", "content": "hi"}], [])).cut_off is cut


def test_a_tool_call_written_as_text_is_not_shown(box):
    # With tool_choice "none" vLLM does not parse tool calls: one more call arrives as the answer.
    raw = '<tool_call>\n{"name": "grades_by_term", "arguments": {"course_id": "ECE 391"}}\n</tool_call>'
    more = [call("grades_by_term", course_id="ECE 391")] * 4
    model = ScriptedModel(*more, ChatMessage(raw), ChatMessage("Take **ECE 391**."))
    assert ask(model, box)[0].text == "Take **ECE 391**."
    assert "tool call" in model.seen[-1][0][-1]["content"] and model.seen[-1][1] == "none"
    assert ask(ScriptedModel(*more, ChatMessage(raw), ChatMessage(raw)), box)[0] is None


def test_a_choice_stays_between_the_courses_compared(box):
    model = ScriptedModel(ChatMessage("**CS 374** is best."), ChatMessage("**ECE 391**, for systems work."))
    answer, _ = ask(model, box, "CS 341 or ECE 391? pick one", choices=["CS 341", "ECE 391"])
    assert answer.text.startswith("**ECE 391**")
    assert "chooses between CS 341 and ECE 391" in model.seen[1][0][-1]["content"]


def test_a_question_about_another_course_is_no_choice(box):
    model = ScriptedModel(ChatMessage("**CS 374** covers algorithms and models of computation."))
    answer, _ = ask(model, box, "what about CS 374? is it meant for people like me", choices=["CS 341", "ECE 391"])
    assert answer.text.startswith("**CS 374**")


def test_a_model_that_keeps_lying_is_not_shown(box):
    model = ScriptedModel(ChatMessage("**ECE 391** averages 3.99."), ChatMessage("**ECE 391** averages 3.98."))
    answer, trace = ask(model, box, "is ECE 391 hard")
    assert answer is None and "grounding check" in trace.notes()[0]


def test_the_model_cannot_loop_forever(box):
    model = ScriptedModel(*[call("search_courses", about="ai")] * 4, ChatMessage("Take **ECE 391**."))
    answer, _ = ask(model, box)
    assert answer is not None
    assert [choice for _, choice in model.seen] == ["required", "auto", "auto", "auto", "none"]


def test_an_unknown_tool_name_is_not_a_metrics_label(box):
    model = ScriptedModel(call("x" * 30), ChatMessage("Hi."))
    _, trace = ask(model, box)
    assert "unknown_tool" in trace.tool_names()


def test_earlier_answers_are_matched_to_their_questions(box):
    model = ScriptedModel(ChatMessage("ok"))
    ask(model, box, history=["q1", "q2", "q3"], answers=["", "a3"])
    roles = [(m["role"], m["content"]) for m in model.seen[0][0][1:-1]]
    assert roles == [("user", "q1"), ("user", "q2"), ("user", "q3"), ("assistant", "a3")]


# --- service -------------------------------------------------------------------


@pytest.mark.parametrize("translated, kept", [
    ("**CS 225** 平均 GPA 3.46，共 8,000 名学生，还需要 2 门课。", True),
    ("**CS 225** 平均 GPA 3.64，共 8,000 名学生，还需要 2 门课。", False),  # digits swapped
    ("**CS 225** 和 **CS 374** 平均 GPA 3.46，8,000 名学生，2 门。", False),  # a course was added
    ("**CS 225** averages 3.46 over 8,000 students, 2 more.", False),  # not Chinese
])
def test_a_translation_must_keep_every_fact(translated, kept):
    source = "**CS 225** averages 3.46 over 8,000 students; two more courses first."
    answer = asyncio.run(to_chinese(ScriptedModel(ChatMessage(translated)), source, ToolTraceCollector()))
    assert (answer == translated) is kept and (answer is None) is not kept


def _chat(engine, model, monkeypatch, **request):
    monkeypatch.setenv("LLM_TOOLS", "true")
    set_default_embedding_client(MockEmbeddingClient())
    try:
        with Session(engine) as session:
            return asyncio.run(build_chat_response(ChatRequest(**request), session, model))
    finally:
        set_default_embedding_client(None)


def test_service_shows_the_llm_answer_with_sources(engine, monkeypatch):
    model = ScriptedModel(ChatMessage("Yes. **ECE 391** averages a 2.82 GPA."))
    response = _chat(engine, model, monkeypatch, message="What is ECE 391 about?")
    assert response.answer_mode == "llm"
    assert {c.source_name for c in response.citations} == {"UIUC Course Catalog", "UIUC GPA Dataset"}
    assert response.context.courses == ["ECE 391"]


def test_plans_and_counts_never_reach_the_model(engine, monkeypatch):
    model = ScriptedModel()  # any call would fail
    response = _chat(engine, model, monkeypatch, message="Plan 2 semesters for AI", completed_courses=["CS 225"])
    assert response.answer_mode == "evidence_only" and "Semester 1" in response.answer and not model.seen


def test_a_chinese_question_gets_the_engine_answer_in_chinese(engine, monkeypatch):
    model = ScriptedModel(ChatMessage("How hard is CS 225?"), ChatMessage("翻译失败"))
    response = _chat(engine, model, monkeypatch, message="CS 225 给分怎么样")
    assert "3.46" in response.answer and "difficulty" in response.answer  # a bad translation is not shown
    source = model.seen[1][0][1]["content"]
    assert "CS 225" in source and "所以用英文回答" not in source 


def test_service_falls_back_when_the_model_is_down(engine, monkeypatch):
    model = ScriptedModel(VLLMServerError("down"))
    response = _chat(engine, model, monkeypatch, message="What are the prerequisites of ECE 391?")
    assert response.answer_mode == "evidence_only" and "ECE 220" in response.answer


# --- HTTP client ----------------------------------------------------------------


def test_client_sends_tools_and_reads_the_calls():
    sent = {}

    def server(request):
        sent.update(json.loads(request.content))
        message = {"content": "<think>hm</think>", "tool_calls": [{"id": "a", "function": {"name": "search_courses", "arguments": "{}"}}]}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": {"prompt_tokens": 9}})

    client = VLLMRemoteClient("http://llm", "m", transport=httpx.MockTransport(server))
    reply = asyncio.run(client.chat([{"role": "user", "content": "hi"}], tool_schemas(), tool_choice="none"))
    assert reply.tool_calls == (ToolCall("a", "search_courses", "{}"),) and reply.content == "" and reply.prompt_tokens == 9
    assert sent["tool_choice"] == "none" and len(sent["tools"]) == 6


def test_blind_pairs_hide_and_recover_the_system(tmp_path):
    from scripts.blind_pairs import make, score

    def answers(name):
        rows = [{"id": f"c{n}", "persona": "grad", "completed": [], "turns": [{"question": "q", "answer": name}]} for n in range(20)]
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(rows))
        return path

    make(answers("first"), answers("second"), tmp_path / "ab", seed=1)
    sheet = json.loads((tmp_path / "ab" / "sheet_grad.json").read_text())
    assert {row["A"][0]["answer"] for row in sheet} == {"first", "second"}  # the order varies
    judged = [
        {"id": row["id"], "turn": 1, **{side: 5 if row[side][0]["answer"] == "second" else 2 for side in "AB"}} for row in sheet
    ]
    (tmp_path / "ab" / "scores_x.json").write_text(json.dumps(judged))
    assert score(tmp_path / "ab")["all"] == {"turns": 20, "first": 2.0, "second": 5.0, "second_better": 20, "first_better": 0}


def _sample(name, **labels):
    return REGISTRY.get_sample_value(f"illiniguideserve_{name}", labels) or 0.0


def test_agent_llm_calls_reach_the_llm_metrics(box):
    # Regression: agent calls were counted as a generic tool only, so the LLM
    # latency panel stayed empty while the agent was the only LLM user.
    labels = {"backend": ScriptedModel.backend_name, "model": ScriptedModel.model_name}
    latency, turns, calls = _sample("llm_latency_seconds_count", **labels), _sample("agent_turns_total", outcome="accepted"), _sample("agent_llm_calls_sum")

    _, trace = ask(ScriptedModel(call("search_courses", about="embedded"), ChatMessage("Take **ECE 391** next.")), box)
    observe_tool_calls(trace.tool_calls())

    assert _sample("llm_latency_seconds_count", **labels) == latency + 2
    assert _sample("agent_turns_total", outcome="accepted") == turns + 1
    assert _sample("agent_llm_calls_sum") == calls + 2


def test_an_answer_that_fails_twice_is_counted_as_rejected(box):
    before = _sample("agent_turns_total", outcome="rejected")
    ask(ScriptedModel(ChatMessage("Take **CS 999**."), ChatMessage("Take **CS 998**.")), box)
    assert _sample("agent_turns_total", outcome="rejected") == before + 1


# --- One id and one line per turn -----------------------------------------------


def test_a_turn_logs_where_its_time_went(box, caplog, monkeypatch):
    monkeypatch.setattr(logger, "propagate", True)
    token = current_request_id.set("req-12345678")
    try:
        with caplog.at_level("INFO", logger=logger.name):
            ask(ScriptedModel(call("course_details", course_ids=["CS 225"]), RuntimeError("engine gone")), box, "private question")
    finally:
        current_request_id.reset(token)
    lines = [json.loads(r.message) for r in caplog.records]
    turn = next(x for x in lines if "agent_turn" in x)
    assert turn["agent_turn"] == "error"
    assert [s["step"] for s in turn["steps"]] == ["llm_chat", "course_details", "llm_chat"]
    assert turn["steps"][-1]["status"] == "error"
    assert turn["duration_ms"] + len(turn["steps"]) >= turn["llm_ms"] + turn["tool_ms"]
    assert {x["request_id"] for x in lines} == {"req-12345678"}
    assert "private question" not in caplog.text


def test_the_engine_gets_a_unique_id_that_starts_with_the_request_id():
    seen = []

    def server(request):
        seen.append(request.headers.get("x-request-id"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    client = VLLMRemoteClient("http://llm", "m", transport=httpx.MockTransport(server))
    say = lambda: asyncio.run(client.chat([{"role": "user", "content": "hi"}], []))  # noqa: E731
    say()
    token = current_request_id.set("req-12345678")
    try:
        say(), say()
    finally:
        current_request_id.reset(token)
    assert seen[0] is None
    assert all(i.startswith("req-12345678-") for i in seen[1:]) and seen[1] != seen[2]


def test_a_closed_page_is_not_counted_as_an_error(box):
    async def go():
        class Slow(ScriptedModel):
            async def chat(self, *args, **kwargs):
                await asyncio.sleep(60)

        task = asyncio.create_task(run_agent(Slow(), box, "hi", ToolTraceCollector()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    count = lambda outcome: REGISTRY.get_sample_value("illiniguideserve_agent_turns_total", {"outcome": outcome}) or 0  # noqa: E731
    before = count("cancelled"), count("error")
    asyncio.run(go())
    assert (count("cancelled"), count("error")) == (before[0] + 1, before[1])


@pytest.mark.parametrize("said, hidden", [
    ("which courses are about circuits?", False),
    ("circuits, and please keep signals out of it", True),
    ("I want signal courses, but no signal processing", True),
    ("不想学信号", True),
])
def test_avoid_needs_a_student_who_turned_something_down(catalog, said, hidden):
    box = Toolbox(catalog, [], said=said)
    text = box.call("search_courses", {"about": "ECE 310", "avoid": "signal"})
    # Hidden or not, the model is told, so that it can correct a wrong guess.
    assert ("Left out" in text) is hidden and ("[about signal]" in text) is not hidden


def test_a_full_server_is_answered_by_the_engine_at_once(box):
    marks = []

    def handler(request):
        marks.append(request.headers.get("x-sheddable"))
        return httpx.Response(429, json={"error": "full"})

    client = VLLMRemoteClient("http://llm", "m", transport=httpx.MockTransport(handler))
    count = lambda: REGISTRY.get_sample_value("illiniguideserve_agent_turns_total", {"outcome": "refused"}) or 0  # noqa: E731
    before = count()
    answer, _ = ask(client, box)
    assert answer is None and marks == ["1"]  # one call, no retry
    assert count() == before + 1
    assert client.breaker.allow()  # the server works: keep asking it


def test_only_the_first_call_of_a_turn_may_be_refused(box):
    marks = []

    def handler(request):
        marks.append(request.headers.get("x-sheddable"))
        message = {"content": "", "tool_calls": [{"id": "1", "function": {"name": "search_courses", "arguments": '{"subject": "ECE"}'}}]}
        return httpx.Response(200, json={"choices": [{"message": message if len(marks) < 3 else {"content": "Hello!"}}]})

    ask(VLLMRemoteClient("http://llm", "m", transport=httpx.MockTransport(handler)), box)
    assert marks == ["1", None, None]


# --- follow-ups ------------------------------------------------------------


def opening(catalog, question, answers, draft=""):
    """The notes the model reads before a follow-up."""
    box = Toolbox(catalog, [])
    model = ScriptedModel(call("course_details", course_ids=["ECE 556"]), ChatMessage("Yes."))
    asyncio.run(run_agent(model, box, question, ToolTraceCollector(), history=["earlier"] * len(answers), answers=answers, draft=draft))
    return model.seen[0][0][-1]["content"]


def test_those_means_the_courses_of_the_last_answer(catalog):
    """The draft took "those" for ECE 490, and the model gave its grades."""
    notes = opening(catalog, "is there GPA history for any of those?", ["Look at **ECE 556** and **ECE 562**."], "More: **ECE 490**, **CS 475**.")
    assert '1. ECE 556, 2. ECE 562. "any of those" in the question most likely refers to these' in notes
    facts = notes.split("Catalog facts")[1]
    assert facts.index("ECE 556: ") < facts.index("ECE 562: ") < facts.index("ECE 490: ")


def test_small_talk_does_not_lose_the_courses(catalog):
    notes = opening(catalog, "ok back to classes, is the 2nd one u said open to freshmen", ["Try **ECE 110** or **ECE 120**.", "I can't help with food."])
    assert "2. ECE 120" in notes and "ECE 120: Introduction to Computing" in notes


def test_a_question_that_names_its_course_does_not_refer_back(catalog):
    notes = opening(catalog, "is ECE 210 harder than those?", ["Look at **ECE 556**."])
    assert "most likely" not in notes and "1. ECE 556" in notes


def follow_up(catalog, question, *replies):
    box = Toolbox(catalog, ["CS 124", "CS 128", "CS 173", "CS 225"])
    model = ScriptedModel(call("course_details", course_ids=["CS 415", "CS 418", "CS 416"]), *map(ChatMessage, replies))
    answer = asyncio.run(run_agent(model, box, question, ToolTraceCollector(), history=["CS 418 or CS 415?"], answers=["**CS 415** beats **CS 418**."]))
    return answer, model


def test_either_of_them_gets_no_third_course(catalog):
    answer, model = follow_up(catalog, "can i take either of them right now?", "**CS 415** yes. **CS 416** is open too.", "**CS 415** yes, **CS 418** needs **MATH 257**.")
    assert answer.text.startswith("**CS 415** yes, **CS 418**")
    assert "only about CS 418 and CS 415; leave out CS 416" in model.seen[-1][0][-1]["content"]


def test_a_true_answer_about_a_third_course_is_still_better_than_none(catalog):
    answer, _ = follow_up(catalog, "which of them is easier", "**CS 416** is another one.", "**CS 416** is another one.")
    assert answer.text == "**CS 416** is another one."


def test_make_sure_is_not_a_promise(box):
    text = "To take **ECE 411**, you need more.\nMake sure you have these prerequisites in place."
    box.call("course_details", {"course_ids": ["ECE 411"]})
    assert problems_in(text, box, text) == []


def test_a_new_subject_is_not_limited_to_the_courses_before():
    reply = Reply("choose_course", "", ["CS 436", "CS 423"])
    assert _choices("what about security, thats the one i really care about", reply) == ()
    assert _choices("ok just one then. pick for me", reply) == ["CS 436", "CS 423"]
    assert _choices("CS 436 or CS 423 for security?", reply) == ["CS 436", "CS 423"]


@pytest.mark.parametrize(("text", "wrong"), [
    ("Courses with an average GPA over 3.5:\n- **CS 411** (3.77)\n- **ECE 444** (3.43)", ["ECE 444"]),
    ("Here are ECE courses with an average GPA under 3.5:\n\n1. **ECE 444** (3.43)\n2. **CS 411** (3.77)", ["CS 411"]),
    ("No course has an average GPA over 3.5. The closest:\n- **ECE 444** (3.43)", []),
    ("Courses with an average GPA over 3.5:\n- **CS 411** (3.77)\n\nThese come close:\n- **ECE 444** (3.43)", []),
    ("Courses with an average GPA over 3.4:\n- **ECE 444** (3.43)", []),
])
def test_a_list_keeps_the_limit_in_its_heading(box, text, wrong):
    found = _outside_the_limit(text, box)
    assert [item.split(" averages")[0] for item in found] == wrong


def test_an_emptied_search_shows_first_what_the_student_can_take(catalog):
    beginner = Toolbox(catalog, []).call("search_courses", {
        "about": "introductory computer science for non-majors", "subject": "CS", "max_level": 200, "no_math": True})
    if "Without the topic filter" in beginner:
        assert "no prerequisites listed" in beginner.split("Without the topic filter")[1].splitlines()[1]
    text = Toolbox(catalog, ["ECE 110", "ECE 120", "ECE 220", "MATH 221", "MATH 231"]).call(
        "search_courses", {"subject": "ECE", "credits": 1, "can_take_now": True, "no_projects": True})
    assert "ECE 217" in text and text.index("ECE 217") < text.index("Without the can_take_now")


def test_a_low_average_is_called_low(catalog):
    text = Toolbox(catalog, []).call("course_details", {"course_ids": ["ECE 110", "CS 410"]})
    low, high = text.split("CS 410:")
    assert "have a higher average, so its grades are among the lowest" in low and "among the highest" in high


def test_a_gpa_said_of_it_belongs_to_the_course_before(catalog):
    box = Toolbox(catalog, [])
    facts = box.call("course_details", {"course_ids": ["ECE 538", "ECE 340"]})
    gpa = f"{catalog.get('ECE 538').gpa:.2f}"
    right = f"**ECE 538** is the most relevant. It has an average GPA of {gpa} and only requires **ECE 340**."
    assert problems_in(right, box, facts) == []
    wrong = f"**ECE 538** is the most relevant. You still need **ECE 340**, with an average GPA of {gpa}."
    assert "is not a GPA of ECE 340" in "; ".join(problems_in(wrong, box, facts))


@pytest.mark.parametrize(("text", "problem"), [
    ("1. **CS 173** in Fall 2024\n2. **CS 225** in Spring 2025", "in the past"),
    ("1. **CS 173** in Fall 2026\n2. **CS 225** in Spring 2027", ""),
    ("None of these are open to you yet. Let me find some lighter options that fit.", "promising"),
    ("If you want a design course, let me know, and I'll find one that fits.", ""),
    ("I can't help with that.", "only refuses"),
    ("I can't help with registration, but the ECE advising office can.", ""),
])
def test_answers_that_leave_the_student_with_nothing(catalog, text, problem):
    box = Toolbox(catalog, [], today=date(2026, 5, 1))
    found = "; ".join(problems_in(text, box, "CS 173 CS 225"))
    assert problem in found if problem else not found


def test_students_of_other_majors_hear_of_the_courses_made_for_them(catalog):
    outside = Toolbox(catalog, ["PHYS 211", "PHYS 212"]).call("search_courses", {"about": "circuits", "subject": "ECE", "min_level": 200, "can_take_now": True})
    assert "ECE 205" in outside.split("Only for students outside ECE and CS")[1]
    first = Toolbox(catalog, []).call("search_courses", {"subject": "CS", "min_level": 100, "max_level": 200, "no_math": True})
    assert "CS 105" in first and "CS 400" not in first
    major = Toolbox(catalog, ["ECE 110"]).call("search_courses", {"about": "circuits", "subject": "ECE"})
    assert "Only for students outside" not in major


def test_a_search_for_two_courses_shows_those_courses(catalog):
    text = Toolbox(catalog, ["ECE 110", "ECE 120", "ECE 220"]).call(
        "search_courses", {"about": "ECE 385, ECE 391", "subject": "ECE", "can_take_now": True})
    named = text.split("The courses you named:")[1].split("Courses that need them:")[0]
    assert "ECE 385" in named and "ECE 391" in named and named.count("you have the listed prerequisites") == 2


@pytest.mark.parametrize(("text", "problem"), [
    ("If you take **CS 128** now and push **CS 173** to sophomore fall, it won't delay anything important.", "taking CS 173 later does delay"),
    ("Nothing gets pushed back, because **ECE 391** only requires **ECE 220**.", "taking ECE 391 later does delay"),
    ("Delaying **ECE 220** also delays **ECE 385**.", ""),
    ("No, **CS 547** is only open to graduate students. Since you're an undergraduate, you can't enroll in it.", "never said they are"),
    ("You need approval from the department if you're an undergraduate.", ""),
])
def test_what_waits_for_a_course_and_who_the_student_is(catalog, text, problem):
    box = Toolbox(catalog, ["CS 124", "ECE 110", "ECE 120", "ECE 220", "MATH 221"])
    box.said = "Can I take CS 547 next semester? I already did 446"
    evidence = box.call("course_details", {"course_ids": ["CS 128", "CS 173", "ECE 220", "ECE 391", "ECE 385", "CS 547"]})
    found = "; ".join(problems_in(text, box, evidence))
    assert problem in found if problem else not found
    assert "also delays the courses that list it" in box.call("path_to_course", {"course_id": "CS 173"})


def test_high_average_is_a_sort_order_and_no_topic(catalog):
    box = Toolbox(catalog, ["ECE 110", "ECE 120", "ECE 210", "ECE 220", "ECE 313", "CS 225", "MATH 257"])
    text = box.call("search_courses", {"about": "high average GPA", "subject": "CS", "min_level": 400, "max_level": 400, "can_take_now": True, "sort": "gpa_high"})
    assert "CS 410" in text.split("\n")[1] and "No course matches" not in text
