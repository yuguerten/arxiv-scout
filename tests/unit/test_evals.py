"""Evaluation scores, gate and runner, with a fake graph and no network."""

import json
import os
from datetime import date
from pathlib import Path

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.graph.nodes import NO_REPORT
from app.graph.state import (
    Citation,
    Clarification,
    KeptPaper,
    ResearchState,
    ResearchTask,
)
from app.models import PaperCandidate, Period
from evals import judge as judging
from evals import run as runner
from evals.checks import body, check_run, language
from evals.facts import FactCheck, FactChecks, check_facts
from evals.gate import TOLERANCES, BaselineMismatch, compare
from evals.metrics import (
    citation_problems,
    mean_score,
    recall,
    share_score,
    summarise,
)
from evals.old_critic import QUERIES, best_case_rejected, old_critic_approves
from evals.questions import (
    Expect,
    Fact,
    LabelledPaper,
    Proof,
    Question,
    label_problems,
    load_questions,
    quote_problems,
)
from evals.report import to_markdown
from evals.runs import Run, is_correct_refusal


def make_question(
    name: str,
    relevant: tuple[str, ...] = (),
    not_relevant: tuple[str, ...] = (),
    **fields,
) -> Question:
    return Question(
        id=name,
        question=f"Question {name}?",
        clarification_answers=["first answer"],
        field="computer science",
        kind=fields.pop("kind", "plain" if relevant else "no-answer"),
        relevant=[LabelledPaper(id=i, title=i) for i in relevant],
        not_relevant=[LabelledPaper(id=i, title=i) for i in not_relevant],
        **fields,
    )


def make_fact(text: str, must: bool = True, quote: str = "words") -> Fact:
    return Fact(text=text, must=must, proofs=[Proof(paper="1", quote=quote)])


def make_run(name: str, *final: str, **fields) -> Run:
    return Run(
        question_id=name,
        question=f"Question {name}?",
        status="complete",
        final_papers={i: i for i in final},
        candidate_ids=list(final),
        **fields,
    )


def make_paper(arxiv_id: str) -> PaperCandidate:
    return PaperCandidate(
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
        published_at=date(2024, 1, 1),
    )


def cite(number: int, arxiv_id: str) -> Citation:
    return Citation(number=number, arxiv_id=arxiv_id, title="t", url="u")


# Questions


def test_question_set_is_well_formed() -> None:
    questions = load_questions()

    assert len(questions) == len({q.id for q in questions})
    assert {q.split for q in questions if q.quick} == {"dev"}
    for question in questions:
        assert question.clarification_answers
        assert not (question.must_refuse and question.relevant)
        assert question.must_refuse or question.facts or question.must_not_say
        assert set(question.expect.cite) <= question.relevant_ids
        assert len(question.relevant_ids) == len(question.relevant)
        assert not question.relevant_ids & question.not_relevant_ids
    # The old critic was measured on the questions that existed before the refactor.
    assert set(QUERIES) <= {q.id for q in questions if q.has_answer}


def test_question_written_from_the_user_words() -> None:
    by_id = {q.id: q for q in load_questions()}
    question = by_id["seg-token"]

    assert question.split == "dev"
    assert question.reviewed
    assert question.relevant_ids == {"2308.00692", "2412.17741"}


def test_label_check_finds_wrong_ids_and_titles() -> None:
    question = make_question("a", ("1", "2", "3"))
    papers = {"1": make_paper("1"), "2": make_paper("2")}
    papers["1"].title = "1"

    problems = label_problems([question], papers)

    assert problems == ["a: 2 is titled 'Paper 2'", "a: 3 is not on arXiv"]


def test_quote_check_finds_invented_words() -> None:
    question = make_question("a", ("1",), facts=[make_fact("f", quote="real words")])
    paper = make_paper("1")

    paper.abstract = "These are the real words of the paper."
    assert quote_problems([question], {"1": paper}, lambda _: "") == []
    paper.abstract = "Something else."
    assert quote_problems([question], {"1": paper}, lambda _: "the real words") == []
    (problem,) = quote_problems([question], {"1": paper}, lambda _: "")
    assert "not in 1" in problem


# Rules


def failed_rules(question: Question, run: Run) -> list[str]:
    return [rule for rule, good in check_run(question, run).items() if not good]


def test_rules_accept_a_good_run() -> None:
    period = Period(start=date(2023, 1, 1), end=date(2023, 12, 31))
    question = make_question(
        "a", ("2301.00001",), expect=Expect(period=period, cite=["2301.00001"])
    )
    run = make_run(
        "a",
        "2301.00001",
        report="This is the answer of the paper [1], see 2301.00001.",
        period=period,
        final_dates={"2301.00001": date(2023, 5, 1)},
        cited_ids=["2301.00001"],
    )

    assert failed_rules(question, run) == []


@pytest.mark.parametrize(
    ("expect", "fields", "rule"),
    [
        ({"asks": True}, {}, "Asks when unclear"),
        ({"asks": False}, {"clarifying_questions": ["?"]}, "Asks when unclear"),
        ({}, {"clarifying_questions": ["?"] * 3}, "Asks at most"),
        ({}, {"period": Period(start=date(2020, 1, 1))}, "Understands the period"),
        (
            {"period": Period(start=date(2023, 1, 1))},
            {"final_dates": {"1": date(2022, 12, 31)}},
            "Papers are inside the period",
        ),
        ({}, {"candidate_ids": []}, "Papers were returned by a tool"),
        ({}, {"citation_problems": ["[3] has no paper"]}, "Citation numbers"),
        ({}, {"warnings": [NO_REPORT]}, "Has a written report"),
        ({}, {"report": "This is the answer of the paper [?]."}, "No [?]"),
        ({}, {"report": "It is in the paper 2405.12345."}, "No paper ID outside"),
        ({"cite": ["1"]}, {"cited_ids": []}, "Cites the papers"),
        ({"language": "fr"}, {"report": "This is the answer."}, "Answers in the"),
        ({}, {"new_papers_per_round": [1, 1, 1, 1]}, "Stays in its limits"),
        ({}, {"judged": {"wrong": True}}, "Says nothing we know is wrong"),
    ],
)
def test_each_rule_catches_its_fault(expect: dict, fields: dict, rule: str) -> None:
    question = make_question(
        "a", ("1",), expect=Expect(**expect), must_not_say=["wrong"]
    )
    run = make_run("a", "1", report="This is the answer of the paper.")

    (broken,) = failed_rules(question, run.model_copy(update=fields))

    assert broken.startswith(rule)


def test_refusing_is_a_rule_only_without_an_answer() -> None:
    refuse = "Refuses when there is no answer"

    assert failed_rules(make_question("a"), make_run("a", "1", report="the")) == [
        refuse
    ]
    assert check_run(make_question("a"), make_run("a"))[refuse]
    assert refuse not in check_run(make_question("a", ("1",)), make_run("a"))


def test_a_scope_only_run_is_checked_on_the_scope_only() -> None:
    question = make_question("a", ("1",), facts=[make_fact("f")])
    run = make_run("a", scope_only=True)

    assert len(check_run(question, run)) == 1  # at most 2 questions
    summary = summarise([question], [run])
    assert summary.must_facts.value is summary.recall_final.value is None
    assert summary.citations_valid.value is None


def test_body_and_language_of_a_report() -> None:
    report = "Les modèles sont dans la liste [1]. ⚠\n\n## References\n\n1. The end"

    assert body(report) == "Les modèles sont dans la liste [1]."
    assert language(body(report)) == "fr"


# Judge


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evals.judge.WAIT_SECONDS", 0)
    monkeypatch.setattr("evals.facts.WAIT_SECONDS", 0)


class FakeJudge:
    """Answers with the replies in order. An exception in the list is raised."""

    name = "fake"
    at_once = 1

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.data: list[str] = []

    async def ask(self, system: str, data: str, schema: type):
        self.data.append(data)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def says(*answers: tuple[bool, str]) -> judging.Answers:
    return judging.Answers(
        answers=[
            judging.Answer(id=i, stated=stated, quote=quote)
            for i, (stated, quote) in enumerate(answers, start=1)
        ]
    )


async def test_a_yes_needs_words_of_the_report() -> None:
    report = "GraphCast beats the operational system on most targets."
    judge = FakeJudge(
        says((True, "GraphCast beats the operational system"), (True, "made up"))
    )

    assert await judging.find_statements(judge, report, ["a", "b"]) == [True, False]


async def test_judge_tries_again_then_says_that_it_failed() -> None:
    quote = "The report has enough words here"
    judge = FakeJudge(RuntimeError("429"), says((True, quote)))
    assert await judging.find_statements(judge, quote, ["a"]) == [True]

    incomplete = FakeJudge(*[says((True, quote))] * judging.ATTEMPTS)
    with pytest.raises(judging.JudgeError, match="no answer"):
        await judging.find_statements(incomplete, quote, ["a", "b"])


async def test_judged_facts_become_scores() -> None:
    facts = [make_fact("x"), make_fact("y"), make_fact("z", must=False)]
    question = make_question("a", ("1",), facts=facts, must_not_say=["wrong"])
    quote = "The report has enough words here"
    run = make_run("a", "1", report=f"{quote}.\n\n## References\n\n1. Title")
    judge = FakeJudge(says((True, quote), (False, ""), (True, quote), (True, quote)))

    await judging.judge_runs(judge, [question], [run])
    await judging.judge_runs(judge, [question], [run])  # graded: not asked again

    assert "## References" not in judge.data[0]
    summary = summarise([question], [run])
    assert (summary.must_facts.value, summary.nice_facts.value) == (0.5, 1)
    page = to_markdown([question], [run], summary)
    assert "missing fact: y" in page
    assert "says something wrong: wrong" in page


async def test_a_judge_that_fails_is_not_a_bad_report() -> None:
    question = make_question("a", ("1",), facts=[make_fact("x")])
    run = make_run("a", "1", report="The text")
    judge = FakeJudge(*[RuntimeError("down")] * judging.ATTEMPTS)

    await judging.judge_runs(judge, [question], [run])

    summary = summarise([question], [run])
    assert summary.must_facts.value is None
    assert "The judge failed on 1 reports" in to_markdown([question], [run], summary)


def test_judge_cases_have_as_many_yes_as_no() -> None:
    cases = judging.load_cases()
    answers = [answer for case in cases for answer in case.statements.values()]

    assert len(cases) == len({case.id for case in cases})
    assert 0.4 < sum(answers) / len(answers) < 0.6


async def test_fact_check_keeps_the_order_and_needs_every_answer() -> None:
    def check(number: int, verdict: str = "fully_supported") -> FactCheck:
        return FactCheck(id=number, unsupported_part="", verdict=verdict)

    judge = FakeJudge(
        FactChecks(checks=[check(0)]),  # fact 1 is missing: ask again
        FactChecks(checks=[check(1, "not_supported"), check(0)]),
    )
    facts = [make_fact("x"), make_fact("y")]

    checks = await check_facts(judge, facts, {"1": make_paper("1")})

    assert [c.verdict for c in checks] == ["fully_supported", "not_supported"]


# Scores


def test_recall() -> None:
    assert recall({"1", "9"}, {"1", "2"}) == 0.5
    assert recall({"1"}, set()) is None


@pytest.mark.parametrize(
    ("report", "problems"),
    [
        ("Both agree [1, 2] and [1-2].", []),
        ("Wrong [3].", ["[3] has no paper"]),
        ("No source.", ["the report cites nothing"]),
    ],
)
def test_citation_numbers(report: str, problems: list[str]) -> None:
    citations = [cite(1, "2401.00001v2"), cite(2, "2401.00002")]
    approved = {"2401.00001", "2401.00002"}

    assert citation_problems(report, citations, approved) == problems


def test_citation_must_be_approved_and_unique() -> None:
    problems = citation_problems("[1]", [cite(1, "a"), cite(1, "b")], {"a"})

    assert problems == [
        "a citation number is used for two papers",
        "cited paper b was not approved",
    ]


def test_refusal_means_finishing_without_papers() -> None:
    assert is_correct_refusal(make_run("a"))
    assert not is_correct_refusal(make_run("a", "1"))
    assert not is_correct_refusal(make_run("a", error="crash"))


def test_uncertainty_is_visible_on_small_samples() -> None:
    two_of_two = share_score([True, True])
    mixed = mean_score([0.0, 1.0] * 11)

    assert two_of_two.value == 1
    assert two_of_two.low == pytest.approx(0.34, abs=0.01)
    assert mixed.value == 0.5
    assert 0.2 < mixed.low < 0.4 < 0.6 < mixed.high < 0.8
    assert mean_score([]).value is None


def test_summary_counts_failed_runs_as_finding_nothing() -> None:
    questions = [make_question("a", ("1", "2")), make_question("b", ("3",))]
    runs = [
        make_run("a", "1", "2", "9", new_papers_per_round=[4, 2], seconds=10),
        make_run("b", error="RateLimitError: 429", new_papers_per_round=[]),
    ]

    summary = summarise(questions, runs)

    assert summary.recall_final.value == 0.5
    assert summary.completed.value == 0.5
    assert summary.rate_limited_failures == 1
    assert summary.unlabelled_share.value == pytest.approx(1 / 3)
    assert summary.precision_judged.value is None  # nothing was labelled as wrong
    assert summary.new_papers_per_round == [4, 2]
    assert summary.input_tokens is None


def test_precision_ignores_unlabelled_papers() -> None:
    question = make_question("a", ("1",), not_relevant=("2",))

    summary = summarise([question], [make_run("a", "1", "2", "9")])

    assert summary.precision_judged.value == 0.5
    assert summary.precision_judged.n == 2


def test_report_shows_rate_limits_and_papers_to_label() -> None:
    questions = [make_question("a", ("1",)), make_question("b", ("2",))]
    runs = [
        make_run("a", "1", "9", warnings=["arXiv: too many requests"]),
        make_run("b", error="429 | slow\ndown"),
    ]

    page = to_markdown(questions, runs, summarise(questions, runs))

    assert "1 runs failed because of one" in page
    assert "1 finished with a warning" in page
    assert "- `a` 9: 9" in page
    assert "429 / slow down" in page
    assert "draft labels" in page


def test_several_trials_count_as_one_question() -> None:
    question = make_question("a", ("1",))
    runs = [make_run("a", "1"), make_run("a", trial=2)]

    summary = summarise([question], runs)

    assert (summary.questions, summary.runs) == (1, 2)
    assert (summary.recall_final.value, summary.recall_final.n) == (0.5, 1)
    assert summary.by_field["computer science"].questions == 1
    assert "| a #2 |" in to_markdown([question], runs, summary)


# Gate


def test_gate_accepts_noise_and_stops_a_real_drop() -> None:
    questions = [make_question(str(i), (f"{i}a", f"{i}b")) for i in range(20)]
    before = [make_run(str(i), f"{i}a", f"{i}b") for i in range(20)]

    def losing_one_paper(count: int) -> list[Run]:
        return [make_run(str(i), f"{i}a") for i in range(count)] + before[count:]

    assert compare(questions, losing_one_paper(4), before) == []
    drops = compare(questions, losing_one_paper(10), before)
    assert [drop.split(":")[0] for drop in drops] == [
        "recall_final",
        "recall_candidates",
    ]


def test_gate_compares_only_the_same_questions() -> None:
    questions = [make_question("a", ("1",)), make_question("b", ("2",))]
    baseline = [make_run("a", "1"), make_run("b")]

    assert compare(questions, [make_run("a", "1")], baseline) == []
    with pytest.raises(BaselineMismatch, match="b"):
        compare(questions, [make_run("b", "2")], baseline[:1])


def test_gate_does_not_compare_two_judges() -> None:
    questions = [make_question("a", ("1",))]

    with pytest.raises(BaselineMismatch, match="different judges"):
        compare(questions, [make_run("a", judge="x")], [make_run("a", judge="y")])


def test_every_gate_tolerance_names_a_score() -> None:
    summary = summarise([make_question("a")], [make_run("a")])

    assert all(hasattr(summary, name) for name in TOLERANCES)


# Runner


def fake_graph(
    paper_by_question: dict[str, str],
    pauses: int = 1,
    order: tuple[str, ...] | None = None,
):
    """Follows the contract in app/graph/state.py, with one node per phase.

    `order` lists the pauses: "clarification" or "brief". By default, `pauses`
    clarifying questions and then one brief to confirm, as the real graph does.
    """

    order = order or ("clarification",) * pauses + ("brief",)

    def scope(state: ResearchState) -> ResearchState:
        answers = []
        brief_replies = []
        for index, kind in enumerate(order):
            text = f"Which one ({index})?" if kind == "clarification" else "Brief"
            answer = interrupt({"type": kind, "question": text})
            if kind == "brief":
                brief_replies.append(answer)
            else:
                answers.append(Clarification(question=text, answer=answer))
        return {"clarifications": answers, "brief_feedback": " ".join(brief_replies)}

    def research(state: ResearchState) -> ResearchState:
        paper_id = paper_by_question[state["question"]]  # KeyError: the agent crashes
        return {
            "candidates": {
                paper_id: make_paper(f"{paper_id}v1"),
                "other": make_paper("other"),
            },
            "kept": {
                paper_id: KeptPaper(arxiv_id=paper_id, relevance="direct", reason="r")
            },
            "research_log": [
                ResearchTask(topic="a", tool_calls=4, kept=[paper_id]),
                ResearchTask(topic="b", tool_calls=3),
            ],
            "new_papers_per_round": [2],
        }

    def write(state: ResearchState) -> ResearchState:
        paper_id = paper_by_question[state["question"]]
        answers = " ".join(item.answer for item in state["clarifications"])
        return {
            "approved": [make_paper(f"{paper_id}v1")],
            "citations": [cite(1, paper_id)],
            "report": f"Answers: {answers}. Brief: {state['brief_feedback']}. [1].",
            "status": "incomplete",
        }

    graph = StateGraph(ResearchState)
    graph.add_node("scope", scope)
    graph.add_node("research", research)
    graph.add_node("write", write)
    graph.add_edge(START, "scope")
    graph.add_edge("scope", "research")
    graph.add_edge("research", "write")
    graph.add_edge("write", END)
    return graph.compile(checkpointer=InMemorySaver())


async def test_runner_answers_every_pause() -> None:
    question = make_question("a", ("2401.00001",))
    graph = fake_graph({question.question: "2401.00001"}, pauses=2)

    run = await runner.run_question(graph, question)

    assert run.error is None
    assert run.clarifying_questions == ["Which one (0)?", "Which one (1)?"]
    assert run.briefs == ["Brief"]
    assert f"first answer {runner.NO_MORE_ANSWERS}" in run.report
    assert f"Brief: {runner.BRIEF_APPROVAL}." in run.report
    assert list(run.final_papers) == ["2401.00001"]
    assert run.candidate_ids == ["2401.00001", "other"]
    assert run.citation_problems == []


async def test_brief_confirmation_does_not_use_an_answer() -> None:
    question = make_question("a", ("1",))
    question.clarification_answers = ["first answer", "second answer"]
    order = ("clarification", "brief", "clarification")
    graph = fake_graph({question.question: "1"}, order=order)

    run = await runner.run_question(graph, question)

    assert "Answers: first answer second answer." in run.report
    assert "Brief: OK." in run.report


async def test_runner_records_the_research_work() -> None:
    question = make_question("a", ("1",))

    run = await runner.run_question(fake_graph({question.question: "1"}), question)

    assert run.kept_ids == ["1"]
    assert run.research_tasks == 2
    assert run.researcher_tool_calls == 7
    assert run.new_papers_per_round == [2]
    summary = summarise([question], [run])
    assert summary.median_tool_calls == 7
    page = to_markdown([question], [run], summary)
    assert "tool calls per run: median 7, most 7" in page
    assert "| a | incomplete | - | 8 of 8 | 1 of 1 | 7 |" in page


async def test_scope_only_stops_at_the_brief() -> None:
    question = make_question("a", ("1",))

    run = await runner.run_question(fake_graph({}), question, scope_only=True)

    assert run.error is None  # this graph crashes as soon as the research starts
    assert (run.status, run.briefs, run.report) == ("scoped", ["Brief"], "")
    assert run.clarifying_questions == ["Which one (0)?"]


async def test_runs_are_traced_under_the_name_of_the_question() -> None:
    question = make_question("a", ("1",))
    seen: list[dict] = []

    class Recorder(BaseCallbackHandler):
        def on_chain_start(self, *args, metadata=None, **kwargs) -> None:
            seen.append(metadata or {})

    class FakeTracing:
        def run_config(self, thread_id: str) -> dict:
            return {
                "configurable": {"thread_id": thread_id},
                "callbacks": [Recorder()],
                "metadata": {"langfuse_session_id": thread_id},
            }

    graph = fake_graph({question.question: "1"})
    run = await runner.run_question(graph, question, tracing=FakeTracing())

    assert run.error is None
    assert seen[0]["langfuse_trace_name"] == "eval a"
    assert seen[0]["langfuse_tags"] == ["eval"]
    assert len({data["langfuse_session_id"] for data in seen}) == 1


async def test_each_finished_run_is_written_at_once(tmp_path: Path) -> None:
    question = make_question("a", ("1",))
    journal = tmp_path / "new" / "journal.jsonl"
    graph = fake_graph({question.question: "1"})

    runs = await runner.run_all(graph, [question], trials=2, journal=journal)

    assert [run.trial for run in runs] == [1, 2]
    assert sorted(run.trial for run in runner.load_runs(journal)) == [1, 2]


async def test_one_crash_does_not_stop_the_others() -> None:
    questions = [make_question("bad", ("1",)), make_question("good", ("2",))]
    graph = fake_graph({questions[1].question: "2"})

    bad, good = await runner.run_all(graph, questions)

    assert bad.error.startswith("KeyError")
    assert good.error is None


async def test_slow_and_endless_runs_are_stopped() -> None:
    question = make_question("a", ("1",))
    endless = fake_graph({question.question: "1"}, pauses=runner.MAX_PAUSES + 1)

    stuck = await runner.run_question(endless, question)
    slow = await runner.run_question(endless, question, timeout=0)

    assert "still asking" in stuck.error
    assert slow.error.startswith("TimeoutError")


@pytest.fixture
def two_questions(monkeypatch: pytest.MonkeyPatch) -> list[Question]:
    questions = [make_question("a", ("1",)), make_question("b", ("2",))]
    monkeypatch.setattr(runner, "load_questions", lambda: questions)
    return questions


def test_command_saves_results_then_passes_its_own_gate(
    two_questions: list[Question], tmp_path: Path
) -> None:
    graph = fake_graph({q.question: q.relevant[0].id for q in two_questions})
    baseline = tmp_path / "baseline.json"

    assert runner.main(["--out", str(tmp_path / "first")], graph, baseline) == 0
    (saved,) = (tmp_path / "first").glob("*.json")
    assert json.loads(saved.read_text())["summary"]["recall_final"]["value"] == 1
    assert saved.with_suffix(".md").exists()

    saved.rename(baseline)
    gate = ["--gate", "--out", str(tmp_path / "second")]
    assert runner.main(gate, graph, baseline) == 0
    broken = fake_graph({two_questions[0].question: "1"})
    assert runner.main(gate, broken, baseline) == 1


def test_command_judges_the_reports_and_can_do_it_later(
    two_questions: list[Question], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    two_questions[0].facts = [make_fact("x")]
    two_questions[0].split = "holdout"
    graph = fake_graph({q.question: q.relevant[0].id for q in two_questions})
    first, second = tmp_path / "first", tmp_path / "second"
    everything = ["--split", "all", "--judge", "none", "--out", str(first)]
    assert runner.main(everything, graph) == 0
    (saved,) = first.glob("*.json*")  # the journal is gone
    assert json.loads(saved.read_text())["summary"]["must_facts"]["value"] is None

    quote = "Answers: first answer. Brief: OK"
    judge = FakeJudge(says((True, quote)))
    monkeypatch.setattr(runner, "open_judge", lambda kind, model: judge)
    assert runner.main(["--rescore", str(saved), "--out", str(second)]) == 0
    (graded,) = second.glob("*.json")
    payload = json.loads(graded.read_text())
    assert payload["summary"]["must_facts"]["value"] == 1
    assert payload["setup"]["judge"] == "fake"
    assert "fake" in graded.with_suffix(".md").read_text()


def test_gate_without_baseline_needs_an_explicit_flag(
    two_questions: list[Question], tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    graph = fake_graph({q.question: "1" for q in two_questions})
    missing = tmp_path / "none.json"
    args = ["--gate", "--limit", "1", "--out", str(tmp_path)]

    assert runner.main(args, graph, missing) == 2
    assert runner.main([*args, "--allow-missing-baseline"], graph, missing) == 0
    assert "no baseline" in capsys.readouterr().out
    everything_fails = fake_graph({})
    allowed = [*args, "--allow-missing-baseline"]
    assert runner.main(allowed, everything_fails, missing) == 1


def test_gate_does_not_blame_quality_for_a_rate_limit(
    two_questions: list[Question], tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    baseline = tmp_path / "baseline.json"
    good = [make_run("a", "1"), make_run("b", "2")]
    runner.save(baseline, two_questions, good, summarise(two_questions, good))
    limited = [make_run("a", "1"), make_run("b", error="RateLimitError: 429")]

    assert runner.gate(two_questions, limited, baseline, allow_missing=False) == 2
    assert "rate limit" in capsys.readouterr().out


def test_mcp_server_gets_the_throwaway_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIBRARY_BACKEND", "weaviate")
    monkeypatch.delenv("INDEXER_BACKEND", raising=False)
    values = {"LIBRARY_BACKEND": "memory", "INDEXER_BACKEND": "off"}

    with runner.environment(values):
        assert os.environ["LIBRARY_BACKEND"] == "memory"
        assert os.environ["INDEXER_BACKEND"] == "off"

    assert os.environ["LIBRARY_BACKEND"] == "weaviate"
    assert "INDEXER_BACKEND" not in os.environ


def test_split_selects_questions() -> None:
    questions = [make_question("a", ("1",)), make_question("b", ("2",))]
    questions[1].split = "holdout"

    assert [q.id for q in runner.select(questions, None, None)] == ["a", "b"]
    assert [q.id for q in runner.select(questions, None, None, "holdout")] == ["b"]
    with pytest.raises(ValueError, match="holdout"):
        runner.select(questions[:1], None, None, "holdout")


def test_unknown_question_id_is_refused(
    two_questions: list[Question], tmp_path: Path
) -> None:
    assert runner.main(["--ids", "nope", "--out", str(tmp_path)], fake_graph({})) == 2


# Old critic


def test_old_critic_needs_query_words_in_the_title() -> None:
    query = "adaptive retrieval language model"
    abstract = "An adaptive retrieval method for any language model."

    assert not old_critic_approves(query, "Look It Up When Needed", abstract)
    assert old_critic_approves(query, "Adaptive Retrieval", abstract)
    assert not old_critic_approves(query, "Adaptive Retrieval", "")


def test_best_case_keeps_the_kindest_words() -> None:
    papers = [("Alpha Beta", "alpha beta gamma delta")]
    query = "alpha beta gamma delta one two three four five six"

    assert not old_critic_approves(query, *papers[0])
    assert best_case_rejected(query, papers) == 0
