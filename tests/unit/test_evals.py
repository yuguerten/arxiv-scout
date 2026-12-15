"""Evaluation scores, gate and runner, with a fake graph and no network."""

import json
import os
from datetime import date
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.graph.state import (
    Citation,
    Clarification,
    KeptPaper,
    ResearchState,
    ResearchTask,
)
from app.models import PaperCandidate
from evals import run as runner
from evals.gate import TOLERANCES, BaselineMismatch, compare
from evals.metrics import (
    Run,
    citation_problems,
    is_correct_refusal,
    mean_score,
    recall,
    share_score,
    summarise,
)
from evals.old_critic import QUERIES, best_case_rejected, old_critic_approves
from evals.questions import LabelledPaper, Question, label_problems, load_questions
from evals.report import to_markdown


def make_question(
    name: str, relevant: tuple[str, ...] = (), not_relevant: tuple[str, ...] = ()
) -> Question:
    return Question(
        id=name,
        question=f"Question {name}?",
        clarification_answers=["first answer"],
        topic="test",
        difficulty="easy" if relevant else "no-answer",
        relevant=[LabelledPaper(id=i, title=i) for i in relevant],
        not_relevant=[LabelledPaper(id=i, title=i) for i in not_relevant],
    )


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

    assert len(questions) == len({q.id for q in questions}) == 25
    assert sum(not q.has_answer for q in questions) == 2
    for question in questions:
        assert question.clarification_answers
        assert bool(question.relevant) == question.has_answer
        assert len(question.relevant_ids) == len(question.relevant)
        assert not question.relevant_ids & question.not_relevant_ids
    # The old critic was measured on the questions that existed before the refactor.
    answerable = {q.id for q in questions if q.has_answer}
    assert set(QUERIES) == answerable - {"seg-token"}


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
    assert "| a | incomplete | 1 of 1 | 1 | 2 | 7 |" in page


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
    runner.save(tmp_path, two_questions, good, summarise(two_questions, good))
    next(tmp_path.glob("*.json")).rename(baseline)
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
