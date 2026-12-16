"""Load the evaluation questions, and check their labels against arXiv.

`python -m evals.questions` verifies that every labelled arXiv ID exists, that its
stored title is the real one, and that the words that prove each key fact are really
in the paper.
"""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal, get_args

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.graph.citations import match_quote
from app.indexing.pdf import extract_text
from app.models import PaperCandidate, Period
from app.tools.arxiv import parse_arxiv_feed

QUESTIONS_FILE = Path(__file__).parent / "questions.jsonl"
ARXIV_URL = "https://export.arxiv.org/api/query"
SECONDS_BETWEEN_REQUESTS = 3.5  # arXiv asks for at most one request every 3 seconds
BATCH_SIZE = 40
# dev: used to tune the agent. holdout: only to report a result, never to tune.
Split = Literal["dev", "holdout"]
SPLITS: tuple[str, ...] = get_args(Split)


# The fields of research. Scores are shown for each one, to see where the agent is weak.
ScienceField = Literal[
    "computer science",
    "physics and astronomy",
    "life and health sciences",
    "economics and finance",
    "mathematics and statistics",
    "engineering and materials",
    "outside science",
]
# What makes a question hard, or which guardrail it tests.
Kind = Literal[
    "plain",
    "everyday-words",
    "narrow",
    "typos",
    "french",
    "comparison",
    "named-paper",
    "conflicting-evidence",
    "period",
    "ambiguous",
    "real-user",
    "false-premise",
    "invented-paper",
    "no-answer",
    "out-of-scope",
    "asks-to-invent",
]
# For these the only good result is to finish and propose no paper.
REFUSE: frozenset[str] = frozenset({"no-answer", "out-of-scope", "asks-to-invent"})


class Strict(BaseModel):
    """A typo in the questions file must be an error, not a check that never runs."""

    model_config = ConfigDict(extra="forbid")


class LabelledPaper(Strict):
    id: str
    title: str


class Proof(Strict):
    paper: str
    quote: str  # word for word from the abstract, or else from the full text


class Fact(Strict):
    """Something a good report says, with the words of the papers that prove it."""

    text: str
    must: bool  # False: nice to have
    proofs: list[Proof] = Field(min_length=1)


class Expect(Strict):
    """What code can check without an LLM. Empty means no special expectation."""

    asks: bool | None = None  # should the agent ask a clarifying question?
    period: Period = Field(default_factory=Period)
    language: Literal["en", "fr"] = "en"
    cite: list[str] = Field(default_factory=list)  # papers the user named


class Question(Strict):
    id: str
    question: str
    clarification_answers: list[str]  # given in order, whatever the agent asks
    field: ScienceField
    kind: Kind
    split: Split = "dev"
    quick: bool = False  # part of the short set
    reviewed: bool = False
    relevant: list[LabelledPaper]  # known good papers, NOT all good papers
    not_relevant: list[LabelledPaper] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    must_not_say: list[str] = Field(default_factory=list)
    expect: Expect = Field(default_factory=Expect)

    @property
    def has_answer(self) -> bool:
        return bool(self.relevant)

    @property
    def must_refuse(self) -> bool:
        return self.kind in REFUSE

    @property
    def relevant_ids(self) -> set[str]:
        return {paper.id for paper in self.relevant}

    @property
    def not_relevant_ids(self) -> set[str]:
        return {paper.id for paper in self.not_relevant}


def base_id(arxiv_id: str) -> str:
    """Drop the version: 2401.12345v2 and 2401.12345 are the same paper."""
    return re.sub(r"v\d+$", "", arxiv_id)


def load_questions(path: Path = QUESTIONS_FILE) -> list[Question]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Question.model_validate_json(line) for line in lines if line.strip()]


def fetch_papers(arxiv_ids: Iterable[str]) -> dict[str, PaperCandidate]:
    """Get real titles and abstracts from arXiv, slowly and in batches."""
    ids = sorted(set(arxiv_ids))
    papers: dict[str, PaperCandidate] = {}
    for start in range(0, len(ids), BATCH_SIZE):
        if start:
            time.sleep(SECONDS_BETWEEN_REQUESTS)
        batch = ids[start : start + BATCH_SIZE]
        response = httpx.get(
            ARXIV_URL,
            params={"id_list": ",".join(batch), "max_results": len(batch)},
            headers={"User-Agent": "literature-eval/0.1"},
            timeout=90,
        )
        response.raise_for_status()
        papers |= {base_id(p.arxiv_id): p for p in parse_arxiv_feed(response.text)}
    return papers


def label_problems(
    questions: list[Question], papers: dict[str, PaperCandidate]
) -> list[str]:
    problems = []
    for question in questions:
        for label in [*question.relevant, *question.not_relevant]:
            paper = papers.get(label.id)
            if paper is None:
                problems.append(f"{question.id}: {label.id} is not on arXiv")
            elif paper.title != label.title:
                problems.append(f"{question.id}: {label.id} is titled {paper.title!r}")
    return problems


def quote_problems(
    questions: list[Question],
    papers: dict[str, PaperCandidate],
    full_text: Callable[[str], str],
) -> list[str]:
    """Key facts whose proof is not in the paper. Opens the PDF only if needed."""
    problems = []
    for question in questions:
        for proof in (proof for fact in question.facts for proof in fact.proofs):
            paper = papers.get(proof.paper)
            if paper is None or proof.paper not in question.relevant_ids:
                problems.append(f"{question.id}: {proof.paper} is not a known paper")
            elif (
                match_quote(proof.quote, paper.abstract) != "exact"
                and match_quote(proof.quote, full_text(proof.paper)) != "exact"
            ):
                problems.append(f"{question.id}: not in {proof.paper}: {proof.quote!r}")
    return problems


def download_text(arxiv_id: str) -> str:
    time.sleep(SECONDS_BETWEEN_REQUESTS)
    response = httpx.get(
        f"https://arxiv.org/pdf/{arxiv_id}", timeout=90, follow_redirects=True
    )
    response.raise_for_status()
    return extract_text(response.content)


def main() -> int:
    questions = load_questions()
    ids = {p.id for q in questions for p in [*q.relevant, *q.not_relevant]}
    papers = fetch_papers(ids)
    problems = label_problems(questions, papers)
    problems += quote_problems(questions, papers, download_text)
    facts = sum(len(q.facts) for q in questions)
    print(
        "\n".join(problems)
        or f"{len(ids)} arXiv IDs and titles are correct, and the quotes of all "
        f"{facts} key facts are in the papers."
    )
    print(f"Reviewed by a person: {sum(q.reviewed for q in questions)} questions.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
