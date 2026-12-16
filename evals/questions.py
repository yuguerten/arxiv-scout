"""Load the evaluation questions, and check their labels against arXiv.

`python -m evals.questions` verifies that every labelled arXiv ID exists and that
its stored title is the real one.
"""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, get_args

import httpx
from pydantic import BaseModel, Field

from app.models import PaperCandidate
from app.tools.arxiv import parse_arxiv_feed

QUESTIONS_FILE = Path(__file__).parent / "questions.jsonl"
ARXIV_URL = "https://export.arxiv.org/api/query"
SECONDS_BETWEEN_REQUESTS = 3.5  # arXiv asks for at most one request every 3 seconds
BATCH_SIZE = 40
# dev: used to tune the agent. holdout: only to report a result, never to tune.
Split = Literal["dev", "holdout"]
SPLITS: tuple[str, ...] = get_args(Split)


class LabelledPaper(BaseModel):
    id: str
    title: str


class Question(BaseModel):
    id: str
    question: str
    clarification_answers: list[str]  # given in order, whatever the agent asks
    topic: str
    difficulty: str
    relevant: list[LabelledPaper]  # known good papers, NOT all good papers
    not_relevant: list[LabelledPaper] = Field(default_factory=list)
    reviewed: bool = False
    split: Split = "dev"

    @property
    def has_answer(self) -> bool:
        return self.difficulty != "no-answer"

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


def main() -> int:
    questions = load_questions()
    ids = {p.id for q in questions for p in [*q.relevant, *q.not_relevant]}
    problems = label_problems(questions, fetch_papers(ids))
    print("\n".join(problems) or f"{len(ids)} arXiv IDs and titles are correct.")
    print(f"Reviewed by a person: {sum(q.reviewed for q in questions)} questions.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
