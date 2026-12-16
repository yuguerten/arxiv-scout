"""What did the old critic do to known good papers? `python -m evals.old_critic`

Before the migration, a keyword rule approved or rejected papers. This file copies
that rule from `master` (app/tools/ranking.py, scope.py and critic.py) and applies
it to the labelled papers with their real titles and abstracts.

The input that is NOT real: the old keywords were one search query of 4 to 10 words
written by an LLM. Without a key we cannot replay it, so QUERIES were written by
hand from the old planner prompt, before looking at any score. The "best case"
column removes part of that doubt: for each question it keeps the 4 or more words
of the query that make the old critic reject the fewest papers. Questions added
after the migration have no query here and are left out.

This measures the old critic only, not the old agent: a paper could also be lost
earlier (never found by the search) or later (the list stopped at 5 papers).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from evals.questions import fetch_papers, load_questions

CACHE_FILE = Path(__file__).parent / ".cache" / "labelled_papers.json"
MIN_RELEVANCE = 0.35
MAX_ABSTRACT_CHARS = 1600
MIN_QUERY_WORDS = 4
SCOPE_STOPWORDS = set(
    "about after and are between from into more only that the their this what where "
    "which with".split()
)

QUERIES = {
    "rag-eval": "automatic evaluation retrieval augmented generation",
    "rag-self-check": "adaptive retrieval augmented language model self reflection",
    "lora": "low rank adaptation fine tuning large language models",
    "scaling-laws": "scaling laws language models compute data",
    "speculative-decoding": "speculative decoding large language model inference",
    "tool-use": "language models tool use API calls",
    "long-document-middle": "long context language models position bias",
    "llm-judge": "large language models as judges evaluation bias",
    "hidden-signature": "watermarking large language model generated text",
    "ssl-vision": "self supervised learning vision transformers",
    "fast-diffusion": "fast sampling diffusion models few steps",
    "transformer-faults": "power transformer fault diagnosis dissolved gas analysis",
    "gnn-depth": "graph neural networks oversmoothing deep layers",
    "ml-weather": "machine learning global weather forecasting",
    "new-materials": "generative model crystal structure materials design",
    "hubble-tension": "Hubble constant tension early late universe",
    "qec-threshold": "surface code quantum error correction experiment logical qubit",
    "who-benefits": "heterogeneous treatment effect estimation observational data machine learning",
    "grokking-addition": "grokking modular addition mechanistic interpretability",
    "memorised-text": "training data extraction language models memorization",
    "agents-cooperate": "cooperative multi agent reinforcement learning centralized training",
    "french-nlp": "French pretrained language model evaluation benchmark",
}


def _ranking_tokens(text: str) -> set[str]:
    return {
        token[:-1]
        if token.endswith("s") and not token.endswith("ss") and len(token) > 4
        else token
        for token in re.findall(r"[a-z0-9]{3,}", text.lower())
    }


def _scope_tokens(text: str) -> set[str]:
    return {
        token[:-1] if token.endswith("s") and len(token) > 4 else token
        for token in re.findall(r"[a-z0-9]{3,}", text.casefold())
        if token not in SCOPE_STOPWORDS
    }


def old_relevance(query: str, title: str, abstract: str) -> float:
    """Share of query words in the title (70%) and in the abstract (30%)."""
    words = _ranking_tokens(query)
    in_title = len(words & _ranking_tokens(title)) / max(len(words), 1)
    in_abstract = len(words & _ranking_tokens(abstract)) / max(len(words), 1)
    return 0.7 * in_title + 0.3 * in_abstract


def old_critic_approves(query: str, title: str, abstract: str) -> bool:
    abstract = abstract[:MAX_ABSTRACT_CHARS]
    if not abstract or old_relevance(query, title, abstract) < MIN_RELEVANCE:
        return False
    requested = _scope_tokens(query)
    if not requested:
        return True
    matched = requested & (_scope_tokens(title) | _scope_tokens(abstract))
    minimum = 0.35 if len(requested) >= 4 else 0.5
    return bool(matched) and len(matched) / len(requested) >= minimum


def rejected(query: str, papers: list[tuple[str, str]]) -> int:
    return sum(not old_critic_approves(query, *paper) for paper in papers)


def best_case_rejected(query: str, papers: list[tuple[str, str]]) -> int:
    """Fewest rejections over every way to keep at least 4 words of the query."""
    words = query.split()
    return min(
        rejected(" ".join(kept), papers)
        for size in range(min(MIN_QUERY_WORDS, len(words)), len(words) + 1)
        for kept in combinations(words, size)
    )


def load_papers(ids: set[str]) -> dict[str, list[str]]:
    """Titles and abstracts, downloaded once and never committed."""
    if CACHE_FILE.exists():
        cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if ids <= cached.keys():
            return cached
    papers = {key: [p.title, p.abstract] for key, p in fetch_papers(ids).items()}
    if missing := ids - papers.keys():
        raise RuntimeError(f"arXiv did not return: {', '.join(sorted(missing))}")
    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(papers), encoding="utf-8")
    return papers


def main() -> None:
    questions = [q for q in load_questions() if q.relevant and q.id in QUERIES]
    texts = load_papers({i for question in questions for i in question.relevant_ids})

    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    print("| Question | Known papers | Rejected | Rejected, best case |")
    print("|---|---|---|---|")
    for question in questions:
        papers = [(texts[p.id][0], texts[p.id][1]) for p in question.relevant]
        query = QUERIES[question.id]
        counts = [
            len(papers),
            rejected(query, papers),
            best_case_rejected(query, papers),
        ]
        print(f"| {question.id} | {counts[0]} | {counts[1]} | {counts[2]} |")
        for group in (question.difficulty, "all"):
            totals[group] = [a + b for a, b in zip(totals[group], counts, strict=True)]

    print("\n| Difficulty | Known papers | Rejected | Rejected, best case |")
    print("|---|---|---|---|")
    for group, (known, lost, best) in sorted(totals.items()):
        print(
            f"| {group} | {known} | {lost} ({lost / known:.0%}) | {best} ({best / known:.0%}) |"
        )


if __name__ == "__main__":
    main()
