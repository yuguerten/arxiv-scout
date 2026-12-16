import json
import re
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from openai import RateLimitError

from app.graph import guardrails, prompts
from app.graph.citations import (
    cited_sentences,
    find_quotes,
    match_quote,
    split_sentences,
)
from app.graph.guardrails import ClaimGuardrail, Source, add_findings, select_text
from app.graph.state import Finding
from tests.fakes import FakeChatModel

PDF_TEXT = (
    "a Global Average Pool-\ning (GAP) on the time axis, \ufb01nished by a layer."
)


def test_quote_matches_despite_pdf_line_breaks_and_ligatures() -> None:
    assert match_quote("Global average pooling (GAP) on the time axis", PDF_TEXT) == (
        "exact"
    )
    assert match_quote("on the time axis, finished by a layer", PDF_TEXT) == "exact"
    assert match_quote("a global average \u2026 finished by", PDF_TEXT) == "exact"


def test_changed_quote_is_close_and_invented_quote_is_missing() -> None:
    assert match_quote("global average pooling over the time axis", PDF_TEXT) != "exact"
    assert (
        match_quote("averaging (GAP) on the time axis, finished by a layer", PDF_TEXT)
        == "close"
    )
    assert match_quote("our model can read minds", PDF_TEXT) == "missing"


def test_sentences_keep_their_citations_and_skip_abbreviations() -> None:
    report = (
        "## Findings\n\nFan et al. show it. [1] Others, e.g. X, do not [2]. Last one.\n"
        "- A point [3].\n| A | yes [4] |\n"
    )

    assert split_sentences(report) == [
        "## Findings",
        "Fan et al. show it. [1]",
        "Others, e.g. X, do not [2].",
        "Last one.",
        "A point [3].",
        "| A | yes [4] |",
    ]
    assert [s.numbers for s in cited_sentences(report)] == [(1,), (2,), (3,), (4,)]


def test_quote_belongs_to_the_citation_right_after_it() -> None:
    quotes = find_quotes('One says "a b. C d" [1], the other \u201ce f\u201d [2][3].')

    assert [(q.text, q.numbers) for q in quotes] == [
        ("a b. C d", (1,)),
        ("e f", (2, 3)),
    ]


def test_short_text_is_sent_whole_and_long_text_by_best_parts() -> None:
    assert select_text("short", ["x"]) == "short"
    text = "filler " * 2000 + "pooling makes the length free " + "filler " * 2000

    chosen = select_text(text, ["Pooling frees the length [1]."], limit=3000)

    assert "pooling makes the length free" in chosen
    assert len(chosen) < 3100


def test_table_row_keeps_its_shape_when_marked() -> None:
    row = "| A | yes [4] |"
    finding = Finding(check="claim", sentence=row, problem="not confirmed by [4]")

    report, checks = add_findings(f"| m | v |\n|---|---|\n{row}", [finding], ["Note."])

    assert report.endswith("| A | yes [4] \u26a0 |")
    assert checks.startswith("- Note.\n- \u26a0 A | yes [4]")


def test_source_text_includes_title_and_abstract() -> None:
    assert Source(1, "T", "A", "B").everything == "T\nA\nB"


def too_many_requests() -> RateLimitError:
    request = httpx.Request("POST", "http://llm.test")
    return RateLimitError(
        "slow", response=httpx.Response(429, request=request), body=None
    )


@pytest.mark.parametrize("first", ["one verdict missing", "rate limit"])
async def test_judge_is_asked_again_for_what_is_missing(
    first: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guardrails, "RATE_LIMIT_WAIT_SECONDS", 0)
    asked: list[list[int]] = []

    def judge(messages: list[Any]) -> Any:
        found = re.search(r"<sentences>(.*?)</sentences>", messages[1].text)
        ids = [item["id"] for item in json.loads(found[1])]  # type: ignore[index]
        asked.append(ids)
        if len(asked) == 1:
            if first == "rate limit":
                return too_many_requests()
            ids = ids[:1]
        return {"verdicts": [{"sentence": i, "verdict": "supported"} for i in ids]}

    guardrail = ClaimGuardrail(
        FakeChatModel(script={prompts.CHECK_CLAIMS: judge}), [Source(1, "T", "A")], 5
    )
    report = AIMessage("One thing [1]. Another thing [1].")

    result = await guardrail.aafter_agent({"messages": [report]}, None)  # type: ignore[arg-type]

    assert asked == ([[1, 2], [1, 2]] if first == "rate limit" else [[1, 2], [2]])
    assert result is not None
    assert result["findings"] == []
    assert result["check_notes"] == ["Claims: 2 of 2 cited sentences are confirmed."]
