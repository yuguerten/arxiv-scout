import httpx

from app.config import Settings
from app.tools.semantic_scholar import SemanticScholarSource
from tests.fakes import make_paper


def answer_with(monkeypatch, status: int, payload=None) -> list[dict]:
    sent: list[dict] = []

    async def fake_request(client, method, url, **kwargs):
        sent.append(kwargs)
        return httpx.Response(status, request=httpx.Request(method, url), json=payload)

    monkeypatch.setattr("app.tools.semantic_scholar.request_with_retries", fake_request)
    return sent


async def test_rate_limit_returns_papers_without_fabricating_citations(monkeypatch):
    answer_with(monkeypatch, 429)
    papers = [make_paper("2401.12345v1")]

    result = await SemanticScholarSource(Settings(_env_file=None)).enrich(papers)

    assert result == papers
    assert result[0].citation_count is None


async def test_enrich_adds_citations_and_keeps_unknown_papers(monkeypatch):
    known = {
        "paperId": "s2-id",
        "externalIds": {},
        "citationCount": 12,
        "influentialCitationCount": 3,
    }
    sent = answer_with(monkeypatch, 200, [known, None])
    source = SemanticScholarSource(
        Settings(_env_file=None, semantic_scholar_api_key="test-key")
    )
    papers = [make_paper("2401.12345v1", doi="10.1/x"), make_paper("2401.12346")]

    result = await source.enrich(papers)

    assert result[0].citation_count == 12
    assert result[0].semantic_scholar_id == "s2-id"
    assert result[0].doi == "10.1/x"
    assert result[1].citation_count is None
    assert result[1].citation_retrieved_at is not None  # asked, but unknown
    assert sent[0]["json"] == {"ids": ["ARXIV:2401.12345", "ARXIV:2401.12346"]}
    assert sent[0]["headers"] == {"x-api-key": "test-key"}


async def test_enrich_nothing_makes_no_request(monkeypatch):
    sent = answer_with(monkeypatch, 200, [])

    assert await SemanticScholarSource(Settings(_env_file=None)).enrich([]) == []
    assert sent == []
