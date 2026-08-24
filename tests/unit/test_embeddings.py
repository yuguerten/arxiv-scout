from types import SimpleNamespace

import litellm
import pytest

from app.models import PaperCandidate
from app.tools import embeddings


def paper() -> PaperCandidate:
    return PaperCandidate(
        arxiv_id="2401.12345",
        title="Scaling laws",
        abstract="A study of scaling laws.",
        arxiv_url="https://arxiv.org/abs/2401.12345",
        published_at="2025-01-01",
    )


@pytest.mark.asyncio
async def test_openrouter_embedding_configuration(monkeypatch):
    calls: dict[str, object] = {}

    async def fake_aembedding(**kwargs):
        calls.update(kwargs)
        return {"data": [{"embedding": [0.1] * 2048}]}

    monkeypatch.setattr(litellm, "aembedding", fake_aembedding)
    monkeypatch.setattr(
        embeddings,
        "get_settings",
        lambda: SimpleNamespace(
            embedding_provider="openrouter",
            embedding_model="nvidia/llama-nemotron-embed-vl-1b-v2:free",
            embedding_api_base="https://openrouter.ai/api/v1",
            openrouter_api_key="test-key",
            embedding_dimensions=2048,
        ),
    )

    result = await embeddings.embed_papers([paper()])

    assert result == [[0.1] * 2048]
    assert calls["model"] == ("openrouter/nvidia/llama-nemotron-embed-vl-1b-v2:free")
    assert calls["api_base"] == "https://openrouter.ai/api/v1"
    assert calls["api_key"] == "test-key"
    assert calls["encoding_format"] == "float"
