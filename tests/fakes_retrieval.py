"""Fakes shared by the retrieval unit and integration tests."""

from datetime import date

from langchain_core.embeddings import Embeddings

from app.models import Passage

_TOPICS = [{"cat", "cats", "feline"}, {"car", "cars", "vehicle"}]


class TopicEmbeddings(Embeddings):
    """Words of one topic share a direction, so synonyms are close."""

    def embed_query(self, text: str) -> list[float]:
        words = set(text.casefold().split())
        return [0.1, *(float(bool(words & topic)) for topic in _TOPICS)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def passages(arxiv_id: str, *texts: str) -> list[Passage]:
    return [
        Passage(
            arxiv_id=arxiv_id,
            title="A study",
            text=text,
            url=f"https://arxiv.org/abs/{arxiv_id}",
            published_at=date(2024, 1, 2),
        )
        for text in texts
    ]
