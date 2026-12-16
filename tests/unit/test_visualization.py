from datetime import date

import numpy as np

from app.models import PaperCandidate
from app.visualization.embeddings import project_embeddings, save_embedding_plot

VECTORS = [[1.0, 2.0, 3.0], [2.0, 1.0, 0.5], [3.0, 5.0, 1.0]]


def paper(index: int) -> PaperCandidate:
    return PaperCandidate(
        arxiv_id=f"2401.0000{index}",
        title=f"Paper {index}",
        arxiv_url=f"https://arxiv.org/abs/2401.0000{index}",
        published_at=date(2024, 1, 1),
        relevance_score=index / 10,
    )


def test_project_embeddings_returns_two_coordinates() -> None:
    coordinates = project_embeddings(VECTORS)

    assert coordinates.shape == (3, 2)
    assert np.isfinite(coordinates).all()


def test_save_embedding_plot_writes_png(tmp_path) -> None:
    output = save_embedding_plot(
        [paper(1), paper(2), paper(3)],
        VECTORS,
        tmp_path / "embeddings.png",
    )

    assert output.exists()
    assert output.suffix == ".png"
    assert output.read_bytes().startswith(b"\x89PNG")
