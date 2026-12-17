import pytest

from app.graph.citations import cited_numbers, normalize_citations, strip_citations


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A [1, 3].", "A [1][3]."),
        ("A [1-3].", "A [1][2][3]."),
        ("A [2; 4].", "A [2][4]."),
        ("A [1](https://evil.example/x).", "A [1]."),
        ("A [1].\n\n## References\n\n[2] Other", "A [1]."),
        ("A [1].\n\n**Références :**\n[2] Other", "A [1]."),
        ("A \u30101\u3011 and \u30102, 3\u3011.", "A [1] and [2][3]."),
        ("A \u30101\u20113\u3011, B \u30102\u2020source\u3011.", "A [1][2][3], B [2]."),
        ("A \u3010note\u3011.", "A \u3010note\u3011."),
        ("The references [1] are good.", "The references [1] are good."),
    ],
)
def test_normalize_citations(text: str, expected: str) -> None:
    assert normalize_citations(text) == expected


def test_strip_citations_keeps_the_valid_ones() -> None:
    text = strip_citations("A [1][9]. B [9].", {9})

    assert text == "A [1]. B."
    assert cited_numbers(text) == {1}
