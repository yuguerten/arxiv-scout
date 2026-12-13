"""Checks on the citation numbers of a report. No LLM here."""

from __future__ import annotations

import re
from collections.abc import Collection

# \u2013 is the long dash of "1\u20133".
# [1], [1, 2] or [1-3], with the link a model sometimes adds after it.
_CITATION = re.compile(r"\[(\d+(?:\s*[,;\u2013-]\s*\d+)*)\](?:\([^)\s]*\))?")
_REFERENCE_HEADING = re.compile(
    r"^[#*\s]*(references|sources|bibliography|références|bibliographie)[:*\s]*$",
    re.IGNORECASE | re.MULTILINE,
)


def normalize_citations(report: str) -> str:
    """Write every citation as [n], and drop a reference list made by the model.

    The real list is built from the approved papers. A number that appears only in
    the model's own list would otherwise count as used.
    """

    body = _REFERENCE_HEADING.split(report, maxsplit=1)[0]
    return _CITATION.sub(lambda match: _expand(match.group(1)), body).strip()


def cited_numbers(report: str) -> set[int]:
    return {int(number) for number in re.findall(r"\[(\d+)\]", report)}


def strip_citations(report: str, invalid: Collection[int]) -> str:
    """Remove the citations that point to no paper."""

    return re.sub(
        r"\s?\[(\d+)\]",
        lambda match: "" if int(match.group(1)) in invalid else match.group(0),
        report,
    )


def _expand(group: str) -> str:
    numbers: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group):
        bounds = [int(number) for number in re.split(r"\s*[\u2013-]\s*", part)]
        first, last = bounds[0], bounds[-1]
        if len(bounds) == 2 and first < last <= first + 50:
            numbers += range(first, last + 1)
        else:
            numbers += bounds
    return "".join(f"[{number}]" for number in numbers)
