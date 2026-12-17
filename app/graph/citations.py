"""Checks on the citations and the quotes of a report. No LLM here."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

# \u2010 to \u2013 are other dashes, as in "1\u20133".
# [1], [1, 2] or [1-3], with the link a model sometimes adds after it.
_CITATION = re.compile(r"\[(\d+(?:\s*[,;\u2010-\u2013-]\s*\d+)*)\](?:\([^)\s]*\))?")
# Some models write \u30101\u3011, or \u30101\u2020source\u3011, instead of [1].
_OTHER_BRACKETS = re.compile(
    r"\u3010\s*(\d[\d\s,;\u2010-\u2013-]*)(?:\u2020[^\u3011]*)?\u3011"
)
# The writer knew that a source was needed, and had none.
UNKNOWN_SOURCE = re.compile(r"\[\s*\?+\s*\]")
_REFERENCE_HEADING = re.compile(
    r"^[#*\s]*(references|sources|bibliography|références|bibliographie)[:*\s]*$",
    re.IGNORECASE | re.MULTILINE,
)

_QUOTE = re.compile(
    r"[\"\u201c\u201d\u00ab]([^\"\u201c\u201d\u00ab\u00bb\n]+)[\"\u201c\u201d\u00bb]"
)
# A full stop ends a sentence, with the citations written after it, unless it
# belongs to one of these.
_SENTENCE_END = re.compile(
    r"(?<!\bal)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bcf)(?<!\bFig)(?<!\bEq)"
    r"[.!?][\"\u201d\u00bb*_)]*(?:\s?\[\d+\])*(?=\s)"
)
_LINE_START = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+|>\s*)*")
CLOSE_QUOTE = 0.8  # share of a quote found in one piece


@dataclass(frozen=True)
class Sentence:
    text: str  # exactly as in the report
    numbers: tuple[int, ...]


@dataclass(frozen=True)
class Quote:
    text: str
    sentence: str  # the sentence around it, exactly as in the report
    numbers: tuple[int, ...]  # the citation right after it, or any in the sentence


def normalize_citations(report: str) -> str:
    """Write every citation as [n], and drop a reference list made by the model.

    The real list is built from the approved papers. A number that appears only in
    the model's own list would otherwise count as used.
    """

    body = _REFERENCE_HEADING.split(report, maxsplit=1)[0]
    body = _OTHER_BRACKETS.sub(lambda match: f"[{match[1].strip(' ,;')}]", body)
    return _CITATION.sub(lambda match: _expand(match.group(1)), body).strip()


def cited_numbers(report: str) -> set[int]:
    return {int(number) for number in re.findall(r"\[(\d+)\]", report)}


def split_sentences(report: str) -> list[str]:
    """The sentences of a Markdown report. A heading or a table row is one."""

    found: list[str] = []
    for line in report.splitlines():
        line = line[_LINE_START.match(line).end() :].strip()  # type: ignore[union-attr]
        if line.startswith(("#", "|")):
            found.append(line)
            continue
        # A full stop inside a quote does not end the sentence.
        masked = _QUOTE.sub(lambda match: '"' + "x" * len(match[1]) + '"', line)
        start = 0
        for end in _SENTENCE_END.finditer(masked):
            found.append(line[start : end.end()].strip())
            start = end.end()
        found.append(line[start:].strip())
    return [sentence for sentence in found if sentence]


def cited_sentences(report: str) -> list[Sentence]:
    sentences = (Sentence(s, _numbers(s)) for s in split_sentences(report))
    return [sentence for sentence in sentences if sentence.numbers]


def find_quotes(report: str) -> list[Quote]:
    quotes = []
    for sentence in split_sentences(report):
        for match in _QUOTE.finditer(sentence):
            after = re.search(r"(?:\[\d+\])+", sentence[match.end() :])
            numbers = _numbers(after[0] if after else sentence)
            quotes.append(Quote(match[1].strip(), sentence, numbers))
    return quotes


def match_quote(quote: str, text: str) -> Literal["exact", "close", "missing"]:
    """Is the quote in the text? Spaces, case and punctuation do not count: the
    text of a PDF has its own line breaks, hyphens and ligatures.
    """

    haystack = _letters(text)
    parts = re.split(r"\.\.\.|\u2026|\[[^\]]*\]", quote)  # "a ... b" is two quotes
    needles = [letters for part in parts if (letters := _letters(part))]
    if not needles:
        return "missing"
    if all(needle in haystack for needle in needles):
        return "exact"
    for needle in needles:
        matcher = SequenceMatcher(None, needle, haystack, autojunk=False)
        if matcher.find_longest_match().size < CLOSE_QUOTE * len(needle):
            return "missing"
    return "close"


def _letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", text).casefold())


def _numbers(text: str) -> tuple[int, ...]:
    return tuple(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", text)))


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
        bounds = [int(number) for number in re.split(r"\s*[\u2010-\u2013-]\s*", part)]
        first, last = bounds[0], bounds[-1]
        if len(bounds) == 2 and first < last <= first + 50:
            numbers += range(first, last + 1)
        else:
            numbers += bounds
    return "".join(f"[{number}]" for number in numbers)
