"""One spelling per arXiv paper, used for file keys and passages."""

from __future__ import annotations

import re

# New style: 2401.00001. Old style: hep-th/9901001 or math.GT/0309136.
_ARXIV_ID = re.compile(
    r"(?:\d{4}\.\d{4,5}|[a-z]+(?:-[a-z]+)*(?:\.[A-Z]{2})?/\d{7})", re.ASCII
)


def normalize_arxiv_id(value: str) -> str:
    """Drop the `arXiv:` prefix and version suffix, and reject anything else.

    The strict format also makes the ID safe in file paths and commands.
    """

    bare = re.sub(r"^arxiv:", "", value.strip(), flags=re.IGNORECASE)
    bare = re.sub(r"v\d+$", "", bare)
    if not _ARXIV_ID.fullmatch(bare):
        raise ValueError(f"Not an arXiv ID: {value!r}")
    return bare
