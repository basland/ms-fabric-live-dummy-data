"""Token normalization and digest matching shared by the repository checks."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path

DATA = Path(__file__).parent / "data"

_LETTERS = re.compile(r"[^\W\d_]+")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")


def load_digests(name: str) -> frozenset[str]:
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip().lower() for line in lines if line.strip() and not line.startswith("#"))


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokens(text: str) -> set[str]:
    """Letter runs (casefolded) plus their camelCase parts."""
    out: set[str] = set()
    for run in _LETTERS.findall(fold(text)):
        out.add(run.casefold())
        out.update(part.casefold() for part in _CAMEL.findall(run))
    return out


def digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def hits(texts: Iterable[str], digests: frozenset[str]) -> bool:
    if not digests:
        return False
    return any(digest(t) in digests for text in texts for t in tokens(text))
