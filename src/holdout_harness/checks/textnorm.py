"""Text normalisation shared by the leakage checks."""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._:-][a-z0-9]+)*")


def normalize(text: str) -> str:
    """NFKC, casefold, and collapse every non-alphanumeric run to one space."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def tokens(text: str) -> list[str]:
    """Tokens that keep identifier punctuation such as '.', '_', ':' and '-'."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return _TOKEN_RE.findall(text)


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    if n <= 0 or len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}
