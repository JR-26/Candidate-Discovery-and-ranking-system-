"""Text normalization helpers used by ranking stages."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def normalize_text(value: object) -> str:
    """Return lowercase ASCII-ish text with stable whitespace."""

    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9+#./-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(value: str) -> set[str]:
    """Tokenize normalized text into a set for fast overlap checks."""

    return set(TOKEN_RE.findall(normalize_text(value)))


def phrase_hits(text: str, phrases: Iterable[str]) -> list[str]:
    """Return configured phrases present in normalized text."""

    haystack = f" {normalize_text(text)} "
    found: list[str] = []
    for phrase in phrases:
        needle = f" {normalize_text(phrase)} "
        if needle in haystack:
            found.append(phrase)
    return found


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a numeric value to a closed interval."""

    return max(low, min(high, value))

