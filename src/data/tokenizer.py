"""Amharic word and sentence tokenization utilities.

Implements lightweight Python tokenization tailored for Ethiopic punctuation
and whitespace without relying on English-only NLP assumptions.

Owner: Hermela Kassahun (Student ID: Ugr /30673/15)
"""

from __future__ import annotations

import re

# Traditional Ethiopic punctuation and standard punctuation marks
ETHIOPIC_PUNCTUATION = "፡።፣፤፥፦፧፨"
COMMON_PUNCTUATION = ".,!?;:\"'()[]{}«»“”‘’—–-/"
ALL_EDGE_PUNCTUATION = ETHIOPIC_PUNCTUATION + COMMON_PUNCTUATION

# Ethiopic word separator (hulet netib: ፡) can appear between words in older/formal text
_WORD_SPLIT_PATTERN = re.compile(r"[\s\u1361]+")


def tokenize(text: str) -> list[str]:
    """Tokenize Amharic text into individual word tokens.

    Splits on whitespace and the traditional Ethiopic word separator (``፡``),
    then strips leading/trailing Ethiopic and common punctuation while
    preserving internal Ethiopic characters.

    Args:
        text: Input Amharic text.

    Returns:
        List of non-empty word tokens.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if not text.strip():
        return []

    raw_parts = _WORD_SPLIT_PATTERN.split(text.strip())
    tokens: list[str] = []
    for part in raw_parts:
        token = part.strip(ALL_EDGE_PUNCTUATION)
        if token:
            tokens.append(token)

    # TODO: Handle edge cases such as hyphenated Amharic compounds, Ethiopic numbers,
    # and abbreviations (e.g., ዓ.ም.) when processing the full 30,000+ word corpus.
    return tokens


def tokenize_sentences(text: str) -> list[str]:
    """Split Amharic text into sentences using Ethiopic and standard delimiters.

    Args:
        text: Input Amharic text.

    Returns:
        List of non-empty sentence strings.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if not text.strip():
        return []

    # TODO: Refine sentence boundary detection for abbreviations and quotation marks.
    parts = re.split(r"[።፧.!?]+", text)
    return [part.strip() for part in parts if part.strip()]
