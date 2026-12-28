"""Text cleaning utilities for Amharic corpora.

This module removes noise (such as HTML tags, URLs, and extra whitespace)
while preserving valid Ethiopic Unicode characters and Amharic punctuation.

Owner: Hermela Kassahun (Student ID: Ugr /30673/15)
"""

from __future__ import annotations

import re
import unicodedata

# Ethiopic Unicode blocks (main, supplement, extended, extended-A)
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")

# Valid Ethiopic character and punctuation range check helper
_ETHIOPIC_CHAR_PATTERN = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2F]")


def is_ethiopic_text(text: str) -> bool:
    """Return True if the text contains at least one Ethiopic character."""
    return bool(_ETHIOPIC_CHAR_PATTERN.search(text))


def clean_text(text: str) -> str:
    """Clean Amharic text without corrupting Ethiopic Unicode characters.

    Performs safe normalization:
    - Applies NFC Unicode normalization so Ethiopic code points remain intact.
    - Strips HTML tags and URLs.
    - Removes ASCII control characters while preserving spaces/newlines before
      collapsing repeated whitespace into single spaces.
    - Preserves Amharic punctuation such as ``።``, ``፣``, ``፤``, ``፥``, ``፦``, ``፧``, ``፨``.

    Note:
        This function intentionally does NOT collapse Amharic homophone letters
        (e.g., ``ሀ``/``ሐ``/``ኀ``), because preserving lexical orthography is
        essential for spell checking and homophone-aware correction.

    Args:
        text: Raw input text.

    Returns:
        Cleaned text string.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if not text:
        return ""

    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = _URL_PATTERN.sub(" ", cleaned)

    # Remove non-printable control characters while keeping normal whitespace
    cleaned = "".join(
        ch for ch in cleaned if ch in ("\n", "\t", " ") or not unicodedata.category(ch).startswith("C")
    )

    # TODO: Add corpus-specific noise filtering (e.g., boilerplate headers, stray Latin-only lines,
    # and optional Ethiopic numeral filtering) after inspecting collected raw datasets.
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned
