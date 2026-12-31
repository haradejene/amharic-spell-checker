
"""
Amharic Spell Checker
Tokenizer Module
"""

import re
import unicodedata
from collections.abc import Iterable, Iterator

from src.data.data_cleaner import clean_text

ETHIOPIC_RANGES = (
    (0x1200, 0x137F),
    (0x1380, 0x139F),
    (0x2D80, 0x2DDF),
    (0xAB00, 0xAB2F),
)


def is_ethiopic_character(character: str) -> bool:
    """Check whether a character belongs to an Ethiopic range."""
    code = ord(character)
    return any(start <= code <= end for start, end in ETHIOPIC_RANGES)


def is_amharic_token(token: str) -> bool:
    """
    Accept tokens containing only Ethiopic characters
    and Unicode combining marks.
    """
    if not token or not any(is_ethiopic_character(c) for c in token):
        return False

    return all(
        is_ethiopic_character(c)
        or unicodedata.category(c) in {"Mn", "Mc"}
        for c in token
    )


def contains_ethiopic(text: str) -> bool:
    """Check whether text contains at least one Ethiopic character."""
    return any(is_ethiopic_character(c) for c in text)


def tokenize(text: str, amharic_only: bool = True) -> list[str]:
    """Split text into word tokens."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = clean_text(text)

    tokens = re.findall(
        r"[^\W\d_]+(?:['’][^\W\d_]+)*",
        text,
        flags=re.UNICODE,
    )

    if amharic_only:
        tokens = [word for word in tokens if is_amharic_token(word)]

    return tokens


def tokenize_lines(
    lines: Iterable[str],
    amharic_only: bool = True,
) -> Iterator[str]:
    """Tokenize multiple lines progressively."""
    for line in lines:
        yield from tokenize(line, amharic_only=amharic_only)


if __name__ == "__main__":
    sample = (
        "እንደአንድ AAAAባደረካቸው "
        "nafkotaschenaki ኢትዮጵያ ።"
    )

    print("All tokens:", tokenize(sample, amharic_only=False))
    print("Amharic tokens:", tokenize(sample, amharic_only=True))
