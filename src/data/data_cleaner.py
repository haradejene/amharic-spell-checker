
"""
Amharic Spell Checker
Data Cleaner Module

Normalizes Amharic text while preserving meaningful Ethiopic
characters, punctuation, and other readable content.
"""

import re
import unicodedata
from collections.abc import Iterable, Iterator

_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

# Characters that can accidentally appear in copied or collected text.
UNWANTED_INVISIBLE_CHARACTERS = {
    "\ufeff",  # Byte Order Mark
    "\u200b",  # Zero-width space
    "\u200c",  # Zero-width non-joiner
    "\u200d",  # Zero-width joiner
}


def clean_text(text: str) -> str:
    """
    Normalize and clean a text string.

    Preserves Amharic characters, Latin characters, numbers,
    and punctuation such as ። ፣ ፤ and ፡.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize Unicode into a consistent representation.
    text = unicodedata.normalize("NFC", text)

    # Strip HTML tags and URLs without altering Ethiopic characters.
    text = _HTML_TAG_PATTERN.sub(" ", text)
    text = _URL_PATTERN.sub(" ", text)

    # Remove unwanted invisible characters.
    for character in UNWANTED_INVISIBLE_CHARACTERS:
        text = text.replace(character, "")

    # Remove control characters, except ordinary whitespace.
    text = "".join(
        character
        for character in text
        if unicodedata.category(character) != "Cc"
        or character in "\t\n\r"
    )

    # Replace repeated whitespace with a single space.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_lines(lines: Iterable[str]) -> Iterator[str]:
    """
    Clean multiple lines without loading the entire corpus
    into memory.
    """
    for line in lines:
        cleaned = clean_text(line)

        if cleaned:
            yield cleaned


if __name__ == "__main__":
    sample = (
        "  እንደአንድ   ኢትዮጵያዊት ሴት ።  "
        "nafkotaschenaki \ufeff "
    )

    print("Original text:")
    print(repr(sample))

    print("\nCleaned text:")
    print(repr(clean_text(sample)))
