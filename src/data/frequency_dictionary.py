"""Frequency dictionary construction and JSON persistence for Amharic words.

Owner: Hermela Kassahun (Student ID: Ugr /30673/15)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def build_frequency_dictionary(words: list[str]) -> dict[str, int]:
    """Build a word frequency dictionary sorted by descending frequency.

    Args:
        words: List of tokenized words.

    Returns:
        Dictionary mapping each non-empty word to its occurrence count.

    Raises:
        TypeError: If ``words`` is not a list or contains non-string items.
    """
    if not isinstance(words, list):
        raise TypeError("words must be a list of strings.")

    cleaned_words: list[str] = []
    for word in words:
        if not isinstance(word, str):
            raise TypeError("All items in words must be strings.")
        stripped = word.strip()
        if stripped:
            cleaned_words.append(stripped)

    counts = Counter(cleaned_words)
    # Sort descending by frequency, then lexicographically for deterministic output
    sorted_items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))

    # TODO: Add optional minimum frequency filtering (e.g., min_freq >= 2) to exclude
    # rare typos from the clean vocabulary once the 30,000+ word corpus is assembled.
    return dict(sorted_items)


def save_frequency_dictionary(frequencies: dict[str, int], output_path: str) -> None:
    """Save a word frequency dictionary to a UTF-8 JSON file.

    Args:
        frequencies: Mapping of word to integer frequency count.
        output_path: Destination JSON file path.

    Raises:
        ValueError: If ``output_path`` is empty or ``frequencies`` is invalid.
    """
    if not isinstance(frequencies, dict):
        raise TypeError("frequencies must be a dictionary.")
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(frequencies, file, ensure_ascii=False, indent=2)


def load_frequency_dictionary(file_path: str) -> dict[str, int]:
    """Load a word frequency dictionary from a UTF-8 JSON file.

    Args:
        file_path: Path to the saved JSON frequency dictionary.

    Returns:
        Dictionary mapping words to integer counts.

    Raises:
        ValueError: If ``file_path`` is empty or JSON is not a dict.
        FileNotFoundError: If ``file_path`` does not exist.
    """
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Frequency dictionary file not found: {file_path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise TypeError("Frequency dictionary JSON must represent a JSON object.")

    return {str(k): int(v) for k, v in data.items()}
