
"""
Amharic Spell Checker
Frequency Dictionary Module

Builds a word-frequency dictionary from the training corpus
and saves it as a UTF-8 JSON file.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.data.data_loader import load_corpus
from src.data.tokenizer import tokenize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "frequency_dictionary.json"


def build_frequency_dictionary(
    words: list[str] | str = "train",
    limit_lines: int | None = None,
    *,
    split: str | None = None,
) -> dict[str, int] | tuple[Counter, int]:
    """Build a word-frequency dictionary from a word list or corpus split.

    When given a ``list[str]`` of tokens, returns ``dict[str, int]`` sorted by
    descending frequency. When given a corpus split name (default ``"train"``),
    streams the corpus and returns ``(Counter, total_tokens)``.
    """
    if split is None and isinstance(words, list):
        cleaned_words = [
            word.strip()
            for word in words
            if isinstance(word, str) and word.strip()
        ]
        counts = Counter(cleaned_words)
        sorted_items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return dict(sorted_items)

    target_split = split if split is not None else str(words)

    if limit_lines is not None and limit_lines < 0:
        raise ValueError("limit_lines cannot be negative.")

    frequencies = Counter()
    total_tokens = 0

    for line in load_corpus(split=target_split, limit=limit_lines):
        tokens = tokenize(line, amharic_only=True)

        frequencies.update(tokens)
        total_tokens += len(tokens)

    return frequencies, total_tokens


def save_frequency_dictionary(
    frequencies: dict[str, int] | Counter,
    output_file: str | Path = OUTPUT_FILE,
    output_path: str | Path | None = None,
) -> Path:
    """Save word frequencies as a UTF-8 JSON object."""
    destination = Path(output_path if output_path is not None else output_file)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Sort alphabetically for consistent output.
    dictionary = dict(sorted(frequencies.items()))

    with destination.open("w", encoding="utf-8") as file:
        json.dump(
            dictionary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return destination


def load_frequency_dictionary(file_path: str) -> dict[str, int]:
    """Load a word frequency dictionary from a UTF-8 JSON file."""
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


def generate_frequency_dictionary(
    split: str = "train",
    limit_lines: int | None = None,
    output_file: str | Path = OUTPUT_FILE,
) -> dict:
    """Build, save, and summarize the frequency dictionary."""
    frequencies, total_tokens = build_frequency_dictionary(
        split=split,
        limit_lines=limit_lines,
    )

    saved_path = save_frequency_dictionary(
        frequencies,
        output_file,
    )

    return {
        "total_tokens": total_tokens,
        "unique_words": len(frequencies),
        "output_file": str(saved_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate the Amharic word-frequency dictionary."
    )

    parser.add_argument(
        "--limit-lines",
        type=int,
        default=None,
        help="Optional number of training lines to process for testing.",
    )

    args = parser.parse_args()

    print("Building Amharic Frequency Dictionary")
    print("-" * 45)

    result = generate_frequency_dictionary(
        split="train",
        limit_lines=args.limit_lines,
    )

    print(f"Total Amharic word tokens: {result['total_tokens']:,}")
    print(f"Unique Amharic words: {result['unique_words']:,}")
    print(f"Saved to: {result['output_file']}")
