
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
from typing import Optional

from src.data.data_loader import load_corpus
from src.data.tokenizer import tokenize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "frequency_dictionary.json"


def build_frequency_dictionary(
    split: str = "train",
    limit_lines: Optional[int] = None,
) -> tuple[Counter, int]:
    """
    Count Amharic word frequencies from a corpus split.

    Args:
        split: Dataset split to process. Use train for the
               final spell-checking dictionary.
        limit_lines: Optional limit for testing.

    Returns:
        A Counter containing word frequencies and total token count.
    """
    if limit_lines is not None and limit_lines < 0:
        raise ValueError("limit_lines cannot be negative.")

    frequencies = Counter()
    total_tokens = 0

    for line in load_corpus(split=split, limit=limit_lines):
        words = tokenize(line, amharic_only=True)

        frequencies.update(words)
        total_tokens += len(words)

    return frequencies, total_tokens


def save_frequency_dictionary(
    frequencies: Counter,
    output_file: str | Path = OUTPUT_FILE,
) -> Path:
    """
    Save word frequencies as a UTF-8 JSON object.
    """
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort alphabetically for consistent output.
    dictionary = dict(sorted(frequencies.items()))

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            dictionary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return output_path


def generate_frequency_dictionary(
    split: str = "train",
    limit_lines: Optional[int] = None,
    output_file: str | Path = OUTPUT_FILE,
) -> dict:
    """
    Build, save, and summarize the frequency dictionary.
    """
    frequencies, total_tokens = build_frequency_dictionary(
        split=split,
        limit_lines=limit_lines,
    )

    output_path = save_frequency_dictionary(
        frequencies,
        output_file,
    )

    return {
        "total_tokens": total_tokens,
        "unique_words": len(frequencies),
        "output_file": str(output_path),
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
