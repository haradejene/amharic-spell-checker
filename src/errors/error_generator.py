"""Synthetic Amharic spelling error generation utilities.

Supports character substitution, insertion, deletion, transposition, and
configurable homophone-based substitutions for creating non-overlapping
training and testing datasets.

Owner: Tsion Birhanu (Student ID: Ugr /31331/15)
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from src.errors.homophone_rules import build_homophone_lookup

SUPPORTED_ERROR_TYPES = ("substitution", "insertion", "deletion", "transposition", "homophone")

# Fallback Ethiopic characters for synthetic insertion/substitution when no homophone applies
_COMMON_ETHIOPIC_CHARS = list("ሀለሐመሠረሰሸቀበተቸነኘአከወዘየደጀገጠጨጰጸፈፐ")


def generate_synthetic_error(
    word: str,
    error_type: str | None = None,
    homophone_rules: dict | None = None,
    rng: random.Random | None = None,
) -> str:
    """Generate a single synthetic spelling error from a valid Amharic word.

    Args:
        word: Clean target Amharic word.
        error_type: Optional error operation (``'substitution'``,
            ``'insertion'``, ``'deletion'``, ``'transposition'``, or
            ``'homophone'``). If ``None``, an operation is chosen randomly.
        homophone_rules: Optional loaded homophone rules dict for homophone errors.
        rng: Optional ``random.Random`` instance for reproducible generation.

    Returns:
        Corrupted version of ``word``.

    Raises:
        ValueError: If ``word`` is empty or ``error_type`` is unsupported.
    """
    if not isinstance(word, str) or not word.strip():
        raise ValueError("word must be a non-empty string.")

    if error_type is not None and error_type not in SUPPORTED_ERROR_TYPES:
        raise ValueError(
            f"Unsupported error_type '{error_type}'. Expected one of {SUPPORTED_ERROR_TYPES}."
        )

    generator = rng or random
    chosen_type = error_type or generator.choice(["substitution", "insertion", "deletion", "transposition"])

    if chosen_type == "homophone":
        if homophone_rules:
            lookup = build_homophone_lookup(homophone_rules)
            eligible_indices = [idx for idx, ch in enumerate(word) if ch in lookup]
            if eligible_indices:
                idx = generator.choice(eligible_indices)
                replacement = generator.choice(lookup[word[idx]])
                return word[:idx] + replacement + word[idx + 1 :]
        # TODO: Decide whether to fall back or raise if word has no homophone characters.
        chosen_type = "substitution"

    if chosen_type == "deletion" and len(word) > 1:
        idx = generator.randrange(len(word))
        return word[:idx] + word[idx + 1 :]

    if chosen_type == "transposition" and len(word) > 1:
        idx = generator.randrange(len(word) - 1)
        chars = list(word)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)

    if chosen_type == "insertion":
        idx = generator.randrange(len(word) + 1)
        insert_char = generator.choice(_COMMON_ETHIOPIC_CHARS)
        return word[:idx] + insert_char + word[idx:]

    # Default: character substitution (also fallback for 1-char deletion/transposition)
    idx = generator.randrange(len(word))
    candidates = [ch for ch in _COMMON_ETHIOPIC_CHARS if ch != word[idx]]
    replacement = generator.choice(candidates)
    return word[:idx] + replacement + word[idx + 1 :]


def generate_error_dataset(
    words: list[str],
    samples_per_word: int = 1,
    split: str = "train",
    source: str = "synthetic",
    homophone_rules: dict | None = None,
    seed: int = 42,
) -> list[dict]:
    """Generate a dataset of paired correct and synthetic incorrect words.

    Each returned dictionary follows the project's standard CSV schema:
    ``correct_word``, ``incorrect_word``, ``error_type``, ``source``, ``split``.

    Args:
        words: List of clean Amharic words.
        samples_per_word: Number of synthetic errors to generate per word.
        split: Dataset split label (e.g., ``'train'`` or ``'test'``).
        source: Source identifier (default ``'synthetic'``).
        homophone_rules: Optional loaded homophone rules dictionary.
        seed: Random seed for reproducibility.

    Returns:
        List of dictionaries representing generated error pairs.

    Raises:
        ValueError: If ``words`` is empty or ``samples_per_word`` < 1.
    """
    if not isinstance(words, list) or not words:
        raise ValueError("words must be a non-empty list of strings.")
    if samples_per_word < 1:
        raise ValueError("samples_per_word must be at least 1.")

    rng = random.Random(seed)
    dataset: list[dict] = []

    # TODO: Add deduplication and explicit train/test disjointness checks so
    # synthetic training and testing examples never overlap.
    for word in words:
        if not isinstance(word, str) or not word.strip():
            continue
        for _ in range(samples_per_word):
            error_type = rng.choice(SUPPORTED_ERROR_TYPES)
            incorrect = generate_synthetic_error(
                word,
                error_type=error_type,
                homophone_rules=homophone_rules,
                rng=rng,
            )
            dataset.append(
                {
                    "correct_word": word,
                    "incorrect_word": incorrect,
                    "error_type": error_type,
                    "source": source,
                    "split": split,
                }
            )
    return dataset


def save_error_dataset_csv(records: list[dict], output_path: str) -> None:
    """Save generated error records to a CSV file using the standard schema."""
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")

    fieldnames = ["correct_word", "incorrect_word", "error_type", "source", "split"]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
