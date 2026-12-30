"""Synthetic Amharic spelling error generation utilities.

Supports character substitution, insertion, deletion, transposition, and
configurable homophone-based substitutions for creating non-overlapping
training, validation, and testing datasets.

Error operations are Ethiopic-aware. Amharic letters are consonant+vowel
syllables (fidel), so substitution either keeps the consonant and changes the
vowel order (e.g. ``ሰ`` -> ``ሱ``, a common typing slip with transliteration
keyboards) or keeps the vowel order and changes the consonant (``ሰ`` -> ``ለ``).
Every generated error is guaranteed to differ from the original word, and its
``error_type`` label always names the operation that was actually applied.

Typical workflow::

    python -m src.errors.error_generator \\
        --dictionary data/processed/frequency_dictionary.json \\
        --output-dir data/synthetic

which writes ``train.csv``, ``val.csv`` and ``test.csv`` whose correct words
and incorrect words never overlap across splits.

Owner: Tsion Birhanu (Student ID: Ugr /31331/15)
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from src.errors.homophone_rules import (
    DEFAULT_RULES_PATH,
    build_homophone_lookup,
    load_homophone_rules,
)

SUPPORTED_ERROR_TYPES = ("substitution", "insertion", "deletion", "transposition", "homophone")
REAL_WORD_ERROR_TYPE = "real_word"
CSV_FIELDNAMES = ["correct_word", "incorrect_word", "error_type", "source", "split"]
OPTIONAL_CSV_FIELDNAMES = ["context"]
DEFAULT_SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}

# Code point of the 1st-order letter of every consonant row used in Amharic.
# Each row holds 7 vowel orders (ä u i a e ə o) at offsets 0-6; most rows also
# have a labialized "-wa" form at offset 7.
_AMHARIC_ROW_BASES = (
    0x1200, 0x1208, 0x1210, 0x1218, 0x1220, 0x1228, 0x1230, 0x1238,  # ሀ ለ ሐ መ ሠ ረ ሰ ሸ
    0x1240, 0x1260, 0x1268, 0x1270, 0x1278, 0x1280, 0x1290, 0x1298,  # ቀ በ ቨ ተ ቸ ኀ ነ ኘ
    0x12A0, 0x12A8, 0x12B8, 0x12C8, 0x12D0, 0x12D8, 0x12E0, 0x12E8,  # አ ከ ኸ ወ ዐ ዘ ዠ የ
    0x12F0, 0x1300, 0x1308, 0x1320, 0x1328, 0x1330, 0x1338, 0x1340,  # ደ ጀ ገ ጠ ጨ ጰ ጸ ፀ
    0x1348, 0x1350,  # ፈ ፐ
)
_VOWEL_ORDERS = 7

# char -> (row_base, vowel_order) for the 7 regular orders of every Amharic row.
_SYLLABLE_POSITION: dict[str, tuple[int, int]] = {
    chr(base + order): (base, order)
    for base in _AMHARIC_ROW_BASES
    for order in range(_VOWEL_ORDERS)
}
AMHARIC_SYLLABLES: tuple[str, ...] = tuple(_SYLLABLE_POSITION)

ErrorOperation = Callable[[str, random.Random, dict[str, list[str]]], str | None]


def _random_syllable(rng: random.Random, exclude: str = "") -> str:
    """Return a random Amharic syllable different from ``exclude``."""
    while True:
        char = rng.choice(AMHARIC_SYLLABLES)
        if char != exclude:
            return char


def _substitute(word: str, rng: random.Random, _lookup: dict[str, list[str]]) -> str | None:
    """Replace one character with a different Amharic syllable."""
    idx = rng.randrange(len(word))
    original = word[idx]
    position = _SYLLABLE_POSITION.get(original)

    if position is not None and rng.random() < 0.5:
        # Same consonant, different vowel order (e.g. ሰ -> ሱ).
        base, order = position
        new_order = rng.choice([o for o in range(_VOWEL_ORDERS) if o != order])
        replacement = chr(base + new_order)
    elif position is not None:
        # Same vowel order, different consonant (e.g. ሰ -> ለ).
        base, order = position
        new_base = rng.choice([b for b in _AMHARIC_ROW_BASES if b != base])
        replacement = chr(new_base + order)
    else:
        replacement = _random_syllable(rng, exclude=original)

    return word[:idx] + replacement + word[idx + 1 :]


def _insert(word: str, rng: random.Random, _lookup: dict[str, list[str]]) -> str:
    """Insert one extra character (a repeated keystroke or a random syllable)."""
    idx = rng.randrange(len(word) + 1)
    if idx > 0 and rng.random() < 0.3:
        insert_char = word[idx - 1]  # doubled letter
    else:
        insert_char = _random_syllable(rng)
    return word[:idx] + insert_char + word[idx:]


def _delete(word: str, rng: random.Random, _lookup: dict[str, list[str]]) -> str | None:
    """Delete one character (not applicable to single-character words)."""
    if len(word) < 2:
        return None
    idx = rng.randrange(len(word))
    return word[:idx] + word[idx + 1 :]


def _transpose(word: str, rng: random.Random, _lookup: dict[str, list[str]]) -> str | None:
    """Swap two adjacent, different characters."""
    positions = [idx for idx in range(len(word) - 1) if word[idx] != word[idx + 1]]
    if not positions:
        return None
    idx = rng.choice(positions)
    chars = list(word)
    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def _homophone(word: str, rng: random.Random, lookup: dict[str, list[str]]) -> str | None:
    """Swap one letter for a homophone letter of the same vowel order."""
    eligible = [idx for idx, char in enumerate(word) if lookup.get(char)]
    if not eligible:
        return None
    idx = rng.choice(eligible)
    return word[:idx] + rng.choice(lookup[word[idx]]) + word[idx + 1 :]


_OPERATIONS: dict[str, ErrorOperation] = {
    "substitution": _substitute,
    "insertion": _insert,
    "deletion": _delete,
    "transposition": _transpose,
    "homophone": _homophone,
}


def applicable_error_types(
    word: str,
    homophone_lookup: dict[str, list[str]] | None = None,
    error_types: Iterable[str] = SUPPORTED_ERROR_TYPES,
) -> list[str]:
    """Return the error types that can actually be applied to ``word``."""
    lookup = homophone_lookup or {}
    applicable: list[str] = []
    for error_type in error_types:
        if error_type == "deletion" and len(word) < 2:
            continue
        if error_type == "transposition" and not any(
            word[idx] != word[idx + 1] for idx in range(len(word) - 1)
        ):
            continue
        if error_type == "homophone" and not any(lookup.get(char) for char in word):
            continue
        applicable.append(error_type)
    return applicable


def _validate_error_type(error_type: str | None) -> None:
    if error_type is not None and error_type not in SUPPORTED_ERROR_TYPES:
        raise ValueError(
            f"Unsupported error_type '{error_type}'. Expected one of {SUPPORTED_ERROR_TYPES}."
        )


def generate_synthetic_error_with_type(
    word: str,
    error_type: str | None = None,
    homophone_rules: dict | None = None,
    rng: random.Random | None = None,
    homophone_lookup: dict[str, list[str]] | None = None,
) -> tuple[str, str]:
    """Generate one synthetic error and report which operation was applied.

    If the requested ``error_type`` cannot be applied to ``word`` (for
    example ``'homophone'`` on a word without homophone letters, or
    ``'deletion'`` on a one-letter word), the error falls back to
    ``'substitution'`` and the returned type says so.

    Returns:
        ``(incorrect_word, applied_error_type)``. ``incorrect_word`` always
        differs from ``word``.

    Raises:
        ValueError: If ``word`` is empty or ``error_type`` is unsupported.
    """
    if not isinstance(word, str) or not word.strip():
        raise ValueError("word must be a non-empty string.")
    _validate_error_type(error_type)

    generator = rng or random.Random()
    if homophone_lookup is None:
        homophone_lookup = build_homophone_lookup(homophone_rules) if homophone_rules else {}

    if error_type is None:
        # Homophone errors are only chosen when explicitly requested, matching
        # the original contract of generate_synthetic_error.
        candidates = applicable_error_types(
            word, homophone_lookup, ("substitution", "insertion", "deletion", "transposition")
        )
        chosen_type = generator.choice(candidates)
    elif error_type in applicable_error_types(word, homophone_lookup, (error_type,)):
        chosen_type = error_type
    else:
        chosen_type = "substitution"

    result = _OPERATIONS[chosen_type](word, generator, homophone_lookup)
    if result is None or result == word:
        # Substitution with a different syllable always changes the word.
        chosen_type = "substitution"
        result = _substitute(word, generator, homophone_lookup)
    return result, chosen_type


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
            ``'homophone'``). If ``None``, one of the first four is chosen
            randomly. Inapplicable types fall back to substitution; use
            :func:`generate_synthetic_error_with_type` to learn which
            operation was applied.
        homophone_rules: Optional loaded homophone rules dict for homophone errors.
        rng: Optional ``random.Random`` instance for reproducible generation.

    Returns:
        Corrupted version of ``word`` (always different from ``word``).

    Raises:
        ValueError: If ``word`` is empty or ``error_type`` is unsupported.
    """
    incorrect, _applied = generate_synthetic_error_with_type(
        word, error_type=error_type, homophone_rules=homophone_rules, rng=rng
    )
    return incorrect


def generate_error_dataset(
    words: list[str],
    samples_per_word: int = 1,
    split: str = "train",
    source: str = "synthetic",
    homophone_rules: dict | None = None,
    seed: int = 42,
    error_types: Iterable[str] | None = None,
    vocabulary: Iterable[str] | None = None,
    allow_real_words: bool = False,
    exclude_forms: set[str] | None = None,
    max_attempts: int = 20,
) -> list[dict]:
    """Generate a dataset of paired correct and synthetic incorrect words.

    Each returned dictionary follows the project's standard CSV schema:
    ``correct_word``, ``incorrect_word``, ``error_type``, ``source``, ``split``.

    Guarantees:
        * Duplicate input words are processed once.
        * Every ``(correct_word, incorrect_word)`` pair is unique and the two
          words always differ.
        * ``error_type`` is the operation actually applied, chosen uniformly
          among the types applicable to each word.

    Args:
        words: List of clean Amharic words.
        samples_per_word: Number of distinct synthetic errors per word.
        split: Dataset split label (e.g., ``'train'``, ``'val'``, ``'test'``).
        source: Source identifier (default ``'synthetic'``).
        homophone_rules: Optional loaded homophone rules dictionary.
        seed: Random seed for reproducibility.
        error_types: Subset of :data:`SUPPORTED_ERROR_TYPES` to draw from.
        vocabulary: Optional set of valid words. Errors that accidentally form
            a valid word are retried, or labelled ``'real_word'`` when
            ``allow_real_words`` is ``True``.
        allow_real_words: Keep real-word errors (labelled ``'real_word'``).
        exclude_forms: Incorrect forms that must not be produced (used to keep
            splits disjoint). Generated forms are added to this set.
        max_attempts: Retries per sample before giving up on that sample.

    Returns:
        List of dictionaries representing generated error pairs. A word may
        get fewer than ``samples_per_word`` records if no new valid error
        could be found within ``max_attempts``.

    Raises:
        ValueError: If ``words`` is empty, ``samples_per_word`` < 1, or an
            unsupported error type is requested.
    """
    if not isinstance(words, list) or not words:
        raise ValueError("words must be a non-empty list of strings.")
    if samples_per_word < 1:
        raise ValueError("samples_per_word must be at least 1.")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    allowed_types = tuple(error_types) if error_types is not None else SUPPORTED_ERROR_TYPES
    if not allowed_types:
        raise ValueError("error_types must contain at least one error type.")
    for error_type in allowed_types:
        _validate_error_type(error_type)

    rng = random.Random(seed)
    lookup = build_homophone_lookup(homophone_rules) if homophone_rules else {}
    vocab = set(vocabulary) if vocabulary is not None else set()
    excluded = exclude_forms if exclude_forms is not None else set()

    unique_words = list(dict.fromkeys(w.strip() for w in words if isinstance(w, str) and w.strip()))
    dataset: list[dict] = []

    for word in unique_words:
        word_types = applicable_error_types(word, lookup, allowed_types) or ["substitution"]
        produced: set[str] = set()
        for _ in range(samples_per_word):
            for _attempt in range(max_attempts):
                requested = rng.choice(word_types)
                incorrect, applied = generate_synthetic_error_with_type(
                    word, error_type=requested, rng=rng, homophone_lookup=lookup
                )
                if incorrect in produced or incorrect in excluded:
                    continue
                if incorrect in vocab:
                    if not allow_real_words:
                        continue
                    applied = REAL_WORD_ERROR_TYPE
                produced.add(incorrect)
                excluded.add(incorrect)
                dataset.append(
                    {
                        "correct_word": word,
                        "incorrect_word": incorrect,
                        "error_type": applied,
                        "source": source,
                        "split": split,
                    }
                )
                break
    return dataset


def split_words(
    words: Iterable[str],
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Shuffle unique words and divide them into disjoint splits.

    Args:
        words: Clean Amharic words (duplicates are removed).
        ratios: Mapping of split name to fraction, e.g.
            ``{"train": 0.8, "val": 0.1, "test": 0.1}`` (normalized to sum 1).
        seed: Random seed for a reproducible shuffle.

    Returns:
        Mapping of split name to a list of words; no word is in two splits.
    """
    split_ratios = dict(ratios) if ratios is not None else dict(DEFAULT_SPLIT_RATIOS)
    if not split_ratios or any(value < 0 for value in split_ratios.values()):
        raise ValueError("ratios must be a non-empty mapping of non-negative fractions.")
    total_ratio = sum(split_ratios.values())
    if total_ratio <= 0:
        raise ValueError("ratios must sum to a positive value.")

    unique_words = sorted({w.strip() for w in words if isinstance(w, str) and w.strip()})
    random.Random(seed).shuffle(unique_words)

    splits: dict[str, list[str]] = {}
    start = 0
    cumulative = 0.0
    names = list(split_ratios)
    for position, name in enumerate(names):
        cumulative += split_ratios[name] / total_ratio
        end = len(unique_words) if position == len(names) - 1 else round(cumulative * len(unique_words))
        splits[name] = unique_words[start:end]
        start = end
    return splits


def find_split_overlap(datasets: dict[str, list[dict]]) -> dict[str, set[str]]:
    """Return every word that leaks between splits.

    A word leaks if it appears (as a correct or an incorrect word) in more
    than one split. An empty result means the splits are fully disjoint.

    Returns:
        Mapping ``"splitA/splitB"`` -> set of shared words (only non-empty
        overlaps are included).
    """
    words_by_split = {
        name: {r["correct_word"] for r in records} | {r["incorrect_word"] for r in records}
        for name, records in datasets.items()
    }
    names = list(words_by_split)
    overlap: dict[str, set[str]] = {}
    for idx, first in enumerate(names):
        for second in names[idx + 1 :]:
            shared = words_by_split[first] & words_by_split[second]
            if shared:
                overlap[f"{first}/{second}"] = shared
    return overlap


def generate_split_datasets(
    words: Iterable[str],
    ratios: dict[str, float] | None = None,
    samples_per_word: int = 1,
    homophone_rules: dict | None = None,
    seed: int = 42,
    source: str = "synthetic",
    error_types: Iterable[str] | None = None,
    vocabulary: Iterable[str] | None = None,
    allow_real_words: bool = False,
) -> dict[str, list[dict]]:
    """Generate train/val/test error datasets with zero overlap between splits.

    Correct words are split disjointly with :func:`split_words`. An incorrect
    form is never reused by another split and never equals a correct word of
    another split, so no word string is shared between splits.

    Returns:
        Mapping of split name to its list of error records.

    Raises:
        RuntimeError: If the overlap check fails (should never happen).
    """
    word_splits = split_words(words, ratios=ratios, seed=seed)
    all_correct = {word for split_list in word_splits.values() for word in split_list}
    types = tuple(error_types) if error_types is not None else None
    vocab = set(vocabulary) if vocabulary is not None else None
    used_incorrect: set[str] = set()

    datasets: dict[str, list[dict]] = {}
    for offset, (split_name, split_list) in enumerate(word_splits.items()):
        if not split_list:
            datasets[split_name] = []
            continue
        # Forbid other splits' correct words and every incorrect form already
        # produced by an earlier split.
        forbidden = (all_correct - set(split_list)) | used_incorrect
        records = generate_error_dataset(
            split_list,
            samples_per_word=samples_per_word,
            split=split_name,
            source=source,
            homophone_rules=homophone_rules,
            seed=seed + offset + 1,
            error_types=types,
            vocabulary=vocab,
            allow_real_words=allow_real_words,
            exclude_forms=forbidden,
        )
        used_incorrect.update(record["incorrect_word"] for record in records)
        datasets[split_name] = records

    overlap = find_split_overlap(datasets)
    if overlap:
        raise RuntimeError(f"Synthetic splits overlap: {sorted(overlap)}")
    return datasets


def summarize_error_dataset(records: list[dict]) -> dict:
    """Return record counts overall, per split, and per error type."""
    return {
        "num_records": len(records),
        "num_correct_words": len({r.get("correct_word") for r in records}),
        "by_split": dict(Counter(r.get("split", "") for r in records)),
        "by_error_type": dict(Counter(r.get("error_type", "") for r in records)),
    }


def save_error_dataset_csv(records: list[dict], output_path: str) -> None:
    """Save generated error records to a CSV file using the standard schema.

    The optional ``context`` column is written only when a record has one.
    """
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")

    fieldnames = list(CSV_FIELDNAMES)
    for optional in OPTIONAL_CSV_FIELDNAMES:
        if any(row.get(optional) for row in records):
            fieldnames.append(optional)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_error_dataset_csv(file_path: str) -> list[dict]:
    """Load an error dataset CSV written by :func:`save_error_dataset_csv`.

    Works for both synthetic and authentic error files that follow the
    schema in ``docs/dataset_documentation.md``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a required column is missing.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Error dataset file not found: {file_path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = [name for name in CSV_FIELDNAMES if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Error dataset {file_path} is missing columns: {missing}")
        return [dict(row) for row in reader]


def select_words_from_dictionary(
    frequency_dictionary: dict[str, int],
    min_frequency: int = 2,
    min_length: int = 2,
    max_words: int | None = None,
) -> list[str]:
    """Pick clean Amharic target words from a frequency dictionary.

    Rare tokens (below ``min_frequency``) are more likely to be typos or noise
    themselves, so they are skipped. Words are returned most frequent first.
    """
    from src.data.tokenizer import is_amharic_token

    if not isinstance(frequency_dictionary, dict):
        raise TypeError("frequency_dictionary must be a dictionary.")

    selected = [
        word
        for word, freq in frequency_dictionary.items()
        if int(freq) >= min_frequency and len(word) >= min_length and is_amharic_token(word)
    ]
    selected.sort(key=lambda word: (-int(frequency_dictionary[word]), word))
    return selected[:max_words] if max_words is not None else selected


def _configure_utf8_stdout() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: build non-overlapping synthetic CSV splits."""
    from src.data.frequency_dictionary import load_frequency_dictionary

    parser = argparse.ArgumentParser(
        description="Generate non-overlapping synthetic Amharic spelling error datasets."
    )
    parser.add_argument(
        "--dictionary",
        default="data/processed/frequency_dictionary.json",
        help="Frequency dictionary JSON (source of correct words and the valid-word vocabulary).",
    )
    parser.add_argument(
        "--words-file",
        default=None,
        help="Optional UTF-8 file with one correct word per line (used instead of --dictionary words).",
    )
    parser.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="Homophone rules JSON.")
    parser.add_argument("--output-dir", default="data/synthetic", help="Directory for the CSV files.")
    parser.add_argument("--samples-per-word", type=int, default=1)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--min-length", type=int, default=2)
    parser.add_argument("--max-words", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["train"])
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["val"])
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_SPLIT_RATIOS["test"])
    parser.add_argument(
        "--error-types",
        nargs="+",
        choices=SUPPORTED_ERROR_TYPES,
        default=None,
        help="Restrict generation to these error types (default: all).",
    )
    parser.add_argument(
        "--allow-real-words",
        action="store_true",
        help="Keep errors that form another valid word, labelled 'real_word'.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    _configure_utf8_stdout()
    rules = load_homophone_rules(args.rules)

    vocabulary: set[str] = set()
    if Path(args.dictionary).is_file():
        dictionary = load_frequency_dictionary(args.dictionary)
        vocabulary = set(dictionary)
    else:
        dictionary = {}

    if args.words_file:
        words_path = Path(args.words_file)
        words = [line.strip() for line in words_path.read_text(encoding="utf-8").splitlines()]
        words = [w for w in words if len(w) >= args.min_length]
        if args.max_words is not None:
            words = words[: args.max_words]
    elif dictionary:
        words = select_words_from_dictionary(
            dictionary,
            min_frequency=args.min_frequency,
            min_length=args.min_length,
            max_words=args.max_words,
        )
    else:
        parser.error(
            f"Frequency dictionary not found at {args.dictionary}. Build it with "
            "`python -m src.data.frequency_dictionary` or pass --words-file."
        )

    if not words:
        parser.error("No correct words selected; lower --min-frequency or --min-length.")

    datasets = generate_split_datasets(
        words,
        ratios={"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        samples_per_word=args.samples_per_word,
        homophone_rules=rules,
        seed=args.seed,
        error_types=args.error_types,
        vocabulary=vocabulary,
        allow_real_words=args.allow_real_words,
    )

    output_dir = Path(args.output_dir)
    print(f"Correct words selected: {len(words):,}")
    for split_name, records in datasets.items():
        output_path = output_dir / f"{split_name}.csv"
        save_error_dataset_csv(records, str(output_path))
        summary = summarize_error_dataset(records)
        print(
            f"  {split_name:<5} {summary['num_records']:>7,} records "
            f"({summary['num_correct_words']:,} words) -> {output_path}"
        )
        for error_type, count in sorted(summary["by_error_type"].items()):
            print(f"        {error_type:<14} {count:,}")
    print("Split overlap check: passed (no shared words between splits)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
