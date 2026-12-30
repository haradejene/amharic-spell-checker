"""Loader and lookup helpers for configurable Amharic homophone rules.

The rules live in ``data/homophones/homophone_pairs.json``. Each homophone
group lists its letters aligned by vowel order, so a confusion swaps only the
consonant (e.g. ``ሰ`` <-> ``ሠ``, ``ሱ`` <-> ``ሡ``) and never the vowel.

Besides the lookups used by the error generator and the weighted edit
distance, this module offers two corpus research helpers:

* :func:`find_homophone_word_pairs` lists real-word homophone pairs, i.e. two
  dictionary words that differ only by a homophone letter (these are the
  valid-word errors that OOV detection cannot catch).
* :func:`homophone_character_statistics` measures how often each homophone
  letter is used in the corpus.

Run ``python -m src.errors.homophone_rules --help`` for the command-line report.

Owner: Tsion Birhanu (Student ID: Ugr /31331/15)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Iterable
from pathlib import Path

DEFAULT_RULES_PATH = Path("data/homophones/homophone_pairs.json")
DEFAULT_HOMOPHONE_COST = 0.25
DEFAULT_EXTENDED_COST = 0.5
UNRELATED_SUBSTITUTION_COST = 1.0


def _find_group_problems(groups: object, section: str) -> list[str]:
    """Return a description of every structural problem in a ``groups`` mapping."""
    if not isinstance(groups, dict):
        return [f"'{section}' must be an object"]

    problems: list[str] = []
    for group_name, group_data in groups.items():
        orders = group_data.get("orders", []) if isinstance(group_data, dict) else None
        if not isinstance(orders, list):
            problems.append(f"group '{group_name}' must be an object with an 'orders' list")
            continue
        for order_list in orders:
            if not isinstance(order_list, list) or len(order_list) < 2:
                problems.append(f"group '{group_name}': each order must list at least two characters")
                continue
            bad_chars = [c for c in order_list if not isinstance(c, str) or len(c) != 1]
            if bad_chars:
                problems.append(f"group '{group_name}': {bad_chars} are not single characters")
            elif len(set(order_list)) != len(order_list):
                problems.append(f"group '{group_name}': duplicate characters in {order_list}")
    return problems


def _validate_groups(groups: object, section: str) -> None:
    """Raise ``ValueError`` listing all problems if a ``groups`` mapping is malformed."""
    problems = _find_group_problems(groups, section)
    if problems:
        raise ValueError("Invalid homophone rules JSON: " + "; ".join(problems))


def load_homophone_rules(file_path: str) -> dict:
    """Load configurable Amharic homophone and confusion rules from JSON.

    Args:
        file_path: Path to the JSON configuration file (e.g.,
            ``data/homophones/homophone_pairs.json``).

    Returns:
        Parsed dictionary containing ``homophone_groups``, ``pair_weights``,
        optional ``extended_confusions``, and configuration metadata.

    Raises:
        ValueError: If ``file_path`` is empty or the JSON structure is invalid.
        FileNotFoundError: If ``file_path`` does not exist.
    """
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Homophone rules file not found: {file_path}")

    with path.open("r", encoding="utf-8") as file:
        rules = json.load(file)

    if not isinstance(rules, dict) or "homophone_groups" not in rules:
        raise ValueError("Invalid homophone rules JSON: missing 'homophone_groups'.")

    _validate_groups(rules["homophone_groups"], "homophone_groups")

    extended = rules.get("extended_confusions")
    if extended is not None:
        if not isinstance(extended, dict):
            raise ValueError("Invalid homophone rules JSON: 'extended_confusions' must be an object.")
        _validate_groups(extended.get("groups", {}), "extended_confusions.groups")

    return rules


def _iter_groups(rules: dict, include_extended: bool) -> Iterable[tuple[dict, float]]:
    """Yield ``(group_data, group_cost)`` for every group in the selected sections."""
    default_cost = float(rules.get("default_homophone_substitution_cost", DEFAULT_HOMOPHONE_COST))
    for group_data in rules.get("homophone_groups", {}).values():
        yield group_data, float(group_data.get("substitution_cost", default_cost))

    if include_extended:
        extended = rules.get("extended_confusions") or {}
        extended_default = float(extended.get("default_substitution_cost", DEFAULT_EXTENDED_COST))
        for group_data in extended.get("groups", {}).values():
            yield group_data, float(group_data.get("substitution_cost", extended_default))


def build_homophone_lookup(rules: dict, include_extended: bool = False) -> dict[str, list[str]]:
    """Build a character-to-homophones mapping from loaded homophone rules.

    Args:
        rules: Dictionary returned by :func:`load_homophone_rules`.
        include_extended: Also include the lower-confidence
            ``extended_confusions`` groups (default ``False``).

    Returns:
        Dictionary mapping each Amharic character to a list of other
        homophone characters in the same phonetic order.
    """
    if not isinstance(rules, dict):
        raise TypeError("rules must be a dictionary.")

    lookup: dict[str, list[str]] = {}
    for group_data, _cost in _iter_groups(rules, include_extended):
        for order_list in group_data.get("orders", []):
            for char in order_list:
                existing = lookup.setdefault(char, [])
                for alt in order_list:
                    if alt != char and alt not in existing:
                        existing.append(alt)
    return lookup


def get_homophone_variants(char: str, rules: dict, include_extended: bool = False) -> list[str]:
    """Return known homophone alternatives for a single Amharic character.

    Args:
        char: Single Ethiopic character.
        rules: Loaded homophone rules dictionary.
        include_extended: Also consider ``extended_confusions`` groups.

    Returns:
        List of alternative homophone characters (empty if none configured).
    """
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError("char must be a single-character string.")

    lookup = build_homophone_lookup(rules, include_extended=include_extended)
    return lookup.get(char, [])


def get_substitution_cost(
    char1: str,
    char2: str,
    rules: dict,
    include_extended: bool = False,
) -> float:
    """Return the confusion cost of writing ``char2`` in place of ``char1``.

    Priority: identical characters (``0.0``) > explicit ``pair_weights`` >
    the cheapest group containing both characters in the same order >
    ``1.0`` for unrelated characters.
    """
    if char1 == char2:
        return 0.0
    if not isinstance(rules, dict):
        raise TypeError("rules must be a dictionary.")

    pair_weights = rules.get("pair_weights", {})
    for key in (f"{char1}-{char2}", f"{char2}-{char1}"):
        value = pair_weights.get(key)
        if isinstance(value, (int, float)):
            return float(value)

    best = UNRELATED_SUBSTITUTION_COST
    for group_data, cost in _iter_groups(rules, include_extended):
        for order_list in group_data.get("orders", []):
            if char1 in order_list and char2 in order_list:
                best = min(best, cost)
    return best


def get_homophone_group_name(char: str, rules: dict, include_extended: bool = False) -> str | None:
    """Return the name of the first group containing ``char`` (or ``None``)."""
    groups = dict(rules.get("homophone_groups", {}))
    if include_extended:
        groups.update((rules.get("extended_confusions") or {}).get("groups", {}))
    for group_name, group_data in groups.items():
        if any(char in order_list for order_list in group_data.get("orders", [])):
            return group_name
    return None


def generate_homophone_word_variants(
    word: str,
    rules: dict | None = None,
    max_substitutions: int = 1,
    include_extended: bool = False,
    lookup: dict[str, list[str]] | None = None,
) -> list[str]:
    """Generate spellings of ``word`` obtained by swapping homophone letters.

    Args:
        word: Amharic word.
        rules: Loaded homophone rules (ignored if ``lookup`` is given).
        max_substitutions: Maximum number of positions changed at once
            (1 or 2 is recommended; the number of variants grows quickly).
        include_extended: Also use ``extended_confusions`` groups.
        lookup: Optional prebuilt result of :func:`build_homophone_lookup`.

    Returns:
        Sorted list of distinct variants, excluding ``word`` itself.
    """
    if not isinstance(word, str):
        raise TypeError("word must be a string.")
    if max_substitutions < 1:
        raise ValueError("max_substitutions must be at least 1.")
    if lookup is None:
        if rules is None:
            raise ValueError("Either rules or lookup must be provided.")
        lookup = build_homophone_lookup(rules, include_extended=include_extended)

    positions = [idx for idx, char in enumerate(word) if lookup.get(char)]
    variants: set[str] = set()
    for count in range(1, min(max_substitutions, len(positions)) + 1):
        for chosen in itertools.combinations(positions, count):
            for replacements in itertools.product(*(lookup[word[idx]] for idx in chosen)):
                chars = list(word)
                for idx, replacement in zip(chosen, replacements):
                    chars[idx] = replacement
                variants.add("".join(chars))
    variants.discard(word)
    return sorted(variants)


def find_homophone_word_pairs(
    vocabulary: Iterable[str],
    rules: dict,
    include_extended: bool = False,
) -> list[tuple[str, str]]:
    """Find pairs of vocabulary words that differ by exactly one homophone letter.

    Such pairs are *real-word* homophone confusions: writing one in place of
    the other produces a valid dictionary word, so only context can reveal
    the error.

    Returns:
        Sorted list of ``(word_a, word_b)`` tuples with ``word_a < word_b``.
    """
    vocab = {word for word in vocabulary if isinstance(word, str) and word}
    lookup = build_homophone_lookup(rules, include_extended=include_extended)

    pairs: set[tuple[str, str]] = set()
    for word in vocab:
        for variant in generate_homophone_word_variants(word, lookup=lookup):
            if variant in vocab:
                pairs.add((min(word, variant), max(word, variant)))
    return sorted(pairs)


def homophone_character_statistics(
    frequency_dictionary: dict[str, int],
    rules: dict,
    include_extended: bool = False,
) -> dict[str, dict]:
    """Measure corpus usage of every homophone letter, grouped by family.

    Counts are token-weighted: a word seen 10 times contributes its letters
    10 times.

    Returns:
        ``{group_name: {"total": int, "characters": {char: int},
        "share": {char: float}}}`` where ``share`` is the fraction of the
        group's total usage taken by each letter.
    """
    if not isinstance(frequency_dictionary, dict):
        raise TypeError("frequency_dictionary must be a dictionary.")

    groups = dict(rules.get("homophone_groups", {}))
    if include_extended:
        groups.update((rules.get("extended_confusions") or {}).get("groups", {}))

    char_counts: dict[str, int] = {}
    for word, freq in frequency_dictionary.items():
        count = int(freq)
        for char in word:
            char_counts[char] = char_counts.get(char, 0) + count

    stats: dict[str, dict] = {}
    for group_name, group_data in groups.items():
        letters: list[str] = []
        for order_list in group_data.get("orders", []):
            letters.extend(char for char in order_list if char not in letters)
        counts = {char: char_counts.get(char, 0) for char in letters}
        total = sum(counts.values())
        stats[group_name] = {
            "total": total,
            "characters": counts,
            "share": {char: (count / total if total else 0.0) for char, count in counts.items()},
        }
    return stats


def _configure_utf8_stdout() -> None:
    """Make sure Ethiopic text can be printed on consoles with legacy encodings."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Print a homophone usage report for a frequency dictionary."""
    from src.data.frequency_dictionary import load_frequency_dictionary

    parser = argparse.ArgumentParser(
        description="Report homophone letter usage and real-word homophone pairs in a corpus."
    )
    parser.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="Homophone rules JSON.")
    parser.add_argument(
        "--dictionary",
        default="data/processed/frequency_dictionary.json",
        help="Frequency dictionary JSON produced by src.data.frequency_dictionary.",
    )
    parser.add_argument("--top", type=int, default=20, help="Number of word pairs to print.")
    parser.add_argument(
        "--include-extended",
        action="store_true",
        help="Also analyse the opt-in extended_confusions groups.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON file for the full report.")
    args = parser.parse_args(argv)

    _configure_utf8_stdout()
    rules = load_homophone_rules(args.rules)
    dictionary = load_frequency_dictionary(args.dictionary)

    stats = homophone_character_statistics(dictionary, rules, args.include_extended)
    pairs = find_homophone_word_pairs(dictionary, rules, args.include_extended)
    pairs.sort(key=lambda pair: -(dictionary.get(pair[0], 0) + dictionary.get(pair[1], 0)))

    print(f"Vocabulary size: {len(dictionary):,}")
    print("\nHomophone letter usage (token-weighted):")
    for group_name, group_stats in stats.items():
        used = {c: n for c, n in group_stats["characters"].items() if n}
        print(f"  {group_name}: total {group_stats['total']:,}")
        for char, count in sorted(used.items(), key=lambda item: -item[1]):
            print(f"    {char}  {count:>10,}  ({group_stats['share'][char]:.1%})")

    print(f"\nReal-word homophone pairs found: {len(pairs):,}")
    for word_a, word_b in pairs[: args.top]:
        print(f"  {word_a} ({dictionary.get(word_a, 0)})  <->  {word_b} ({dictionary.get(word_b, 0)})")

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "vocabulary_size": len(dictionary),
            "character_statistics": stats,
            "real_word_pairs": [
                {"word_a": a, "word_b": b, "freq_a": dictionary.get(a, 0), "freq_b": dictionary.get(b, 0)}
                for a, b in pairs
            ],
        }
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nFull report saved to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
