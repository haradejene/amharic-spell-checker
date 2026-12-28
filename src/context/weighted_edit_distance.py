"""Homophone- and confusion-weighted edit distance for Amharic words.

Owner: Keneni Asefa (Student ID: Ugr/30768/15)
"""

from __future__ import annotations

from src.errors.homophone_rules import build_homophone_lookup


def _get_substitution_cost(
    char1: str,
    char2: str,
    homophone_lookup: dict[str, list[str]],
    pair_weights: dict[str, float],
    default_homophone_cost: float,
) -> float:
    """Return substitution cost between two characters using confusion rules."""
    if char1 == char2:
        return 0.0

    direct_key = f"{char1}-{char2}"
    reverse_key = f"{char2}-{char1}"
    if direct_key in pair_weights:
        return float(pair_weights[direct_key])
    if reverse_key in pair_weights:
        return float(pair_weights[reverse_key])

    if char2 in homophone_lookup.get(char1, []):
        return default_homophone_cost

    return 1.0


def weighted_edit_distance(
    word1: str,
    word2: str,
    confusion_rules: dict | None = None,
) -> float:
    """Compute confusion-weighted edit distance between two Amharic words.

    Substitutions between configured homophone letters incur a lower cost
    (e.g., 0.25) than unrelated character substitutions (1.0), reflecting
    realistic Amharic spelling confusion patterns.

    Args:
        word1: First Amharic word.
        word2: Second Amharic word.
        confusion_rules: Loaded homophone/confusion rules dictionary
            (from ``data/homophones/homophone_pairs.json``). If ``None``,
            falls back to unit edit costs.

    Returns:
        Non-negative floating-point weighted edit distance.

    Raises:
        TypeError: If ``word1`` or ``word2`` is not a string.
    """
    if not isinstance(word1, str) or not isinstance(word2, str):
        raise TypeError("Both word1 and word2 must be strings.")

    if word1 == word2:
        return 0.0
    if not word1:
        return float(len(word2))
    if not word2:
        return float(len(word1))

    rules = confusion_rules or {}
    homophone_lookup = build_homophone_lookup(rules) if rules else {}
    raw_weights = rules.get("pair_weights", {})
    pair_weights = {
        k: float(v)
        for k, v in raw_weights.items()
        if isinstance(v, (int, float))
    }
    default_homophone_cost = float(rules.get("default_homophone_substitution_cost", 0.25))

    m, n = len(word1), len(word2)
    previous_row = [float(j) for j in range(n + 1)]

    for i in range(1, m + 1):
        current_row = [float(i)]
        for j in range(1, n + 1):
            insert_cost = current_row[j - 1] + 1.0
            delete_cost = previous_row[j] + 1.0
            sub_cost = previous_row[j - 1] + _get_substitution_cost(
                word1[i - 1],
                word2[j - 1],
                homophone_lookup,
                pair_weights,
                default_homophone_cost,
            )
            current_row.append(min(insert_cost, delete_cost, sub_cost))
        previous_row = current_row

    # TODO: Support order-level family weights (e.g., applying pair_weights across
    # all 7 vowel orders of a consonant family) and transposition weights.
    return round(previous_row[-1], 6)
