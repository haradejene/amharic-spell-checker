"""Homophone- and confusion-weighted edit distance for Amharic words.

Owner: Keneni Asefa (Student ID: Ugr/30768/15)
"""

from __future__ import annotations

from src.errors.homophone_rules import get_substitution_cost

# Single-slot cache keyed by object identity (`is`) for near-zero call overhead.
# Holding the reference prevents id reuse while the rules object is cached.
_CACHED_RULES: dict | None = None
_CACHED_COST_TABLE: dict[tuple[str, str], float] = {}


def _build_cost_table(confusion_rules: dict) -> dict[tuple[str, str], float]:
    """Compile pairwise substitution costs from confusion rules.

    Reuses :func:`src.errors.homophone_rules.get_substitution_cost` for base
    costs, and expands first-order ``pair_weights`` (such as ``"ሰ-ሠ": 0.2``)
    across every matching vowel order within each homophone group. Explicit
    order-specific entries in ``pair_weights`` take precedence over expanded
    first-order weights.
    """
    cost_table: dict[tuple[str, str], float] = {}
    raw_weights = confusion_rules.get("pair_weights", {})
    pair_weights: dict[str, float] = {
        k: float(v)
        for k, v in raw_weights.items()
        if isinstance(k, str) and isinstance(v, (int, float))
    }

    for group_data in confusion_rules.get("homophone_groups", {}).values():
        if not isinstance(group_data, dict):
            continue
        orders = group_data.get("orders", [])
        if not isinstance(orders, list) or not orders:
            continue
        first_order = orders[0]
        if not isinstance(first_order, list):
            continue

        for order_list in orders:
            if not isinstance(order_list, list):
                continue
            same_width = len(order_list) == len(first_order)
            for idx1, char1 in enumerate(order_list):
                if not isinstance(char1, str) or len(char1) != 1:
                    continue
                for idx2 in range(idx1 + 1, len(order_list)):
                    char2 = order_list[idx2]
                    if not isinstance(char2, str) or len(char2) != 1 or char1 == char2:
                        continue

                    direct_key = f"{char1}-{char2}"
                    reverse_key = f"{char2}-{char1}"
                    if direct_key in pair_weights:
                        cost = pair_weights[direct_key]
                    elif reverse_key in pair_weights:
                        cost = pair_weights[reverse_key]
                    else:
                        cost = get_substitution_cost(char1, char2, confusion_rules)
                        if same_width:
                            base1 = first_order[idx1]
                            base2 = first_order[idx2]
                            base_direct = f"{base1}-{base2}"
                            base_reverse = f"{base2}-{base1}"
                            if base_direct in pair_weights:
                                cost = pair_weights[base_direct]
                            elif base_reverse in pair_weights:
                                cost = pair_weights[base_reverse]

                    cost_table[(char1, char2)] = cost
                    cost_table[(char2, char1)] = cost

    # Preserve any explicit single-character pair_weights not covered by core groups.
    for key, weight in pair_weights.items():
        parts = key.split("-")
        if len(parts) == 2 and len(parts[0]) == 1 and len(parts[1]) == 1:
            char1, char2 = parts
            if char1 != char2:
                cost_table[(char1, char2)] = weight
                cost_table[(char2, char1)] = weight

    return cost_table


def _get_cost_table(confusion_rules: dict | None) -> dict[tuple[str, str], float]:
    """Return the cached substitution cost table for ``confusion_rules``."""
    global _CACHED_RULES, _CACHED_COST_TABLE

    if not confusion_rules:
        return {}
    if confusion_rules is _CACHED_RULES:
        return _CACHED_COST_TABLE

    table = _build_cost_table(confusion_rules)
    _CACHED_RULES = confusion_rules
    _CACHED_COST_TABLE = table
    return table


def weighted_edit_distance(
    word1: str,
    word2: str,
    confusion_rules: dict | None = None,
    transposition_cost: float = 1.0,
) -> float:
    """Compute confusion-weighted Damerau-Levenshtein distance between two words.

    Substitutions between configured homophone letters incur a lower cost
    (e.g., 0.2–0.25) than unrelated character substitutions (1.0). Adjacent
    character transpositions incur ``transposition_cost`` (default 1.0).

    Args:
        word1: First Amharic word.
        word2: Second Amharic word.
        confusion_rules: Loaded homophone/confusion rules dictionary
            (from ``data/homophones/homophone_pairs.json``). If ``None``,
            falls back to unit edit costs.
        transposition_cost: Cost of swapping two adjacent characters.

    Returns:
        Non-negative floating-point weighted edit distance.

    Raises:
        TypeError: If ``word1`` or ``word2`` is not a string.
        ValueError: If ``transposition_cost`` is negative.
    """
    if not isinstance(word1, str) or not isinstance(word2, str):
        raise TypeError("Both word1 and word2 must be strings.")
    if transposition_cost < 0:
        raise ValueError("transposition_cost must be non-negative.")

    if word1 == word2:
        return 0.0
    if not word1:
        return float(len(word2))
    if not word2:
        return float(len(word1))

    cost_table = _get_cost_table(confusion_rules)

    m, n = len(word1), len(word2)
    two_rows_ago: list[float] | None = None
    previous_row = [float(j) for j in range(n + 1)]

    for i in range(1, m + 1):
        char1 = word1[i - 1]
        current_row = [float(i)]
        for j in range(1, n + 1):
            char2 = word2[j - 1]
            insert_cost = current_row[j - 1] + 1.0
            delete_cost = previous_row[j] + 1.0
            if char1 == char2:
                sub_cost = previous_row[j - 1]
            else:
                sub_cost = previous_row[j - 1] + cost_table.get((char1, char2), 1.0)

            best = min(insert_cost, delete_cost, sub_cost)

            if (
                two_rows_ago is not None
                and j > 1
                and char1 == word2[j - 2]
                and word1[i - 2] == char2
            ):
                best = min(best, two_rows_ago[j - 2] + transposition_cost)

            current_row.append(best)
        two_rows_ago = previous_row
        previous_row = current_row

    return round(previous_row[-1], 6)
