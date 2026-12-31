"""Levenshtein and Damerau-Levenshtein edit distance for Amharic words.

Owner: Hara Dejene (Student ID: Ugr/30631/15)
"""

from __future__ import annotations


def _validate_strings(word1: str, word2: str) -> None:
    """Validate that both inputs are strings."""
    if not isinstance(word1, str) or not isinstance(word2, str):
        raise TypeError("Both word1 and word2 must be strings.")


def levenshtein_distance(word1: str, word2: str) -> int:
    """Compute the standard Levenshtein edit distance between two strings.

    Counts the minimum number of single-character insertions, deletions,
    and substitutions required to transform ``word1`` into ``word2``.
    Works directly on Unicode code points so Ethiopic characters are
    compared accurately.

    Args:
        word1: First input string.
        word2: Second input string.

    Returns:
        Non-negative integer edit distance.

    Raises:
        TypeError: If either input is not a string.
    """
    _validate_strings(word1, word2)

    if word1 == word2:
        return 0
    if not word1:
        return len(word2)
    if not word2:
        return len(word1)

    # Use a 1D rolling DP row to keep memory usage O(min(m, n))
    if len(word1) < len(word2):
        word1, word2 = word2, word1

    previous_row = list(range(len(word2) + 1))
    for i, char1 in enumerate(word1, start=1):
        current_row = [i]
        for j, char2 in enumerate(word2, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            substitute_cost = previous_row[j - 1] + (0 if char1 == char2 else 1)
            current_row.append(min(insert_cost, delete_cost, substitute_cost))
        previous_row = current_row

    return previous_row[-1]


def bounded_levenshtein_distance(
    word1: str,
    word2: str,
    max_distance: int,
) -> int | None:
    """Compute Levenshtein distance with early exit if it exceeds ``max_distance``.

    Args:
        word1: First input string.
        word2: Second input string.
        max_distance: Maximum edit distance threshold (>= 0).

    Returns:
        Exact integer edit distance if ``<= max_distance``, otherwise ``None``.

    Raises:
        TypeError: If either input is not a string.
        ValueError: If ``max_distance`` is negative.
    """
    _validate_strings(word1, word2)
    if max_distance < 0:
        raise ValueError("max_distance must be non-negative.")

    if abs(len(word1) - len(word2)) > max_distance:
        return None
    if word1 == word2:
        return 0
    if not word1:
        return len(word2) if len(word2) <= max_distance else None
    if not word2:
        return len(word1) if len(word1) <= max_distance else None

    if len(word1) < len(word2):
        word1, word2 = word2, word1

    previous_row = list(range(len(word2) + 1))
    for i, char1 in enumerate(word1, start=1):
        current_row = [i]
        row_min = i
        for j, char2 in enumerate(word2, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            substitute_cost = previous_row[j - 1] + (0 if char1 == char2 else 1)
            cell = min(insert_cost, delete_cost, substitute_cost)
            current_row.append(cell)
            row_min = min(row_min, cell)
        # Minimum value per DP row is non-decreasing across rows.
        if row_min > max_distance:
            return None
        previous_row = current_row

    distance = previous_row[-1]
    return distance if distance <= max_distance else None


def damerau_levenshtein_distance(word1: str, word2: str) -> int:
    """Compute Optimal String Alignment (Damerau-Levenshtein) edit distance.

    Treats adjacent character transpositions (such as ``ሰላም`` <-> ``ላሰም``)
    as a single edit (cost 1) in addition to insertions, deletions, and
    substitutions.

    Args:
        word1: First input string.
        word2: Second input string.

    Returns:
        Non-negative integer edit distance.

    Raises:
        TypeError: If either input is not a string.
    """
    _validate_strings(word1, word2)

    if word1 == word2:
        return 0
    if not word1:
        return len(word2)
    if not word2:
        return len(word1)

    m, n = len(word1), len(word2)
    prev_prev_row: list[int] | None = None
    prev_row = list(range(n + 1))

    for i in range(1, m + 1):
        curr_row = [i]
        c1 = word1[i - 1]
        for j in range(1, n + 1):
            c2 = word2[j - 1]
            cost = 0 if c1 == c2 else 1
            best = min(
                curr_row[j - 1] + 1,      # insertion
                prev_row[j] + 1,          # deletion
                prev_row[j - 1] + cost,   # substitution / match
            )
            if (
                prev_prev_row is not None
                and i > 1
                and j > 1
                and c1 == word2[j - 2]
                and word1[i - 2] == c2
            ):
                best = min(best, prev_prev_row[j - 2] + 1)
            curr_row.append(best)
        prev_prev_row = prev_row
        prev_row = curr_row

    return prev_row[-1]
