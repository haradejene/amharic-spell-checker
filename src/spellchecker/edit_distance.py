"""Levenshtein edit distance calculation for Amharic words.

Owner: Hara Dejene (Student ID: Ugr/30631/15)
"""

from __future__ import annotations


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
    if not isinstance(word1, str) or not isinstance(word2, str):
        raise TypeError("Both word1 and word2 must be strings.")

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

    # TODO: Optionally evaluate Damerau-Levenshtein (adjacent transposition = 1)
    # for keyboard typo handling during baseline experiments.
    return previous_row[-1]
