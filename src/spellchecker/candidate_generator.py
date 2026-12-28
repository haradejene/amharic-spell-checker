"""Correction candidate generation and frequency-based ranking.

Owner: Hara Dejene (Student ID: Ugr/30631/15)
"""

from __future__ import annotations

from src.spellchecker.edit_distance import levenshtein_distance


def generate_candidates(
    word: str,
    dictionary: dict[str, int],
    max_distance: int = 2,
) -> list[str]:
    """Generate dictionary words within ``max_distance`` edits of ``word``.

    Args:
        word: Suspicious or out-of-vocabulary word.
        dictionary: Frequency dictionary mapping valid Amharic words to counts.
        max_distance: Maximum allowed Levenshtein edit distance (default 2).

    Returns:
        List of candidate words sorted by (edit_distance, -frequency, word).

    Raises:
        ValueError: If ``word`` is empty or ``max_distance`` is negative.
        TypeError: If ``dictionary`` is not a dict.
    """
    if not isinstance(word, str) or not word.strip():
        raise ValueError("word must be a non-empty string.")
    if not isinstance(dictionary, dict):
        raise TypeError("dictionary must be a dictionary mapping words to frequencies.")
    if max_distance < 0:
        raise ValueError("max_distance must be non-negative.")

    if not dictionary:
        return []

    scored_candidates: list[tuple[int, int, str]] = []
    word_len = len(word)

    # TODO: Optimize candidate lookup for 30,000+ words (e.g., length bucketing,
    # BK-tree, or SymSpell-style indexing) if latency grows in evaluation.
    for dict_word, freq in dictionary.items():
        if abs(len(dict_word) - word_len) > max_distance:
            continue
        distance = levenshtein_distance(word, dict_word)
        if distance <= max_distance:
            scored_candidates.append((distance, -int(freq), dict_word))

    scored_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return [candidate for _, _, candidate in scored_candidates]


def rank_candidates(candidates: list[str], frequencies: dict[str, int]) -> list[str]:
    """Rank correction candidates by descending corpus word frequency.

    Args:
        candidates: List of candidate correction words.
        frequencies: Dictionary mapping words to frequency counts.

    Returns:
        Candidates sorted from highest frequency to lowest frequency.

    Raises:
        TypeError: If ``candidates`` is not a list or ``frequencies`` is not a dict.
    """
    if not isinstance(candidates, list):
        raise TypeError("candidates must be a list of strings.")
    if not isinstance(frequencies, dict):
        raise TypeError("frequencies must be a dictionary.")

    # TODO: Consider combining edit distance and frequency into a composite
    # baseline score if pure frequency ranking favors overly common short words.
    return sorted(
        candidates,
        key=lambda cand: (-int(frequencies.get(cand, 0)), cand),
    )
