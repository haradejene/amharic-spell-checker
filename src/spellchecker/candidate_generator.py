"""Correction candidate generation, fast lexicon indexing, and ranking.

Owner: Hara Dejene (Student ID: Ugr/30631/15)
"""

from __future__ import annotations

import math

from src.spellchecker.edit_distance import (
    bounded_levenshtein_distance,
    damerau_levenshtein_distance,
)

_MAX_INDEX_DELETES = 2


def _generate_deletes(word: str, max_deletes: int) -> set[str]:
    """Generate all unique strings reachable by 0..``max_deletes`` deletions."""
    deletes: set[str] = {word}
    frontier: set[str] = {word}
    for _ in range(max_deletes):
        next_frontier: set[str] = set()
        for item in frontier:
            if len(item) <= 1:
                continue
            for idx in range(len(item)):
                deleted = item[:idx] + item[idx + 1 :]
                if deleted not in deletes:
                    deletes.add(deleted)
                    next_frontier.add(deleted)
        frontier = next_frontier
        if not frontier:
            break
    return deletes


class CandidateIndex:
    """Fast SymSpell-style deletion-neighborhood and length-bucket lexicon index.

    Eliminates full-vocabulary linear scans when looking up edit-distance
    candidates across 30,000+ Amharic dictionary words.
    """

    def __init__(
        self,
        dictionary: dict[str, int],
        max_index_distance: int = _MAX_INDEX_DELETES,
    ) -> None:
        """Build an index over ``dictionary`` for fast candidate retrieval."""
        if not isinstance(dictionary, dict):
            raise TypeError("dictionary must be a dictionary mapping words to frequencies.")
        if max_index_distance < 0:
            raise ValueError("max_index_distance must be non-negative.")

        self.dictionary = dictionary
        self.max_index_distance = min(max_index_distance, _MAX_INDEX_DELETES)
        self._deletes_index: dict[str, list[str]] = {}
        self._length_buckets: dict[int, list[str]] = {}

        for word in dictionary:
            if not isinstance(word, str) or not word:
                continue
            self._length_buckets.setdefault(len(word), []).append(word)
            for deleted in _generate_deletes(word, self.max_index_distance):
                self._deletes_index.setdefault(deleted, []).append(word)

    def _compute_distance(
        self,
        word: str,
        candidate: str,
        max_distance: int,
        use_damerau: bool,
    ) -> int | None:
        """Return exact edit distance if within ``max_distance``, else ``None``."""
        if use_damerau:
            dist = damerau_levenshtein_distance(word, candidate)
            return dist if dist <= max_distance else None
        return bounded_levenshtein_distance(word, candidate, max_distance)

    def lookup(
        self,
        word: str,
        max_distance: int = 2,
        use_damerau: bool = False,
    ) -> list[str]:
        """Return sorted dictionary candidates within ``max_distance`` of ``word``."""
        if not isinstance(word, str) or not word.strip():
            raise ValueError("word must be a non-empty string.")
        if max_distance < 0:
            raise ValueError("max_distance must be non-negative.")
        if not self.dictionary:
            return []

        word_len = len(word)
        raw_pool: set[str] = set()

        if max_distance <= self.max_index_distance:
            for deleted in _generate_deletes(word, max_distance):
                raw_pool.update(self._deletes_index.get(deleted, ()))
        else:
            for length in range(max(1, word_len - max_distance), word_len + max_distance + 1):
                raw_pool.update(self._length_buckets.get(length, ()))

        scored: list[tuple[int, int, str]] = []
        for candidate in raw_pool:
            if abs(len(candidate) - word_len) > max_distance:
                continue
            dist = self._compute_distance(word, candidate, max_distance, use_damerau)
            if dist is not None:
                scored.append((dist, -int(self.dictionary.get(candidate, 0)), candidate))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [cand for _, _, cand in scored]


def build_candidate_index(
    dictionary: dict[str, int],
    max_index_distance: int = _MAX_INDEX_DELETES,
) -> CandidateIndex:
    """Create a reusable :class:`CandidateIndex` for a frequency dictionary."""
    return CandidateIndex(dictionary, max_index_distance=max_index_distance)


def generate_candidates(
    word: str,
    dictionary: dict[str, int],
    max_distance: int = 2,
    use_damerau: bool = False,
    index: CandidateIndex | None = None,
) -> list[str]:
    """Generate dictionary words within ``max_distance`` edits of ``word``.

    Args:
        word: Suspicious or out-of-vocabulary word.
        dictionary: Frequency dictionary mapping valid Amharic words to counts.
        max_distance: Maximum allowed edit distance (default 2).
        use_damerau: If True, use Damerau-Levenshtein (transposition = 1).
        index: Optional prebuilt :class:`CandidateIndex` for fast repeated lookup.

    Returns:
        List of candidate words sorted by ``(edit_distance, -frequency, word)``.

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

    if index is not None:
        return index.lookup(word, max_distance=max_distance, use_damerau=use_damerau)

    scored_candidates: list[tuple[int, int, str]] = []
    word_len = len(word)

    for dict_word, freq in dictionary.items():
        if abs(len(dict_word) - word_len) > max_distance:
            continue
        if use_damerau:
            dist = damerau_levenshtein_distance(word, dict_word)
            distance: int | None = dist if dist <= max_distance else None
        else:
            distance = bounded_levenshtein_distance(word, dict_word, max_distance)
        if distance is not None:
            scored_candidates.append((distance, -int(freq), dict_word))

    scored_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return [candidate for _, _, candidate in scored_candidates]


def score_candidate(
    edit_distance: int,
    frequency: int,
    distance_weight: float = 2.0,
) -> float:
    """Compute a baseline composite candidate score combining edit distance and frequency.

    Higher scores are better. Uses ``log10(frequency + 1) - distance_weight * edit_distance``
    so closer edit distances are strongly preferred while corpus frequency breaks ties.
    """
    safe_freq = max(int(frequency), 0)
    return math.log10(safe_freq + 1.0) - (distance_weight * edit_distance)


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

    return sorted(
        candidates,
        key=lambda cand: (-int(frequencies.get(cand, 0)), cand),
    )


def rank_candidates_with_distance(
    word: str,
    candidates: list[str],
    frequencies: dict[str, int],
    distance_weight: float = 2.0,
    use_damerau: bool = False,
) -> list[str]:
    """Rank candidates using both edit distance and log-frequency composite score."""
    if not isinstance(word, str) or not word.strip():
        raise ValueError("word must be a non-empty string.")
    if not isinstance(candidates, list):
        raise TypeError("candidates must be a list of strings.")
    if not isinstance(frequencies, dict):
        raise TypeError("frequencies must be a dictionary.")

    def _sort_key(cand: str) -> tuple[float, int, str]:
        if use_damerau:
            dist = damerau_levenshtein_distance(word, cand)
        else:
            dist = bounded_levenshtein_distance(word, cand, max(len(word), len(cand))) or 0
        freq = int(frequencies.get(cand, 0))
        composite = score_candidate(dist, freq, distance_weight=distance_weight)
        return (-composite, dist, cand)

    return sorted(candidates, key=_sort_key)
