"""Baseline dictionary-based Amharic spell checker.

Detects out-of-vocabulary (OOV) words against a frequency dictionary and
suggests Top-1 and Top-3 corrections using edit distance, fast deletion-neighborhood
indexing, and corpus word frequency.

Note: OOV detection alone cannot detect valid-word substitutions (for example,
using a real Amharic word that does not fit the sentence context, or a valid
word with a homophone letter producing another valid word). That limitation
is addressed by the context-aware correction module in ``src/context/``.

Owner: Hara Dejene (Student ID: Ugr/30631/15)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.data.frequency_dictionary import load_frequency_dictionary
from src.data.tokenizer import tokenize
from src.spellchecker.candidate_generator import (
    CandidateIndex,
    build_candidate_index,
    generate_candidates,
    rank_candidates,
    score_candidate,
)
from src.spellchecker.edit_distance import (
    damerau_levenshtein_distance,
    levenshtein_distance,
)


class BaselineSpellChecker:
    """Dictionary-based baseline spell checker using edit distance and word frequency."""

    def __init__(
        self,
        dictionary: dict[str, int] | None = None,
        max_distance: int = 2,
        top_k: int = 3,
        use_damerau: bool = False,
        min_frequency: int = 1,
    ) -> None:
        """Initialize the baseline spell checker.

        Args:
            dictionary: Mapping of valid Amharic words to frequencies.
            max_distance: Maximum edit distance for candidate generation.
            top_k: Maximum number of suggestions to return per word.
            use_damerau: If True, treat adjacent transpositions as cost 1.
            min_frequency: Minimum corpus frequency required for a word to be
                considered part of the clean dictionary (default 1).
        """
        if max_distance < 0:
            raise ValueError("max_distance must be non-negative.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1.")

        self.max_distance = max_distance
        self.top_k = top_k
        self.use_damerau = use_damerau
        self.min_frequency = min_frequency
        self._index: CandidateIndex | None = None
        self._dictionary: dict[str, int] = {}
        self.dictionary = dictionary if dictionary is not None else {}

    @property
    def dictionary(self) -> dict[str, int]:
        """Return the active frequency dictionary."""
        return self._dictionary

    @dictionary.setter
    def dictionary(self, value: dict[str, int]) -> None:
        """Update the active dictionary and invalidate any cached index."""
        if not isinstance(value, dict):
            raise TypeError("dictionary must be a dictionary mapping words to frequencies.")
        if self.min_frequency > 1:
            self._dictionary = {
                word: int(freq)
                for word, freq in value.items()
                if int(freq) >= self.min_frequency
            }
        else:
            self._dictionary = dict(value)
        self._index = None

    @classmethod
    def from_json(
        cls,
        file_path: str | Path,
        max_distance: int = 2,
        top_k: int = 3,
        use_damerau: bool = False,
        min_frequency: int = 1,
    ) -> BaselineSpellChecker:
        """Construct a :class:`BaselineSpellChecker` from a JSON frequency dictionary."""
        dictionary = load_frequency_dictionary(str(file_path))
        return cls(
            dictionary=dictionary,
            max_distance=max_distance,
            top_k=top_k,
            use_damerau=use_damerau,
            min_frequency=min_frequency,
        )

    def build_index(self) -> CandidateIndex:
        """Eagerly build (or rebuild) the fast candidate lookup index."""
        self._index = build_candidate_index(self._dictionary)
        return self._index

    def _get_index(self) -> CandidateIndex:
        """Lazily build and return the cached :class:`CandidateIndex`."""
        if self._index is None:
            self._index = build_candidate_index(self._dictionary)
        return self._index

    def _edit_distance(self, word1: str, word2: str) -> int:
        """Compute edit distance according to ``self.use_damerau``."""
        if self.use_damerau:
            return damerau_levenshtein_distance(word1, word2)
        return levenshtein_distance(word1, word2)

    def is_known_word(self, word: str) -> bool:
        """Return True if ``word`` exists in the loaded frequency dictionary."""
        return word in self._dictionary

    def check_word(self, word: str) -> dict:
        """Check a single word and return structured spelling results."""
        if not isinstance(word, str) or not word.strip():
            raise ValueError("word must be a non-empty string.")

        if not self._dictionary:
            return {
                "original_word": word,
                "is_suspicious": False,
                "candidates": [],
                "candidate_scores": {},
                "top_1": None,
                "top_3": [],
                "status": "dictionary_unavailable",
            }

        if self.is_known_word(word):
            return {
                "original_word": word,
                "is_suspicious": False,
                "candidates": [],
                "candidate_scores": {},
                "top_1": None,
                "top_3": [],
                "status": "valid",
            }

        raw_candidates = generate_candidates(
            word,
            self._dictionary,
            max_distance=self.max_distance,
            use_damerau=self.use_damerau,
            index=self._get_index(),
        )
        # Keep closest edit distance first, breaking ties by descending frequency
        ranked = sorted(
            rank_candidates(raw_candidates, self._dictionary),
            key=lambda cand: (
                self._edit_distance(word, cand),
                -int(self._dictionary.get(cand, 0)),
                cand,
            ),
        )[: self.top_k]

        candidate_scores: dict[str, dict[str, int | float]] = {}
        for cand in ranked:
            dist = self._edit_distance(word, cand)
            freq = int(self._dictionary.get(cand, 0))
            candidate_scores[cand] = {
                "edit_distance": dist,
                "frequency": freq,
                "score": round(score_candidate(dist, freq), 6),
            }

        return {
            "original_word": word,
            "is_suspicious": True,
            "candidates": ranked,
            "candidate_scores": candidate_scores,
            "top_1": ranked[0] if ranked else None,
            "top_3": ranked[:3],
            "status": "oov",
        }

    def check_spelling(self, text: str) -> list[dict]:
        """Check all tokens in ``text`` and return per-token structured results.

        Args:
            text: Input Amharic sentence or paragraph.

        Returns:
            List of dictionaries containing ``original_word``,
            ``is_suspicious``, ``candidates``, ``candidate_scores``,
            ``top_1``, ``top_3``, ``status``, ``start``, and ``end``.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        tokens = tokenize(text)
        results: list[dict] = []
        cursor = 0

        for token in tokens:
            item = self.check_word(token)
            pos = text.find(token, cursor)
            if pos != -1:
                item["start"] = pos
                item["end"] = pos + len(token)
                cursor = item["end"]
            else:
                item["start"] = None
                item["end"] = None
            results.append(item)

        return results


def summarize_results(results: list[dict]) -> dict[str, int | float]:
    """Summarize detection counts from :meth:`BaselineSpellChecker.check_spelling`."""
    total = len(results)
    suspicious = sum(1 for item in results if item.get("is_suspicious"))
    valid = sum(1 for item in results if item.get("status") == "valid")
    oov_rate = round(suspicious / total, 6) if total > 0 else 0.0
    return {
        "total_words": total,
        "suspicious_words": suspicious,
        "valid_words": valid,
        "oov_rate": oov_rate,
    }


def check_spelling(
    text: str,
    dictionary: dict[str, int] | None = None,
    max_distance: int = 2,
    top_k: int = 3,
    use_damerau: bool = False,
) -> list[dict]:
    """Convenience function matching the shared baseline spell-checking contract.

    Args:
        text: Input Amharic text.
        dictionary: Optional frequency dictionary. If omitted or empty,
            results indicate ``status='dictionary_unavailable'``.
        max_distance: Maximum edit distance for candidate search.
        top_k: Maximum number of suggestions per suspicious word.
        use_damerau: If True, use Damerau-Levenshtein distance.

    Returns:
        List of structured per-word spelling check dictionaries.
    """
    checker = BaselineSpellChecker(
        dictionary=dictionary,
        max_distance=max_distance,
        top_k=top_k,
        use_damerau=use_damerau,
    )
    return checker.check_spelling(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark and test the Baseline Amharic Spell Checker."
    )
    parser.add_argument(
        "--dictionary",
        default="data/processed/frequency_dictionary.json",
        help="Path to the processed JSON frequency dictionary.",
    )
    parser.add_argument(
        "--text",
        default="አማረኛ ቋንቆ በጣም ቆንጆ ነው።",
        help="Amharic text to check.",
    )
    args = parser.parse_args()

    dict_path = Path(args.dictionary)
    if not dict_path.is_file():
        print(f"Dictionary not found at {dict_path}. Provide a valid JSON file to benchmark.")
    else:
        start_time = time.perf_counter()
        checker = BaselineSpellChecker.from_json(dict_path)
        checker.build_index()
        load_ms = (time.perf_counter() - start_time) * 1000

        query_start = time.perf_counter()
        checked = checker.check_spelling(args.text)
        query_ms = (time.perf_counter() - query_start) * 1000

        print(
            f"Loaded {len(checker.dictionary):,} words & built index in {load_ms:.1f} ms; "
            f"checked {len(checked)} tokens in {query_ms:.2f} ms."
        )
        for entry in checked:
            if entry["is_suspicious"]:
                print(f"  {entry['original_word']} -> Top-3: {entry['top_3']}")
