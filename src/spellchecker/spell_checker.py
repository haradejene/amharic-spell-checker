"""Baseline dictionary-based Amharic spell checker.

Detects out-of-vocabulary (OOV) words against a frequency dictionary and
suggests Top-1 and Top-3 corrections using edit distance and word frequency.

Note: OOV detection alone cannot detect valid-word substitutions (for example,
using a real Amharic word that does not fit the sentence context, or a valid
word with a homophone letter producing another valid word). That limitation
is addressed by the context-aware correction module in ``src/context/``.

Owner: Hara Dejene (Student ID: Ugr/30631/15)
"""

from __future__ import annotations

from src.data.tokenizer import tokenize
from src.spellchecker.candidate_generator import generate_candidates, rank_candidates
from src.spellchecker.edit_distance import levenshtein_distance


class BaselineSpellChecker:
    """Dictionary-based baseline spell checker using Levenshtein distance."""

    def __init__(
        self,
        dictionary: dict[str, int] | None = None,
        max_distance: int = 2,
        top_k: int = 3,
    ) -> None:
        """Initialize the baseline spell checker.

        Args:
            dictionary: Mapping of valid Amharic words to frequencies.
            max_distance: Maximum Levenshtein distance for candidate generation.
            top_k: Maximum number of suggestions to return per word.
        """
        self.dictionary: dict[str, int] = dictionary if dictionary is not None else {}
        self.max_distance = max_distance
        self.top_k = top_k

    def is_known_word(self, word: str) -> bool:
        """Return True if ``word`` exists in the loaded frequency dictionary."""
        return word in self.dictionary

    def check_word(self, word: str) -> dict:
        """Check a single word and return structured spelling results."""
        if not isinstance(word, str) or not word.strip():
            raise ValueError("word must be a non-empty string.")

        if not self.dictionary:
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
            self.dictionary,
            max_distance=self.max_distance,
        )
        # Keep closest edit distance first, breaking ties by frequency
        ranked = sorted(
            rank_candidates(raw_candidates, self.dictionary),
            key=lambda cand: (
                levenshtein_distance(word, cand),
                -int(self.dictionary.get(cand, 0)),
                cand,
            ),
        )[: self.top_k]

        candidate_scores = {
            cand: {
                "edit_distance": levenshtein_distance(word, cand),
                "frequency": int(self.dictionary.get(cand, 0)),
            }
            for cand in ranked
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
            ``top_1``, ``top_3``, and ``status``.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        tokens = tokenize(text)
        # TODO: Preserve character offsets/positions if UI highlighting is added later.
        return [self.check_word(token) for token in tokens]


def check_spelling(
    text: str,
    dictionary: dict[str, int] | None = None,
    max_distance: int = 2,
    top_k: int = 3,
) -> list[dict]:
    """Convenience function matching the shared baseline spell-checking contract.

    Args:
        text: Input Amharic text.
        dictionary: Optional frequency dictionary. If omitted or empty,
            results indicate ``status='dictionary_unavailable'``.
        max_distance: Maximum Levenshtein distance for candidate search.
        top_k: Maximum number of suggestions per suspicious word.

    Returns:
        List of structured per-word spelling check dictionaries.
    """
    checker = BaselineSpellChecker(
        dictionary=dictionary,
        max_distance=max_distance,
        top_k=top_k,
    )
    return checker.check_spelling(text)
