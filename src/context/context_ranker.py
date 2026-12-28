"""Context-aware and homophone-aware candidate ranking for Amharic.

Uses sentence-level n-gram context and confusion-weighted edit distance to
rank correction candidates and help detect valid-word homophone errors.

Owner: Keneni Asefa (Student ID: Ugr/30768/15)
"""

from __future__ import annotations

import math

from src.context.language_model import calculate_ngram_probability
from src.context.weighted_edit_distance import weighted_edit_distance
from src.data.tokenizer import tokenize


def rank_by_context(
    candidates: list[str],
    sentence: list[str],
    word_index: int,
    model: dict,
    confusion_rules: dict | None = None,
) -> list[str]:
    """Rank correction candidates using preceding sentence context and edit cost.

    Args:
        candidates: Candidate words to rank.
        sentence: Tokenized sentence containing the target word.
        word_index: Zero-based index of the target word inside ``sentence``.
        model: Trained n-gram language model dictionary.
        confusion_rules: Optional homophone confusion rules for tie-breaking
            and weighted edit distance scoring.

    Returns:
        Candidates ordered from highest contextual score to lowest.

    Raises:
        TypeError: If ``candidates`` or ``sentence`` are not lists.
        IndexError: If ``word_index`` is out of bounds for ``sentence``.
    """
    if not isinstance(candidates, list) or not isinstance(sentence, list):
        raise TypeError("candidates and sentence must be lists of strings.")
    if not candidates:
        return []
    if word_index < 0 or word_index >= len(sentence):
        raise IndexError("word_index is out of bounds for sentence.")

    n = max(int(model.get("n", 2)), 1)
    context_len = max(n - 1, 0)
    start = max(0, word_index - context_len)
    preceding_context = sentence[start:word_index]
    target_word = sentence[word_index]

    def score_candidate(candidate: str) -> tuple[float, float, str]:
        prob = calculate_ngram_probability(preceding_context, candidate, model)
        log_prob = math.log(max(prob, 1e-12))
        edit_penalty = weighted_edit_distance(target_word, candidate, confusion_rules)
        # TODO: Tune the trade-off weight between log_prob, right-hand context,
        # and weighted_edit_distance on the development validation split.
        combined_score = log_prob - (2.0 * edit_penalty)
        return (-combined_score, edit_penalty, candidate)

    return sorted(candidates, key=score_candidate)


class ContextRanker:
    """Improved context-aware and homophone-aware Amharic spell checker."""

    def __init__(
        self,
        dictionary: dict[str, int] | None = None,
        language_model: dict | None = None,
        confusion_rules: dict | None = None,
        max_distance: float = 2.0,
        top_k: int = 3,
    ) -> None:
        """Initialize the context-aware ranker.

        Args:
            dictionary: Frequency dictionary of valid Amharic words.
            language_model: Trained n-gram language model dictionary.
            confusion_rules: Loaded homophone confusion rules.
            max_distance: Maximum weighted edit distance threshold.
            top_k: Maximum number of suggestions to return per word.
        """
        self.dictionary: dict[str, int] = dictionary if dictionary is not None else {}
        self.language_model: dict = language_model if language_model is not None else {}
        self.confusion_rules: dict = confusion_rules if confusion_rules is not None else {}
        self.max_distance = max_distance
        self.top_k = top_k

    def check_spelling(self, text: str) -> list[dict]:
        """Check spelling in context for an Amharic input string.

        Returns structured per-word results compatible with the baseline checker.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        tokens = tokenize(text)
        if not self.dictionary:
            return [
                {
                    "original_word": token,
                    "is_suspicious": False,
                    "candidates": [],
                    "candidate_scores": {},
                    "top_1": None,
                    "top_3": [],
                    "status": "dictionary_unavailable",
                }
                for token in tokens
            ]

        results: list[dict] = []
        for idx, token in enumerate(tokens):
            is_known = token in self.dictionary
            # TODO: Implement real-word (valid-word) homophone error detection:
            # even when `is_known` is True, generate homophone variants in `self.dictionary`
            # and flag `token` if a homophone variant has substantially higher context probability.
            if is_known:
                results.append(
                    {
                        "original_word": token,
                        "is_suspicious": False,
                        "candidates": [],
                        "candidate_scores": {},
                        "top_1": None,
                        "top_3": [],
                        "status": "valid",
                    }
                )
                continue

            raw_candidates = [
                dict_word
                for dict_word in self.dictionary
                if weighted_edit_distance(token, dict_word, self.confusion_rules) <= self.max_distance
            ]

            if self.language_model and "n" in self.language_model:
                ranked = rank_by_context(
                    raw_candidates,
                    tokens,
                    idx,
                    self.language_model,
                    self.confusion_rules,
                )[: self.top_k]
            else:
                ranked = sorted(
                    raw_candidates,
                    key=lambda cand: (
                        weighted_edit_distance(token, cand, self.confusion_rules),
                        -int(self.dictionary.get(cand, 0)),
                        cand,
                    ),
                )[: self.top_k]

            candidate_scores = {
                cand: {
                    "weighted_edit_distance": weighted_edit_distance(
                        token, cand, self.confusion_rules
                    ),
                    "frequency": int(self.dictionary.get(cand, 0)),
                }
                for cand in ranked
            }

            results.append(
                {
                    "original_word": token,
                    "is_suspicious": True,
                    "candidates": ranked,
                    "candidate_scores": candidate_scores,
                    "top_1": ranked[0] if ranked else None,
                    "top_3": ranked[:3],
                    "status": "oov",
                }
            )

        return results
