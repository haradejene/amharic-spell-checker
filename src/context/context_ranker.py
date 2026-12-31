"""Context-aware and homophone-aware candidate ranking for Amharic.

Uses a lazy deletion-neighborhood index, direct homophone-variant lookup,
bidirectional sentence n-gram context, word frequency, and confusion-weighted
edit distance to correct OOV words and detect valid-word homophone errors.

Owner: Keneni Asefa (Student ID: Ugr/30768/15)
"""

from __future__ import annotations

import math
from array import array

from src.context.language_model import (
    calculate_word_context_log_prob,
)
from src.context.weighted_edit_distance import weighted_edit_distance
from src.data.tokenizer import tokenize
from src.errors.homophone_rules import (
    build_homophone_lookup,
    generate_homophone_word_variants,
)

_DEFAULT_PREFIX_LENGTH = 7
_MAX_INDEX_DELETES = 2
_MAX_MULTI_HOMOPHONE_POSITIONS = 6


def _generate_deletes(word: str, max_deletes: int) -> set[str]:
    """Generate all unique strings obtained by deleting 0..``max_deletes`` chars."""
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


def rank_by_context(
    candidates: list[str],
    sentence: list[str],
    word_index: int,
    model: dict,
    confusion_rules: dict | None = None,
    dictionary: dict[str, int] | None = None,
    context_weight: float = 1.0,
    freq_weight: float = 0.0,
    edit_weight: float = 2.0,
    smoothing: float = 1.0,
    transposition_cost: float = 1.0,
) -> list[str]:
    """Rank correction candidates using left+right context, frequency, and edit cost.

    Score formula:
        ``context_weight * context_log_prob + freq_weight * log(freq + 1) - edit_weight * edit_distance``

    Args:
        candidates: Candidate words to rank.
        sentence: Tokenized sentence containing the target word.
        word_index: Zero-based index of the target word inside ``sentence``.
        model: Trained n-gram language model dictionary.
        confusion_rules: Optional homophone confusion rules for weighted edit distance.
        dictionary: Optional frequency dictionary used when ``freq_weight != 0``.
        context_weight: Weight applied to bidirectional context log-probability.
        freq_weight: Weight applied to ``log(frequency + 1)``.
        edit_weight: Penalty weight applied to weighted edit distance.
        smoothing: Smoothing parameter passed to the language model.
        transposition_cost: Cost of adjacent character transpositions.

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

    target_word = sentence[word_index]
    has_model = bool(model and "n" in model)
    freq_map = dictionary or {}

    def score_candidate(candidate: str) -> tuple[float, float, str]:
        if has_model and context_weight != 0.0:
            ctx_log_prob = calculate_word_context_log_prob(
                sentence,
                word_index,
                candidate,
                model,
                smoothing=smoothing,
            )
        else:
            ctx_log_prob = 0.0
        freq = max(int(freq_map.get(candidate, 0)), 0)
        freq_term = math.log(freq + 1.0) if freq_weight != 0.0 else 0.0
        edit_dist = weighted_edit_distance(
            target_word,
            candidate,
            confusion_rules,
            transposition_cost=transposition_cost,
        )
        combined_score = (
            (context_weight * ctx_log_prob)
            + (freq_weight * freq_term)
            - (edit_weight * edit_dist)
        )
        return (-combined_score, edit_dist, candidate)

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
        context_weight: float = 0.1,
        freq_weight: float = 0.5,
        edit_weight: float = 6.0,
        min_candidate_frequency: int = 2,
        real_word_threshold: float = 0.5,
        real_word_min_freq_ratio: float = 1.5,
        accepted_min_freq: int = 100,
        accepted_max_ratio: float = 20.0,
        smoothing: float = 5.0,
        transposition_cost: float = 1.0,
    ) -> None:
        """Initialize the context-aware ranker.

        The deletion-neighborhood candidate index is built lazily on the first
        OOV word so instantiating ``ContextRanker`` (e.g., during baseline runs
        in ``src/integration.py``) incurs minimal startup cost.

        Args:
            dictionary: Frequency dictionary of valid Amharic words.
            language_model: Trained n-gram language model dictionary.
            confusion_rules: Loaded homophone confusion rules.
            max_distance: Maximum weighted edit distance threshold.
            top_k: Maximum number of suggestions to return per word.
            context_weight: Weight on bidirectional context log-probability.
            freq_weight: Weight on ``log(frequency + 1)``.
            edit_weight: Penalty weight on weighted edit distance.
            min_candidate_frequency: Minimum dictionary count for suggested candidates.
            real_word_threshold: Minimum score gain over the original word required
                to flag a known word as ``status="real_word"``.
            real_word_min_freq_ratio: Minimum ``candidate_freq / token_freq`` ratio
                required to flag a known word as ``status="real_word"``.
            accepted_min_freq: When both spellings appear at least this many times
                and their ratio is within ``accepted_max_ratio``, treat them as
                accepted variants and do not flag either.
            accepted_max_ratio: Maximum ``high_freq / low_freq`` ratio for a pair
                of common spellings to be treated as accepted variants.
            smoothing: Language model smoothing strength.
            transposition_cost: Adjacent character transposition edit cost.
        """
        self.dictionary: dict[str, int] = dictionary if dictionary is not None else {}
        self.language_model: dict = language_model if language_model is not None else {}
        self.confusion_rules: dict = confusion_rules if confusion_rules is not None else {}
        self.max_distance = max_distance
        self.top_k = top_k
        self.context_weight = context_weight
        self.freq_weight = freq_weight
        self.edit_weight = edit_weight
        self.min_candidate_frequency = min_candidate_frequency
        self.real_word_threshold = real_word_threshold
        self.real_word_min_freq_ratio = real_word_min_freq_ratio
        self.accepted_min_freq = accepted_min_freq
        self.accepted_max_ratio = accepted_max_ratio
        self.smoothing = smoothing
        self.transposition_cost = transposition_cost

        self._homophone_lookup: dict[str, list[str]] = (
            build_homophone_lookup(self.confusion_rules) if self.confusion_rules else {}
        )
        self._prefix_length = _DEFAULT_PREFIX_LENGTH
        self._max_deletes = min(max(math.ceil(max_distance), 0), _MAX_INDEX_DELETES)
        self._index_built = False
        self._indexed_words: list[str] = []
        self._delete_index: dict[str, array] = {}

    def _has_language_model(self) -> bool:
        return bool(self.language_model and "n" in self.language_model)

    def _ensure_index(self) -> None:
        """Lazily build the prefix deletion-neighborhood index on first OOV lookup."""
        if self._index_built:
            return

        indexed_words: list[str] = []
        delete_index: dict[str, array] = {}
        prefix_length = self._prefix_length
        max_deletes = self._max_deletes
        min_freq = self.min_candidate_frequency

        for word, freq in self.dictionary.items():
            if int(freq) < min_freq:
                continue
            word_id = len(indexed_words)
            indexed_words.append(word)
            prefix = word[:prefix_length]
            for key in _generate_deletes(prefix, max_deletes):
                bucket = delete_index.get(key)
                if bucket is None:
                    delete_index[key] = array("I", [word_id])
                else:
                    bucket.append(word_id)

        self._indexed_words = indexed_words
        self._delete_index = delete_index
        self._index_built = True

    def _score_candidate(
        self,
        token: str,
        candidate: str,
        tokens: list[str],
        word_index: int,
    ) -> tuple[float, float, float, int]:
        """Return ``(combined_score, ctx_log_prob, edit_dist, freq)``."""
        if self._has_language_model() and self.context_weight != 0.0:
            ctx_log_prob = calculate_word_context_log_prob(
                tokens,
                word_index,
                candidate,
                self.language_model,
                smoothing=self.smoothing,
            )
        else:
            ctx_log_prob = 0.0

        freq = max(int(self.dictionary.get(candidate, 0)), 0)
        freq_term = math.log(freq + 1.0) if self.freq_weight != 0.0 else 0.0
        edit_dist = weighted_edit_distance(
            token,
            candidate,
            self.confusion_rules,
            transposition_cost=self.transposition_cost,
        )
        score = (
            (self.context_weight * ctx_log_prob)
            + (self.freq_weight * freq_term)
            - (self.edit_weight * edit_dist)
        )
        return score, ctx_log_prob, edit_dist, freq

    def _get_homophone_candidates(self, word: str, max_substitutions: int = 1) -> list[str]:
        """Return dictionary homophone variants meeting ``min_candidate_frequency``."""
        if not self._homophone_lookup:
            return []
        variants = generate_homophone_word_variants(
            word,
            lookup=self._homophone_lookup,
            max_substitutions=max_substitutions,
        )
        min_freq = self.min_candidate_frequency
        return [
            variant
            for variant in variants
            if variant in self.dictionary and int(self.dictionary[variant]) >= min_freq
        ]

    def _is_accepted_variant_pair(self, freq_a: int, freq_b: int) -> bool:
        """Return True if both spellings are common enough to accept either form."""
        low_freq = min(freq_a, freq_b)
        high_freq = max(freq_a, freq_b)
        if low_freq <= 0 or low_freq < self.accepted_min_freq:
            return False
        return (high_freq / low_freq) <= self.accepted_max_ratio

    def _retrieve_oov_candidates(self, token: str) -> list[tuple[str, float]]:
        """Retrieve candidate corrections within ``max_distance`` using the lazy index."""
        self._ensure_index()

        seen: set[str] = set()
        candidates: list[tuple[str, float]] = []
        token_len = len(token)
        # Insertion/deletion cost 1.0, so length difference bounds weighted distance.
        max_len_diff = math.floor(self.max_distance)

        # 1. Direct homophone lookup catches homophone swaps (including multi-letter
        #    homophone confusions) without collapsing letters in the dictionary.
        homophone_positions = sum(1 for ch in token if self._homophone_lookup.get(ch))
        max_sub = (
            2
            if 2 <= homophone_positions <= _MAX_MULTI_HOMOPHONE_POSITIONS
            and self.max_distance >= 0.4
            else 1
        )
        for variant in self._get_homophone_candidates(token, max_substitutions=max_sub):
            if variant in seen:
                continue
            seen.add(variant)
            dist = weighted_edit_distance(
                token,
                variant,
                self.confusion_rules,
                transposition_cost=self.transposition_cost,
            )
            if dist <= self.max_distance:
                candidates.append((variant, dist))

        # 2. Prefix deletion-neighborhood lookup for general typos up to distance 2.
        prefix = token[: self._prefix_length]
        delete_index = self._delete_index
        indexed_words = self._indexed_words
        for key in _generate_deletes(prefix, self._max_deletes):
            bucket = delete_index.get(key)
            if bucket is None:
                continue
            for word_id in bucket:
                word = indexed_words[word_id]
                if word in seen or abs(len(word) - token_len) > max_len_diff:
                    continue
                seen.add(word)
                dist = weighted_edit_distance(
                    token,
                    word,
                    self.confusion_rules,
                    transposition_cost=self.transposition_cost,
                )
                if dist <= self.max_distance:
                    candidates.append((word, dist))

        return candidates

    def _check_real_word(self, token: str, tokens: list[str], word_index: int) -> dict:
        """Check a known word for likely valid-word homophone errors."""
        valid_result = {
            "original_word": token,
            "is_suspicious": False,
            "candidates": [],
            "candidate_scores": {},
            "top_1": None,
            "top_3": [],
            "status": "valid",
        }

        if (
            not self._has_language_model()
            or len(token) <= 1
            or not self._homophone_lookup
        ):
            return valid_result

        token_freq = int(self.dictionary.get(token, 0))
        variants = self._get_homophone_candidates(token, max_substitutions=1)
        if not variants:
            return valid_result

        filtered_variants = [
            variant
            for variant in variants
            if not self._is_accepted_variant_pair(token_freq, int(self.dictionary[variant]))
        ]
        if not filtered_variants:
            return valid_result

        token_score, _, _, _ = self._score_candidate(token, token, tokens, word_index)
        scored: list[tuple[float, float, float, int, str]] = []
        for variant in filtered_variants:
            score, ctx_log_prob, edit_dist, freq = self._score_candidate(
                token, variant, tokens, word_index
            )
            scored.append((score, ctx_log_prob, edit_dist, freq, variant))

        scored.sort(key=lambda item: (-item[0], item[2], -item[3], item[4]))
        best_score, _, _, best_freq, _ = scored[0]
        gain = best_score - token_score
        freq_ratio = best_freq / max(token_freq, 1)

        if gain < self.real_word_threshold or freq_ratio < self.real_word_min_freq_ratio:
            return valid_result

        top_entries = scored[: self.top_k]
        ranked = [entry[4] for entry in top_entries]
        candidate_scores = {
            cand: {
                "weighted_edit_distance": edit_dist,
                "frequency": freq,
                "context_log_prob": round(ctx_log_prob, 6),
                "score": round(score, 6),
            }
            for score, ctx_log_prob, edit_dist, freq, cand in top_entries
        }
        return {
            "original_word": token,
            "is_suspicious": True,
            "candidates": ranked,
            "candidate_scores": candidate_scores,
            "top_1": ranked[0] if ranked else None,
            "top_3": ranked[:3],
            "status": "real_word",
        }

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
            if token in self.dictionary:
                results.append(self._check_real_word(token, tokens, idx))
                continue

            raw_candidates = self._retrieve_oov_candidates(token)
            scored: list[tuple[float, float, float, int, str]] = []
            for cand, edit_dist in raw_candidates:
                if self._has_language_model() and self.context_weight != 0.0:
                    ctx_log_prob = calculate_word_context_log_prob(
                        tokens,
                        idx,
                        cand,
                        self.language_model,
                        smoothing=self.smoothing,
                    )
                else:
                    ctx_log_prob = 0.0
                freq = max(int(self.dictionary.get(cand, 0)), 0)
                freq_term = math.log(freq + 1.0) if self.freq_weight != 0.0 else 0.0
                score = (
                    (self.context_weight * ctx_log_prob)
                    + (self.freq_weight * freq_term)
                    - (self.edit_weight * edit_dist)
                )
                scored.append((score, ctx_log_prob, edit_dist, freq, cand))

            scored.sort(key=lambda item: (-item[0], item[2], -item[3], item[4]))
            top_entries = scored[: self.top_k]
            ranked = [entry[4] for entry in top_entries]
            candidate_scores = {
                cand: {
                    "weighted_edit_distance": edit_dist,
                    "frequency": freq,
                    "context_log_prob": round(ctx_log_prob, 6),
                    "score": round(score, 6),
                }
                for score, ctx_log_prob, edit_dist, freq, cand in top_entries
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
