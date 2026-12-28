"""Central integration layer connecting the UI and evaluation to spell-checking engines.

Keeps the Streamlit application independent of internal baseline and context-aware
algorithm details while providing a unified interface to switch between methods.

Owner: Ekram Abdu (Student ID: UGR/30448/15)
"""

from __future__ import annotations

from pathlib import Path

from src.context.context_ranker import ContextRanker
from src.data.frequency_dictionary import load_frequency_dictionary
from src.errors.homophone_rules import load_homophone_rules
from src.spellchecker.spell_checker import BaselineSpellChecker

SUPPORTED_METHODS = ("baseline", "improved")

DEFAULT_DICTIONARY_PATH = Path("data/processed/frequency_dictionary.json")
DEFAULT_HOMOPHONE_RULES_PATH = Path("data/homophones/homophone_pairs.json")


class SpellCheckerService:
    """Unified service facade for Baseline and Improved Amharic spell checking."""

    def __init__(
        self,
        dictionary: dict[str, int] | None = None,
        language_model: dict | None = None,
        confusion_rules: dict | None = None,
        dictionary_path: str | Path = DEFAULT_DICTIONARY_PATH,
        homophone_rules_path: str | Path = DEFAULT_HOMOPHONE_RULES_PATH,
    ) -> None:
        """Initialize the integration service with optional preloaded resources."""
        if dictionary is not None:
            self.dictionary = dictionary
        elif Path(dictionary_path).is_file():
            self.dictionary = load_frequency_dictionary(str(dictionary_path))
        else:
            self.dictionary = {}

        if confusion_rules is not None:
            self.confusion_rules = confusion_rules
        elif Path(homophone_rules_path).is_file():
            self.confusion_rules = load_homophone_rules(str(homophone_rules_path))
        else:
            self.confusion_rules = {}

        # TODO: Load trained n-gram language model artifact from data/processed/ once available.
        self.language_model = language_model or {}

        self._baseline = BaselineSpellChecker(dictionary=self.dictionary)
        self._improved = ContextRanker(
            dictionary=self.dictionary,
            language_model=self.language_model,
            confusion_rules=self.confusion_rules,
        )

    @property
    def is_dictionary_loaded(self) -> bool:
        """Return True if a non-empty frequency dictionary is available."""
        return bool(self.dictionary)

    def check_text(self, text: str, method: str = "baseline") -> dict:
        """Analyze Amharic text using the selected correction method.

        Args:
            text: Input Amharic sentence or paragraph.
            method: Correction method, either ``'baseline'`` or ``'improved'``.

        Returns:
            Dictionary containing:
            - ``method``: normalized method name
            - ``dictionary_loaded``: bool indicating whether a dictionary is loaded
            - ``results``: list of per-token structured check dictionaries
            - ``suspicious_words``: subset of ``results`` flagged as suspicious

        Raises:
            TypeError: If ``text`` is not a string.
            ValueError: If ``method`` is not ``'baseline'`` or ``'improved'``.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not isinstance(method, str):
            raise TypeError("method must be a string.")

        normalized_method = method.strip().lower()
        if normalized_method not in SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported method '{method}'. Choose one of {SUPPORTED_METHODS}."
            )

        checker = self._baseline if normalized_method == "baseline" else self._improved
        token_results = checker.check_spelling(text)
        suspicious = [item for item in token_results if item.get("is_suspicious")]

        return {
            "method": normalized_method,
            "dictionary_loaded": self.is_dictionary_loaded,
            "results": token_results,
            "suspicious_words": suspicious,
        }


def run_spell_check(
    text: str,
    method: str = "baseline",
    dictionary: dict[str, int] | None = None,
    language_model: dict | None = None,
    confusion_rules: dict | None = None,
) -> dict:
    """Stateless convenience wrapper for running the unified spell checker."""
    service = SpellCheckerService(
        dictionary=dictionary,
        language_model=language_model,
        confusion_rules=confusion_rules,
    )
    return service.check_text(text=text, method=method)
