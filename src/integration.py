"""Central integration layer connecting the UI and evaluation to spell-checking engines.

Keeps the Streamlit application independent of internal baseline and context-aware
algorithm details while providing a unified interface to switch between methods.

Owner: Ekram Abdu (Student ID: UGR/30448/15)
"""

from __future__ import annotations

import json
from pathlib import Path

from src.context.context_ranker import ContextRanker
from src.data.frequency_dictionary import load_frequency_dictionary
from src.errors.homophone_rules import load_homophone_rules
from src.spellchecker.spell_checker import BaselineSpellChecker

SUPPORTED_METHODS = ("baseline", "improved")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DICTIONARY_PATH = PROJECT_ROOT / "data" / "processed" / "frequency_dictionary.json"
DEFAULT_HOMOPHONE_RULES_PATH = PROJECT_ROOT / "data" / "homophones" / "homophone_pairs.json"
DEFAULT_LANGUAGE_MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "language_model.json"

# Small, clearly labeled in-memory sample for testing the UI workflow before the
# 30,000-word processed dictionary is generated. Never loaded automatically.
DEMO_DICTIONARY: dict[str, int] = {
    "አማርኛ": 450,
    "ቋንቋ": 380,
    "ኢትዮጵያ": 360,
    "ሰላም": 340,
    "ትምህርት": 310,
    "ቤት": 290,
    "ነው": 520,
    "ናቸው": 260,
    "በጣም": 270,
    "ቆንጆ": 190,
    "የሥራ": 170,
    "ሕግ": 160,
    "ሀገር": 280,
    "ሰው": 300,
    "ልጅ": 240,
    "መጽሐፍ": 210,
    "ውሀ": 180,
    "ጸሐይ": 150,
    "አበባ": 140,
    "ጊዜ": 320,
    "ቀን": 250,
    "ፍቅር": 220,
    "ጤና": 175,
    "ምግብ": 165,
    "ሥራ": 275,
    "ተማሪ": 230,
    "መምህር": 185,
}

DEMO_CORPUS_SENTENCES: list[str] = [
    "አማርኛ ቋንቋ በጣም ቆንጆ ነው",
    "አማርኛ ቋንቋ የኢትዮጵያ የሥራ ቋንቋ ነው",
    "ሰላም ለኢትዮጵያ ሀገር ነው",
    "ተማሪ መጽሐፍ በትምህርት ቤት ያነባል",
    "መምህር ትምህርት በጣም ቆንጆ ነው",
    "ጸሐይ ቀን ላይ ቆንጆ ነው",
]

SAMPLE_INPUTS: dict[str, str] = {
    "OOV typo (አማረኛ / ቋንቆ)": "አማረኛ ቋንቆ በጣም ቆንጆ ነው።",
    "Homophone error (ሠላም / ሐገር)": "ሠላም ለኢትዮጵያ ሐገር ነው።",
    "Mixed errors (ተማሪ / መጽሀፍ / ትምህር)": "ተማሪ መጽሀፍ በትምህር ቤት ነው።",
}


def load_language_model(file_path: str | Path) -> dict:
    """Load a JSON-serialized n-gram language model artifact.

    Converts stringified n-gram and context keys (tab- or space-separated)
    back into tuple keys expected by ``src.context.language_model``.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Language model file not found: {file_path}")

    with path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    if not isinstance(raw, dict) or "n" not in raw:
        raise ValueError("Language model JSON must be an object containing an 'n' key.")

    def _decode_counts(mapping: dict | None) -> dict[tuple[str, ...], int]:
        decoded: dict[tuple[str, ...], int] = {}
        if not isinstance(mapping, dict):
            return decoded
        for key, value in mapping.items():
            if isinstance(key, str):
                parts = key.split("\t") if "\t" in key else key.split(" ")
                decoded[tuple(parts)] = int(value)
        return decoded

    vocab_raw = raw.get("vocab", [])
    vocab = set(vocab_raw) if isinstance(vocab_raw, list) else set()

    return {
        "n": int(raw["n"]),
        "ngram_counts": _decode_counts(raw.get("ngram_counts")),
        "context_counts": _decode_counts(raw.get("context_counts")),
        "vocab": vocab,
        "vocab_size": max(int(raw.get("vocab_size", len(vocab) or 1)), 1),
        "total_tokens": int(raw.get("total_tokens", 0)),
    }


class SpellCheckerService:
    """Unified service facade for Baseline and Improved Amharic spell checking."""

    def __init__(
        self,
        dictionary: dict[str, int] | None = None,
        language_model: dict | None = None,
        confusion_rules: dict | None = None,
        dictionary_path: str | Path = DEFAULT_DICTIONARY_PATH,
        homophone_rules_path: str | Path = DEFAULT_HOMOPHONE_RULES_PATH,
        language_model_path: str | Path = DEFAULT_LANGUAGE_MODEL_PATH,
        max_distance: int = 2,
        top_k: int = 3,
    ) -> None:
        """Initialize the integration service with optional preloaded resources."""
        self.dictionary_path = Path(dictionary_path)
        self.homophone_rules_path = Path(homophone_rules_path)
        self.language_model_path = Path(language_model_path)

        if dictionary is not None:
            self.dictionary = dictionary
        elif self.dictionary_path.is_file():
            self.dictionary = load_frequency_dictionary(str(self.dictionary_path))
        else:
            self.dictionary = {}

        if confusion_rules is not None:
            self.confusion_rules = confusion_rules
        elif self.homophone_rules_path.is_file():
            self.confusion_rules = load_homophone_rules(str(self.homophone_rules_path))
        else:
            self.confusion_rules = {}

        if language_model is not None:
            self.language_model = language_model
        elif self.language_model_path.is_file():
            self.language_model = load_language_model(self.language_model_path)
        else:
            self.language_model = {}

        self.max_distance = max_distance
        self.top_k = top_k

        self._baseline = BaselineSpellChecker(
            dictionary=self.dictionary,
            max_distance=max_distance,
            top_k=top_k,
        )
        self._improved = ContextRanker(
            dictionary=self.dictionary,
            language_model=self.language_model,
            confusion_rules=self.confusion_rules,
            max_distance=float(max_distance),
            top_k=top_k,
        )

    @property
    def is_dictionary_loaded(self) -> bool:
        """Return True if a non-empty frequency dictionary is available."""
        return bool(self.dictionary)

    @property
    def is_language_model_loaded(self) -> bool:
        """Return True if a trained n-gram language model is available."""
        return bool(self.language_model and "n" in self.language_model)

    @property
    def is_homophone_rules_loaded(self) -> bool:
        """Return True if homophone confusion rules are available."""
        return bool(self.confusion_rules)

    def get_system_status(self) -> dict:
        """Return readiness metadata for all integrated resources."""
        homophone_groups = self.confusion_rules.get("homophone_groups", {})
        return {
            "dictionary_loaded": self.is_dictionary_loaded,
            "dictionary_size": len(self.dictionary),
            "language_model_loaded": self.is_language_model_loaded,
            "language_model_order": self.language_model.get("n")
            if self.is_language_model_loaded
            else None,
            "homophone_rules_loaded": self.is_homophone_rules_loaded,
            "homophone_group_count": len(homophone_groups)
            if isinstance(homophone_groups, (dict, list))
            else 0,
            "dictionary_path": str(self.dictionary_path),
            "homophone_rules_path": str(self.homophone_rules_path),
            "language_model_path": str(self.language_model_path),
        }

    def check_text(self, text: str, method: str = "baseline") -> dict:
        """Analyze Amharic text using the selected correction method.

        Args:
            text: Input Amharic sentence or paragraph.
            method: Correction method, either ``'baseline'`` or ``'improved'``.

        Returns:
            Dictionary containing:
            - ``method``: normalized method name
            - ``dictionary_loaded``: bool indicating whether a dictionary is loaded
            - ``language_model_loaded``: bool indicating whether an n-gram model is loaded
            - ``total_words``: total number of tokenized words analyzed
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
            "language_model_loaded": self.is_language_model_loaded,
            "total_words": len(token_results),
            "results": token_results,
            "suspicious_words": suspicious,
        }

    def compare_methods(self, text: str) -> dict:
        """Run both Baseline and Improved methods and highlight differences."""
        baseline_response = self.check_text(text, method="baseline")
        improved_response = self.check_text(text, method="improved")

        differences: list[dict] = []
        for b_item, i_item in zip(
            baseline_response["results"],
            improved_response["results"],
            strict=False,
        ):
            if (
                b_item.get("is_suspicious") != i_item.get("is_suspicious")
                or b_item.get("top_1") != i_item.get("top_1")
                or b_item.get("top_3") != i_item.get("top_3")
            ):
                differences.append(
                    {
                        "word": b_item.get("original_word"),
                        "baseline_top_1": b_item.get("top_1"),
                        "improved_top_1": i_item.get("top_1"),
                        "baseline_top_3": b_item.get("top_3", []),
                        "improved_top_3": i_item.get("top_3", []),
                    }
                )

        return {
            "baseline": baseline_response,
            "improved": improved_response,
            "differences": differences,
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
