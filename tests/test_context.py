"""Unit tests for context-aware correction, homophones, and integration.

Owner: Keneni Asefa (Student ID: Ugr/30768/15)
"""

from __future__ import annotations

from pathlib import Path

from src.context.context_ranker import ContextRanker, rank_by_context
from src.context.language_model import calculate_ngram_probability, train_language_model
from src.context.weighted_edit_distance import weighted_edit_distance
from src.errors.error_generator import generate_error_dataset, generate_synthetic_error
from src.errors.homophone_rules import get_homophone_variants, load_homophone_rules
from src.integration import SpellCheckerService


def test_load_homophone_rules_and_variants() -> None:
    rules_path = Path("data/homophones/homophone_pairs.json")
    rules = load_homophone_rules(str(rules_path))
    assert "homophone_groups" in rules
    variants = get_homophone_variants("ሰ", rules)
    assert "ሠ" in variants


def test_weighted_edit_distance_prefers_homophone_confusion() -> None:
    rules = load_homophone_rules("data/homophones/homophone_pairs.json")
    homophone_dist = weighted_edit_distance("ሰላም", "ሠላም", rules)
    non_homophone_dist = weighted_edit_distance("ሰላም", "በላም", rules)
    assert homophone_dist < non_homophone_dist
    assert homophone_dist < 1.0


def test_language_model_and_context_ranking() -> None:
    corpus = [
        "አማርኛ ቋንቋ በጣም ቆንጆ ነው",
        "አማርኛ ቋንቋ የኢትዮጵያ የሥራ ቋንቋ ነው",
        "የትምህርት ቤት ሕግ",
    ]
    model = train_language_model(corpus, n=2)
    prob_likely = calculate_ngram_probability(["አማርኛ"], "ቋንቋ", model)
    prob_unlikely = calculate_ngram_probability(["አማርኛ"], "ቤት", model)
    assert prob_likely > prob_unlikely

    sentence = ["አማርኛ", "ቋንቆ", "ነው"]
    ranked = rank_by_context(["ቤት", "ቋንቋ"], sentence, word_index=1, model=model)
    assert ranked[0] == "ቋንቋ"


def test_synthetic_error_generation() -> None:
    rules = load_homophone_rules("data/homophones/homophone_pairs.json")
    corrupted = generate_synthetic_error("ሰላም", error_type="homophone", homophone_rules=rules)
    assert corrupted != "ሰላም"
    assert len(corrupted) == len("ሰላም")

    records = generate_error_dataset(["አማርኛ", "ትምህርት"], samples_per_word=2, split="train")
    assert len(records) == 4
    assert {"correct_word", "incorrect_word", "error_type", "source", "split"} <= set(
        records[0].keys()
    )


def test_integration_service_handles_baseline_and_improved() -> None:
    dictionary = {"አማርኛ": 100, "ቋንቋ": 90, "ነው": 80, "ሰላም": 70}
    rules = load_homophone_rules("data/homophones/homophone_pairs.json")
    lm = train_language_model(["አማርኛ ቋንቋ ነው", "ሰላም ነው"], n=2)

    service = SpellCheckerService(
        dictionary=dictionary,
        language_model=lm,
        confusion_rules=rules,
    )

    baseline_res = service.check_text("አማርኛ ቋንቆ ነው", method="baseline")
    improved_res = service.check_text("አማርኛ ቋንቆ ነው", method="improved")

    assert baseline_res["method"] == "baseline"
    assert improved_res["method"] == "improved"
    assert baseline_res["dictionary_loaded"] is True
    assert improved_res["dictionary_loaded"] is True
    assert len(baseline_res["suspicious_words"]) == 1
    assert len(improved_res["suspicious_words"]) == 1
    assert improved_res["suspicious_words"][0]["top_1"] == "ቋንቋ"

    # Also verify ContextRanker works directly
    ranker = ContextRanker(dictionary=dictionary, language_model=lm, confusion_rules=rules)
    direct = ranker.check_spelling("ሠላም ነው")
    assert direct[0]["is_suspicious"] is True
    assert direct[0]["top_1"] == "ሰላም"
