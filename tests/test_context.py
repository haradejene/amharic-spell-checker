"""Unit tests for context-aware correction, homophones, and integration.

Owner: Keneni Asefa (Student ID: Ugr/30768/15)
"""

from __future__ import annotations

from pathlib import Path

from src.context.context_ranker import ContextRanker, rank_by_context
from src.context.language_model import (
    calculate_ngram_probability,
    load_language_model,
    save_language_model,
    train_language_model,
)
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


def test_weighted_edit_distance_order_level_weights_and_transposition() -> None:
    rules = load_homophone_rules("data/homophones/homophone_pairs.json")
    # First-order pair_weight "ሰ-ሠ": 0.2 should apply to other vowel orders too.
    assert weighted_edit_distance("ሱ", "ሡ", rules) == 0.2
    assert weighted_edit_distance("ሲላም", "ሢላም", rules) == 0.2
    # Group cost applies when no pair_weight covers the pair (e.g. ሗ / ኋ).
    assert weighted_edit_distance("ሗ", "ኋ", rules) == 0.25
    # Adjacent transposition costs 1.0 by default (not 2.0) and respects custom cost.
    assert weighted_edit_distance("ሰላም", "ላሰም", rules) == 1.0
    assert weighted_edit_distance("ሰላም", "ላሰም", rules, transposition_cost=0.5) == 0.5
    # Explicit order-specific override takes precedence over expanded 1st-order weight.
    custom_rules = {
        "default_homophone_substitution_cost": 0.25,
        "homophone_groups": {
            "sa_family": {"substitution_cost": 0.25, "orders": [["ሰ", "ሠ"], ["ሱ", "ሡ"]]}
        },
        "pair_weights": {"ሰ-ሠ": 0.2, "ሱ-ሡ": 0.1},
    }
    assert weighted_edit_distance("ሰ", "ሠ", custom_rules) == 0.2
    assert weighted_edit_distance("ሱ", "ሡ", custom_rules) == 0.1


def test_language_model_streaming_pruning_and_round_trip(tmp_path: Path) -> None:
    def line_stream():
        yield "አማርኛ ቋንቋ ነው"
        yield "አማርኛ ቋንቋ ነው"
        yield "አማርኛ ቤት ሕግ"

    model = train_language_model(line_stream(), n=3, min_ngram_count=2)
    assert model["total_tokens"] == 9
    assert ("አማርኛ", "ቋንቋ") in model["counts_by_order"][2]
    assert ("አማርኛ", "ቤት") not in model["counts_by_order"][2]
    assert ("አማርኛ", "ቋንቋ", "ነው") in model["counts_by_order"][3]

    out_path = tmp_path / "lm.json.gz"
    save_language_model(model, out_path)
    loaded = load_language_model(out_path)

    assert loaded["n"] == model["n"]
    assert loaded["total_tokens"] == model["total_tokens"]
    assert loaded["counts_by_order"] == model["counts_by_order"]
    assert loaded["context_counts_by_order"] == model["context_counts_by_order"]
    assert calculate_ngram_probability(["አማርኛ"], "ቋንቋ", loaded) == calculate_ngram_probability(
        ["አማርኛ"], "ቋንቋ", model
    )
    # Probability stays strictly bounded in (0, 1] and favors seen continuation.
    p_seen = calculate_ngram_probability(["አማርኛ", "ቋንቋ"], "ነው", loaded)
    p_unseen = calculate_ngram_probability(["አማርኛ", "ቋንቋ"], "ቤት", loaded)
    assert 0.0 < p_unseen < p_seen <= 1.0


def test_right_context_disambiguates_candidates() -> None:
    corpus = [
        "አዲስ ሰው መጣ",
        "አዲስ ሰው መጣ",
        "አዲስ ሰው መጣ",
        "አዲስ ሠው ሄደ",
        "አዲስ ቤት ሄደ",
        "አዲስ ቤት ሄደ",
        "አዲስ ቤት ሄደ",
    ]
    model = train_language_model(corpus, n=2)
    # Same left context ("አዲስ"), different right contexts ("መጣ" vs "ሄደ").
    ranked_left = rank_by_context(["ሰው", "ቤት"], ["አዲስ", "ቃል", "መጣ"], 1, model)
    ranked_right = rank_by_context(["ሰው", "ቤት"], ["አዲስ", "ቃል", "ሄደ"], 1, model)
    assert ranked_left[0] == "ሰው"
    assert ranked_right[0] == "ቤት"


def test_real_word_detection_and_clean_sentence_guards() -> None:
    rules = load_homophone_rules("data/homophones/homophone_pairs.json")
    dictionary = {
        "ጥሩ": 500,
        "ሰው": 6924,
        "ሠው": 95,
        "ነው": 5000,
        "ሥራ": 2160,
        "ስራ": 2578,
        "ህዝብ": 3670,
        "ሕዝብ": 1852,
        "ዓ": 2592,
        "ኣ": 39,
    }
    sentences = ["ጥሩ ሰው ነው"] * 20 + ["ጥሩ ሥራ ነው"] * 5 + ["ጥሩ ስራ ነው"] * 5
    lm = train_language_model(sentences, n=2)
    ranker = ContextRanker(
        dictionary=dictionary,
        language_model=lm,
        confusion_rules=rules,
        accepted_min_freq=200,
        accepted_max_ratio=4.0,
    )

    # Rare real-word homophone misspelling is flagged with status="real_word".
    bad = ranker.check_spelling("ጥሩ ሠው ነው")
    assert bad[1]["original_word"] == "ሠው"
    assert bad[1]["is_suspicious"] is True
    assert bad[1]["status"] == "real_word"
    assert bad[1]["top_1"] == "ሰው"

    # Clean sentence has zero false flags.
    clean = ranker.check_spelling("ጥሩ ሰው ነው")
    assert all(not item["is_suspicious"] for item in clean)
    assert all(item["status"] == "valid" for item in clean)

    # Commonly accepted dual spellings are never flagged in either form.
    for text in ("ጥሩ ሥራ ነው", "ጥሩ ስራ ነው", "ህዝብ ነው", "ሕዝብ ነው"):
        res = ranker.check_spelling(text)
        assert all(not item["is_suspicious"] for item in res), text

    # Single-letter tokens are skipped in real-word detection.
    single = ranker.check_spelling("ኣ ነው")
    assert single[0]["is_suspicious"] is False
    assert single[0]["status"] == "valid"

    # Without a language model, no real-word flags are emitted.
    no_lm_ranker = ContextRanker(dictionary=dictionary, language_model={}, confusion_rules=rules)
    no_lm_res = no_lm_ranker.check_spelling("ጥሩ ሠው ነው")
    assert all(not item["is_suspicious"] for item in no_lm_res)


def test_context_ranker_builds_index_lazily() -> None:
    rules = load_homophone_rules("data/homophones/homophone_pairs.json")
    dictionary = {"ሰላም": 100, "ነው": 80}
    lm = train_language_model(["ሰላም ነው"], n=2)
    ranker = ContextRanker(dictionary=dictionary, language_model=lm, confusion_rules=rules)

    assert ranker._index_built is False
    ranker.check_spelling("ሰላም ነው")
    assert ranker._index_built is False
    ranker.check_spelling("ሰላሞ ነው")
    assert ranker._index_built is True
