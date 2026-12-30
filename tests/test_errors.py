"""Unit tests for homophone rules and synthetic error generation."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from src.errors.error_generator import (
    AMHARIC_SYLLABLES,
    REAL_WORD_ERROR_TYPE,
    SUPPORTED_ERROR_TYPES,
    applicable_error_types,
    find_split_overlap,
    generate_error_dataset,
    generate_split_datasets,
    generate_synthetic_error,
    generate_synthetic_error_with_type,
    load_error_dataset_csv,
    main,
    save_error_dataset_csv,
    select_words_from_dictionary,
    split_words,
)
from src.errors.homophone_rules import (
    build_homophone_lookup,
    find_homophone_word_pairs,
    generate_homophone_word_variants,
    get_homophone_group_name,
    get_homophone_variants,
    get_substitution_cost,
    homophone_character_statistics,
    load_homophone_rules,
)

RULES_PATH = "data/homophones/homophone_pairs.json"
WORDS = ["ሰላም", "አማርኛ", "ትምህርት", "ሕዝብ", "ፀሐይ", "ቤት", "ውሃ", "ልጅ", "ገበያ", "መጽሐፍ"]


@pytest.fixture(scope="module")
def rules() -> dict:
    return load_homophone_rules(RULES_PATH)


# --- homophone rules -------------------------------------------------------


def test_rules_file_groups_align_by_vowel_order(rules: dict) -> None:
    lookup = build_homophone_lookup(rules)
    assert set(lookup["ሀ"]) == {"ሐ", "ኀ"}
    assert set(lookup["ሡ"]) == {"ሱ"}
    assert lookup["ዓ"] == ["ኣ"]
    assert lookup["ፅ"] == ["ጽ"]
    assert set(lookup["ሗ"]) == {"ኋ"}
    # Homophones never change the vowel: ሰ (sä) is not confused with ሱ (su).
    assert "ሱ" not in lookup["ሰ"]


def test_extended_confusions_are_opt_in(rules: dict) -> None:
    assert "ሃ" not in get_homophone_variants("ሀ", rules)
    assert "ሃ" in get_homophone_variants("ሀ", rules, include_extended=True)
    assert "ቨ" in get_homophone_variants("በ", rules, include_extended=True)
    assert get_homophone_variants("በ", rules) == []


def test_load_homophone_rules_rejects_malformed_groups(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({"homophone_groups": {"x": {"orders": [["ሰሰ", "ሠ"]]}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_homophone_rules(str(bad))
    with pytest.raises(FileNotFoundError):
        load_homophone_rules(str(tmp_path / "missing.json"))


def test_substitution_cost_priority(rules: dict) -> None:
    assert get_substitution_cost("ሰ", "ሰ", rules) == 0.0
    assert get_substitution_cost("ሰ", "ሠ", rules) == 0.2  # explicit pair weight
    assert get_substitution_cost("ሱ", "ሡ", rules) == 0.25  # group cost
    assert get_substitution_cost("ሰ", "ለ", rules) == 1.0
    assert get_substitution_cost("ሀ", "ሃ", rules) == 1.0
    assert get_substitution_cost("ሀ", "ሃ", rules, include_extended=True) == 0.4


def test_group_name_lookup(rules: dict) -> None:
    assert get_homophone_group_name("ኀ", rules) == "ha_family"
    assert get_homophone_group_name("ለ", rules) is None


def test_generate_homophone_word_variants(rules: dict) -> None:
    variants = generate_homophone_word_variants("ፀሐይ", rules)
    assert "ጸሐይ" in variants
    assert "ፀሀይ" in variants
    assert "ፀሐይ" not in variants
    # Two simultaneous swaps are only produced when requested.
    assert "ጸሀይ" not in variants
    assert "ጸሀይ" in generate_homophone_word_variants("ፀሐይ", rules, max_substitutions=2)
    assert generate_homophone_word_variants("ቤት", rules) == []


def test_find_homophone_word_pairs(rules: dict) -> None:
    vocabulary = ["ሰላም", "ሠላም", "ሥራ", "ስራ", "ቤት", "ሀሳብ", "ሐሳብ", "ሃሳብ"]
    pairs = find_homophone_word_pairs(vocabulary, rules)
    assert ("ሰላም", "ሠላም") in pairs or ("ሠላም", "ሰላም") in pairs
    assert len(pairs) == 3
    assert all(a < b for a, b in pairs)
    extended = find_homophone_word_pairs(vocabulary, rules, include_extended=True)
    assert len(extended) > len(pairs)  # ሀሳብ / ሃሳብ is a 1st/4th order merger


def test_homophone_character_statistics(rules: dict) -> None:
    stats = homophone_character_statistics({"ሰላም": 3, "ሠላም": 1, "ቤት": 5}, rules)
    sa = stats["sa_family"]
    assert sa["characters"]["ሰ"] == 3
    assert sa["characters"]["ሠ"] == 1
    assert sa["total"] == 4
    assert sa["share"]["ሰ"] == pytest.approx(0.75)
    assert stats["tsa_family"]["total"] == 0


# --- single errors ---------------------------------------------------------


def test_amharic_syllable_table_is_ethiopic() -> None:
    assert len(AMHARIC_SYLLABLES) == 34 * 7
    assert all(0x1200 <= ord(char) <= 0x137F for char in AMHARIC_SYLLABLES)
    assert {"ሀ", "ሆ", "ፐ", "ፖ", "ቨ"} <= set(AMHARIC_SYLLABLES)


@pytest.mark.parametrize("error_type", SUPPORTED_ERROR_TYPES)
def test_every_error_type_changes_the_word(rules: dict, error_type: str) -> None:
    rng = random.Random(0)
    for word in WORDS:
        for _ in range(20):
            incorrect, applied = generate_synthetic_error_with_type(
                word, error_type=error_type, homophone_rules=rules, rng=rng
            )
            assert incorrect != word
            assert applied in SUPPORTED_ERROR_TYPES


def test_error_operations_have_expected_shape(rules: dict) -> None:
    rng = random.Random(1)
    word = "ትምህርት"
    assert len(generate_synthetic_error(word, "deletion", rng=rng)) == len(word) - 1
    assert len(generate_synthetic_error(word, "insertion", rng=rng)) == len(word) + 1
    transposed = generate_synthetic_error(word, "transposition", rng=rng)
    assert sorted(transposed) == sorted(word)
    substituted = generate_synthetic_error(word, "substitution", rng=rng)
    assert len(substituted) == len(word)
    assert sum(a != b for a, b in zip(word, substituted)) == 1

    homophone = generate_synthetic_error("ሰላም", "homophone", homophone_rules=rules, rng=rng)
    assert homophone == "ሠላም"


def test_inapplicable_types_fall_back_with_honest_label(rules: dict) -> None:
    rng = random.Random(3)
    incorrect, applied = generate_synthetic_error_with_type(
        "ቤት", error_type="homophone", homophone_rules=rules, rng=rng
    )
    assert applied == "substitution"
    assert incorrect != "ቤት"

    incorrect, applied = generate_synthetic_error_with_type("ቤ", error_type="deletion", rng=rng)
    assert applied == "substitution" and incorrect != "ቤ"

    incorrect, applied = generate_synthetic_error_with_type("ሰሰ", error_type="transposition", rng=rng)
    assert applied == "substitution" and incorrect != "ሰሰ"


def test_applicable_error_types(rules: dict) -> None:
    lookup = build_homophone_lookup(rules)
    assert "homophone" in applicable_error_types("ሰላም", lookup)
    assert "homophone" not in applicable_error_types("ቤት", lookup)
    assert "deletion" not in applicable_error_types("ቤ", lookup)


def test_generation_is_reproducible(rules: dict) -> None:
    first = generate_error_dataset(WORDS, samples_per_word=2, homophone_rules=rules, seed=7)
    second = generate_error_dataset(WORDS, samples_per_word=2, homophone_rules=rules, seed=7)
    assert first == second


def test_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError):
        generate_synthetic_error("")
    with pytest.raises(ValueError):
        generate_synthetic_error("ሰላም", error_type="typo")
    with pytest.raises(ValueError):
        generate_error_dataset([])
    with pytest.raises(ValueError):
        generate_error_dataset(["ሰላም"], samples_per_word=0)
    with pytest.raises(ValueError):
        generate_error_dataset(["ሰላም"], error_types=["typo"])


# --- datasets --------------------------------------------------------------


def test_dataset_records_are_unique_and_labelled(rules: dict) -> None:
    records = generate_error_dataset(
        WORDS + ["ሰላም"], samples_per_word=3, homophone_rules=rules, seed=11
    )
    assert len(records) == len(WORDS) * 3  # duplicate input word ignored
    pairs = [(r["correct_word"], r["incorrect_word"]) for r in records]
    assert len(pairs) == len(set(pairs))
    assert all(r["correct_word"] != r["incorrect_word"] for r in records)
    assert {r["error_type"] for r in records} <= set(SUPPORTED_ERROR_TYPES)
    for record in records:
        if record["error_type"] == "homophone":
            assert len(record["incorrect_word"]) == len(record["correct_word"])


def test_vocabulary_controls_real_word_errors(rules: dict) -> None:
    vocabulary = {"ሰላም", "ሠላም"}
    avoided = generate_error_dataset(
        ["ሰላም"], samples_per_word=1, homophone_rules=rules, error_types=["homophone"],
        vocabulary=vocabulary,
    )
    # The only homophone error of ሰላም is the valid word ሠላም, so it is skipped
    # and the word falls back to a non-word error.
    assert all(r["incorrect_word"] not in vocabulary for r in avoided)

    kept = generate_error_dataset(
        ["ሰላም"], samples_per_word=1, homophone_rules=rules, error_types=["homophone"],
        vocabulary=vocabulary, allow_real_words=True,
    )
    assert kept[0]["incorrect_word"] == "ሠላም"
    assert kept[0]["error_type"] == REAL_WORD_ERROR_TYPE


def test_split_words_is_disjoint_and_complete() -> None:
    words = [f"ቃል{chr(0x1200 + i)}" for i in range(100)]
    splits = split_words(words + words[:10], seed=5)
    assert set(splits) == {"train", "val", "test"}
    assert [len(splits[name]) for name in ("train", "val", "test")] == [80, 10, 10]
    combined = splits["train"] + splits["val"] + splits["test"]
    assert sorted(combined) == sorted(set(words))
    assert split_words(words, seed=5) == splits
    with pytest.raises(ValueError):
        split_words(words, ratios={"train": -1})


def test_generate_split_datasets_has_no_overlap(rules: dict) -> None:
    words = [w + suffix for w in WORDS for suffix in ("", "ን", "ም", "ና")]
    datasets = generate_split_datasets(
        words, samples_per_word=3, homophone_rules=rules, seed=3, vocabulary=set(words)
    )
    assert find_split_overlap(datasets) == {}
    assert sum(len(records) for records in datasets.values()) == len(words) * 3
    for split_name, records in datasets.items():
        assert all(r["split"] == split_name for r in records)


def test_find_split_overlap_detects_leakage() -> None:
    datasets = {
        "train": [{"correct_word": "ሰላም", "incorrect_word": "ሠላም"}],
        "test": [{"correct_word": "ቤት", "incorrect_word": "ሠላም"}],
    }
    assert find_split_overlap(datasets) == {"train/test": {"ሠላም"}}


def test_csv_round_trip(tmp_path: Path, rules: dict) -> None:
    records = generate_error_dataset(WORDS, homophone_rules=rules, split="test")
    records[0]["context"] = "ሰላም ነው።"
    output = tmp_path / "nested" / "test.csv"
    save_error_dataset_csv(records, str(output))

    loaded = load_error_dataset_csv(str(output))
    assert len(loaded) == len(records)
    assert loaded[0]["correct_word"] == records[0]["correct_word"]
    assert loaded[0]["context"] == "ሰላም ነው።"
    assert loaded[1]["context"] == ""


def test_load_error_dataset_csv_requires_schema(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("correct_word,incorrect_word\nሰላም,ሠላም\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_error_dataset_csv(str(bad))


def test_select_words_from_dictionary() -> None:
    dictionary = {"ሰላም": 10, "ቤት": 30, "ሀ": 50, "rare": 9, "ልጅ": 1}
    assert select_words_from_dictionary(dictionary, min_frequency=2) == ["ቤት", "ሰላም"]
    assert select_words_from_dictionary(dictionary, min_frequency=1, max_words=1) == ["ቤት"]


def test_cli_writes_non_overlapping_splits(tmp_path: Path) -> None:
    dictionary = {w + s: 5 for w in WORDS for s in ("", "ን", "ም", "ና", "ዎች")}
    dict_path = tmp_path / "frequency_dictionary.json"
    dict_path.write_text(json.dumps(dictionary, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "synthetic"

    exit_code = main(
        ["--dictionary", str(dict_path), "--output-dir", str(out_dir), "--samples-per-word", "2"]
    )
    assert exit_code == 0

    datasets = {name: load_error_dataset_csv(str(out_dir / f"{name}.csv")) for name in ("train", "val", "test")}
    assert find_split_overlap(datasets) == {}
    assert sum(len(rows) for rows in datasets.values()) == len(dictionary) * 2
