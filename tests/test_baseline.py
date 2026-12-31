"""Unit tests for data preprocessing and the baseline Amharic spell checker.

Owner: Hara Dejene (Student ID: Ugr/30631/15)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.data_cleaner import clean_text
from src.data.frequency_dictionary import (
    build_frequency_dictionary,
    save_frequency_dictionary,
)
from src.data.tokenizer import tokenize
from src.spellchecker.candidate_generator import (
    CandidateIndex,
    build_candidate_index,
    generate_candidates,
    rank_candidates,
    rank_candidates_with_distance,
    score_candidate,
)
from src.spellchecker.edit_distance import (
    bounded_levenshtein_distance,
    damerau_levenshtein_distance,
    levenshtein_distance,
)
from src.spellchecker.spell_checker import (
    BaselineSpellChecker,
    check_spelling,
    summarize_results,
)


def test_clean_text_preserves_amharic_unicode_and_punctuation() -> None:
    raw = "  <p>አማርኛ ቋንቋ   በኢትዮጵያ ይነገራል።</p> https://example.com  "
    cleaned = clean_text(raw)
    assert cleaned == "አማርኛ ቋንቋ በኢትዮጵያ ይነገራል።"


def test_tokenize_amharic_text_with_ethiopic_punctuation() -> None:
    text = "አማርኛ፣ ትምህርት፤ ኢትዮጵያ። ሰላም፡ነው።"
    tokens = tokenize(text)
    assert tokens == ["አማርኛ", "ትምህርት", "ኢትዮጵያ", "ሰላም", "ነው"]


def test_build_frequency_dictionary() -> None:
    words = ["አማርኛ", "ትምህርት", "አማርኛ", "ሰላም", "አማርኛ", "ትምህርት"]
    freq_dict = build_frequency_dictionary(words)
    assert freq_dict == {"አማርኛ": 3, "ትምህርት": 2, "ሰላም": 1}


def test_levenshtein_distance_known_examples() -> None:
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("አማርኛ", "አማርኛ") == 0
    assert levenshtein_distance("አማርኛ", "አማረኛ") == 1
    assert levenshtein_distance("ሰላም", "ሠላም") == 1
    assert levenshtein_distance("ትምህርት", "ትምህር") == 1
    assert levenshtein_distance("kitten", "sitting") == 3


def test_bounded_and_damerau_levenshtein_distance() -> None:
    assert bounded_levenshtein_distance("አማርኛ", "አማረኛ", max_distance=1) == 1
    assert bounded_levenshtein_distance("አማርኛ", "ትምህርት", max_distance=1) is None
    assert bounded_levenshtein_distance("ሰላም", "ሰላም", max_distance=0) == 0

    # Adjacent transposition costs 1 under Damerau-Levenshtein vs 2 under Levenshtein
    assert levenshtein_distance("ሰላም", "ላሰም") == 2
    assert damerau_levenshtein_distance("ሰላም", "ላሰም") == 1
    assert damerau_levenshtein_distance("አማርኛ", "አማኛር") == 1

    with pytest.raises(TypeError):
        levenshtein_distance("አማርኛ", 123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bounded_levenshtein_distance("አማርኛ", "አማረኛ", max_distance=-1)


def test_generate_and_rank_candidates() -> None:
    dictionary = {"አማርኛ": 120, "ትምህርት": 85, "ሰላም": 50}
    candidates = generate_candidates("አማረኛ", dictionary, max_distance=1)
    assert "አማርኛ" in candidates

    ranked = rank_candidates(["ሰላም", "አማርኛ", "ትምህርት"], dictionary)
    assert ranked == ["አማርኛ", "ትምህርት", "ሰላም"]

    assert score_candidate(1, 100) > score_candidate(2, 1000)
    dist_ranked = rank_candidates_with_distance(
        "አማረኛ",
        ["ሰላም", "አማርኛ"],
        {"ሰላም": 5000, "አማርኛ": 10},
    )
    assert dist_ranked[0] == "አማርኛ"


def test_candidate_index_matches_linear_scan_on_synthetic_lexicon() -> None:
    # Build a synthetic 600-word Ethiopic lexicon without touching external datasets
    syllables = list("ሀሁሂሃሄህሆለሉሊላሌልሎመሙሚማሜምሞሰሱሲሳሴስሶረሩሪራሬርሮ")
    dictionary: dict[str, int] = {"አማርኛ": 500, "ትምህርት": 400, "ሰላም": 300}
    for i in range(600):
        word = (
            syllables[i % len(syllables)]
            + syllables[(i * 3 + 1) % len(syllables)]
            + syllables[(i * 7 + 2) % len(syllables)]
            + syllables[(i * 11 + 3) % len(syllables)]
        )
        dictionary[word] = i + 1

    index = build_candidate_index(dictionary)
    assert isinstance(index, CandidateIndex)

    for query in ("አማረኛ", "ትምህር", "ሠላም", syllables[0] + syllables[1] + syllables[2]):
        for max_dist in (1, 2, 3):
            expected = generate_candidates(query, dictionary, max_distance=max_dist)
            actual = generate_candidates(query, dictionary, max_distance=max_dist, index=index)
            assert actual == expected


def test_baseline_spell_checker_detects_oov_and_suggests_top_k() -> None:
    dictionary = {"አማርኛ": 120, "አማረኛ": 10, "ትምህርት": 85, "ሰላም": 50, "ሰላማዊ": 40}
    checker = BaselineSpellChecker(dictionary=dictionary, max_distance=2, top_k=3)

    results = checker.check_spelling("አማርኛ። ትምህር ሠላም")
    assert len(results) == 3

    first = results[0]
    assert first["original_word"] == "አማርኛ"
    assert first["is_suspicious"] is False
    assert first["start"] == 0
    assert first["end"] == len("አማርኛ")

    second = results[1]
    assert second["original_word"] == "ትምህር"
    assert second["is_suspicious"] is True
    assert second["top_1"] == "ትምህርት"
    assert "ትምህርት" in second["top_3"]
    assert second["candidate_scores"]["ትምህርት"]["edit_distance"] == 1

    third = results[2]
    assert third["original_word"] == "ሠላም"
    assert third["is_suspicious"] is True
    assert third["top_1"] == "ሰላም"

    summary = summarize_results(results)
    assert summary["total_words"] == 3
    assert summary["suspicious_words"] == 2
    assert summary["valid_words"] == 1


def test_baseline_spell_checker_damerau_min_freq_and_from_json(tmp_path: Path) -> None:
    dictionary = {"ሰላም": 100, "ላሰም": 1, "አማርኛ": 80}
    checker = BaselineSpellChecker(
        dictionary=dictionary,
        max_distance=1,
        top_k=3,
        use_damerau=True,
        min_frequency=2,
    )
    assert checker.is_known_word("ላሰም") is False
    res = checker.check_word("ላሰም")
    assert res["is_suspicious"] is True
    assert res["top_1"] == "ሰላም"

    # Reassigning dictionary invalidates the lazy index cleanly
    checker.dictionary = {"ኢትዮጵያ": 200}
    assert checker.is_known_word("ሰላም") is False
    assert checker.is_known_word("ኢትዮጵያ") is True

    json_path = tmp_path / "freq.json"
    save_frequency_dictionary({"አማርኛ": 120, "ትምህርት": 85}, str(json_path))
    loaded_checker = BaselineSpellChecker.from_json(json_path)
    assert loaded_checker.is_known_word("አማርኛ") is True


def test_check_spelling_without_dictionary_marks_unavailable() -> None:
    results = check_spelling("አማርኛ")
    assert len(results) == 1
    assert results[0]["status"] == "dictionary_unavailable"
    assert results[0]["is_suspicious"] is False
