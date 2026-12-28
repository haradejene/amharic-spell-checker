"""Unit tests for data preprocessing and the baseline Amharic spell checker.

Owner: Hara Dejene (Student ID: Ugr/30631/15)
"""

from __future__ import annotations

from src.data.data_cleaner import clean_text
from src.data.frequency_dictionary import build_frequency_dictionary
from src.data.tokenizer import tokenize
from src.spellchecker.candidate_generator import generate_candidates, rank_candidates
from src.spellchecker.edit_distance import levenshtein_distance
from src.spellchecker.spell_checker import BaselineSpellChecker, check_spelling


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


def test_generate_and_rank_candidates() -> None:
    dictionary = {"አማርኛ": 120, "ትምህርት": 85, "ሰላም": 50}
    candidates = generate_candidates("አማረኛ", dictionary, max_distance=1)
    assert "አማርኛ" in candidates
    ranked = rank_candidates(["ሰላም", "አማርኛ", "ትምህርት"], dictionary)
    assert ranked == ["አማርኛ", "ትምህርት", "ሰላም"]


def test_baseline_spell_checker_detects_oov_and_suggests_top_k() -> None:
    dictionary = {"አማርኛ": 120, "ትምህርት": 85, "ሰላም": 50}
    checker = BaselineSpellChecker(dictionary=dictionary, max_distance=1, top_k=3)

    results = checker.check_spelling("አማረኛ ትምህርት")
    assert len(results) == 2

    first = results[0]
    assert first["original_word"] == "አማረኛ"
    assert first["is_suspicious"] is True
    assert first["top_1"] == "አማርኛ"
    assert "አማርኛ" in first["top_3"]

    second = results[1]
    assert second["original_word"] == "ትምህርት"
    assert second["is_suspicious"] is False


def test_check_spelling_without_dictionary_marks_unavailable() -> None:
    results = check_spelling("አማርኛ")
    assert len(results) == 1
    assert results[0]["status"] == "dictionary_unavailable"
    assert results[0]["is_suspicious"] is False
