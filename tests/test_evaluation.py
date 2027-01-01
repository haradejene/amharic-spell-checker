"""Unit tests for detection metrics, ranking metrics, evaluator pipeline, and reporting.

Owner: Betselot Tigistu (Student ID: UGR/30296/15)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.context.context_ranker import ContextRanker
from src.context.language_model import train_language_model
from src.errors.error_generator import save_error_dataset_csv
from src.evaluation.evaluator import (
    check_dataset_overlap,
    compare_systems,
    evaluate_synthetic_and_authentic,
    evaluate_system,
    load_evaluation_dataset,
    main,
    save_evaluation_results,
)
from src.evaluation.metrics import (
    calculate_correction_metrics,
    calculate_detection_metrics,
    calculate_mrr,
    calculate_top_k_accuracy,
    compare_metrics,
)
from src.evaluation.report_generator import (
    generate_comparison_chart,
    generate_error_type_chart,
    generate_latency_chart,
    generate_report,
    generate_synthetic_authentic_chart,
)
from src.spellchecker.spell_checker import BaselineSpellChecker


def test_detection_metrics_standard_and_empty() -> None:
    empty_metrics = calculate_detection_metrics([], [])
    assert empty_metrics["precision"] == 0.0
    assert empty_metrics["recall"] == 0.0
    assert empty_metrics["f1"] == 0.0
    assert empty_metrics["accuracy"] == 0.0
    assert empty_metrics["total"] == 0

    y_true = [True, True, False, False]
    y_pred = [True, False, True, False]
    metrics = calculate_detection_metrics(y_true, y_pred)
    assert metrics["true_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["true_negatives"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["accuracy"] == 0.5

    # Binary integer inputs and zero-denominator handling
    all_neg = calculate_detection_metrics([0, 0], [0, 0])
    assert all_neg["precision"] == 0.0
    assert all_neg["recall"] == 0.0
    assert all_neg["accuracy"] == 1.0


def test_detection_metrics_validation_errors() -> None:
    with pytest.raises(TypeError):
        calculate_detection_metrics("invalid", [])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_detection_metrics([True], [True, False])


def test_top_k_accuracy_mrr_and_correction_metrics() -> None:
    assert calculate_top_k_accuracy([], [], k=1) == 0.0
    assert calculate_mrr([], []) == 0.0

    predictions = [
        ["አማርኛ", "አማረኛ", "ማርኛ"],
        ["ትምህርት", "ትምርት", "ምህርት"],
        ["ሰላም", "ሰላማዊ", "ሠላም"],
        ["ቤት"],
    ]
    actuals = ["አማርኛ", "ትምርት", "ሠላም", "ሀገር"]

    assert calculate_top_k_accuracy(predictions, actuals, k=1) == 0.25
    assert calculate_top_k_accuracy(predictions, actuals, k=3) == 0.75
    # Ranks: 1, 2, 3, miss -> (1 + 0.5 + 1/3 + 0) / 4
    expected_mrr = round((1.0 + 0.5 + 1.0 / 3.0) / 4.0, 6)
    assert calculate_mrr(predictions, actuals) == expected_mrr

    # Single string and non-sequence prediction entries
    assert calculate_top_k_accuracy(["አማርኛ", None], ["አማርኛ", "ሰላም"], k=1) == 0.5
    assert calculate_mrr(["አማርኛ", None], ["አማርኛ", "ሰላም"]) == 0.5

    corr = calculate_correction_metrics(predictions, actuals, k_values=(1, 3))
    assert corr["top_k_accuracy"]["top_1"] == 0.25
    assert corr["top_k_accuracy"]["top_3"] == 0.75
    assert corr["mrr"] == expected_mrr


def test_ranking_metrics_validation_errors() -> None:
    with pytest.raises(TypeError):
        calculate_top_k_accuracy(("a",), ["a"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_top_k_accuracy(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        calculate_top_k_accuracy(["a"], ["a"], k=0)
    with pytest.raises(ValueError):
        calculate_top_k_accuracy(["a"], ["a"], k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_mrr("a", ["a"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_mrr(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        calculate_correction_metrics(["a"], ["a"], k_values=())


def test_compare_metrics() -> None:
    base = {
        "detection_metrics": {"precision": 0.8, "recall": 0.7, "f1": 0.746667, "accuracy": 0.75},
        "top_k_accuracy": {"top_1": 0.6, "top_3": 0.8},
        "mrr": 0.7,
        "timing": {"avg_ms_per_sample": 2.0},
    }
    imp = {
        "detection_metrics": {"precision": 0.9, "recall": 0.85, "f1": 0.874286, "accuracy": 0.88},
        "top_k_accuracy": {"top_1": 0.8, "top_3": 0.95},
        "mrr": 0.85,
        "timing": {"avg_ms_per_sample": 1.5},
    }
    deltas = compare_metrics(base, imp)
    assert deltas["detection_deltas"]["precision"] == 0.1
    assert deltas["detection_deltas"]["recall"] == 0.15
    assert deltas["top_k_deltas"]["top_1"] == 0.2
    assert deltas["top_k_deltas"]["top_3"] == 0.15
    assert deltas["mrr_delta"] == 0.15
    assert deltas["latency_delta_ms"] == -0.5

    with pytest.raises(TypeError):
        compare_metrics([], imp)  # type: ignore[arg-type]


def test_evaluate_system_and_report_generation(tmp_path: Path) -> None:
    dictionary = {"አማርኛ": 120, "ትምህርት": 85, "ሰላም": 70}
    checker = BaselineSpellChecker(dictionary=dictionary, max_distance=1, top_k=3)

    test_data = [
        {
            "correct_word": "አማርኛ",
            "incorrect_word": "አማረኛ",
            "error_type": "substitution",
            "source": "synthetic",
            "split": "test",
        },
        {
            "correct_word": "ትምህርት",
            "incorrect_word": "ትምህርት",
            "error_type": "none",
            "source": "synthetic",
            "split": "test",
        },
        {
            "correct_word": "",
            "incorrect_word": "bad_row",
        },
    ]

    results = evaluate_system(test_data, checker, k_values=(1, 3), dataset_name="synthetic")
    assert results["dataset_name"] == "synthetic"
    assert results["num_samples"] == 2
    assert results["num_error_samples"] == 1
    assert results["num_valid_samples"] == 1
    assert results["skipped_samples"] == 1
    assert results["detection_metrics"]["precision"] == 1.0
    assert results["detection_metrics"]["recall"] == 1.0
    assert results["top_k_accuracy"]["top_1"] == 1.0
    assert results["top_k_accuracy"]["top_3"] == 1.0
    assert results["mrr"] == 1.0
    assert "substitution" in results["by_error_type"]
    assert "none" in results["by_error_type"]
    assert "synthetic" in results["by_source"]
    assert results["timing"]["total_seconds"] >= 0.0

    empty_results = evaluate_system([], checker)
    assert empty_results["num_samples"] == 0
    assert empty_results["mrr"] == 0.0

    report_path = tmp_path / "report.md"
    report_text = generate_report(results, output_path=str(report_path))
    assert report_path.is_file()
    assert "Detection Precision" in report_text
    assert "Breakdown by Error Type" in report_text
    assert "Breakdown by Source" in report_text
    assert "Confusion Matrix" in report_text
    assert "Performance / Latency" in report_text


def test_evaluate_system_error_examples_and_context_safety() -> None:
    def fake_checker(text: str) -> list[dict]:
        # Simulate returning multiple tokens without matching the target word.
        if text == "context missing word":
            return [
                {"original_word": "other", "is_suspicious": True, "candidates": ["x"]},
                {"original_word": "token", "is_suspicious": False, "candidates": []},
            ]
        if text == "miss_fn":
            return [{"original_word": "miss_fn", "is_suspicious": False, "candidates": []}]
        if text == "false_pos":
            return [{"original_word": "false_pos", "is_suspicious": True, "candidates": ["alt"]}]
        if text == "wrong_rank":
            return [
                {
                    "original_word": "wrong_rank",
                    "is_suspicious": True,
                    "candidates": ["first", "target", "third"],
                }
            ]
        if text == "wrong_all":
            return [
                {
                    "original_word": "wrong_all",
                    "is_suspicious": True,
                    "candidates": ["a", "b", "c"],
                }
            ]
        return []

    records = [
        {
            "correct_word": "expected",
            "incorrect_word": "absent_token",
            "context": "context missing word",
            "error_type": "real_word",
            "source": "authentic",
        },
        {"correct_word": "target", "incorrect_word": "miss_fn", "error_type": "homophone"},
        {"correct_word": "false_pos", "incorrect_word": "false_pos", "error_type": "none"},
        {"correct_word": "target", "incorrect_word": "wrong_rank", "error_type": "typo"},
        {"correct_word": "target", "incorrect_word": "wrong_all", "error_type": "deletion"},
    ]

    results = evaluate_system(records, fake_checker)
    categories = [ex["category"] for ex in results["error_examples"]]
    # absent_token must NOT match results[0] ("other"), so it is a false_negative
    assert categories == [
        "false_negative",
        "false_negative",
        "false_positive",
        "missed_top_1",
        "missed_top_3",
    ]
    assert results["detection_metrics"]["false_negatives"] == 2
    assert results["detection_metrics"]["false_positives"] == 1

    with pytest.raises(TypeError):
        evaluate_system(records, "not_callable")
    with pytest.raises(TypeError):
        evaluate_system("not_a_list", fake_checker)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_system(records, fake_checker, k_values=())
    with pytest.raises(ValueError):
        evaluate_system(records, fake_checker, max_error_examples=-1)


def test_separate_synthetic_and_authentic_and_overlap() -> None:
    dictionary = {"አማርኛ": 120, "ሰላም": 100, "ሀገር": 90}
    checker = BaselineSpellChecker(dictionary=dictionary, max_distance=1, top_k=3)

    synthetic = [
        {
            "correct_word": "አማርኛ",
            "incorrect_word": "አማረኛ",
            "error_type": "substitution",
            "source": "synthetic",
            "split": "test",
        }
    ]
    authentic = [
        {
            "correct_word": "ሰላም",
            "incorrect_word": "ሠላም",
            "error_type": "homophone",
            "source": "student_writing",
            "split": "test",
        }
    ]

    both = evaluate_synthetic_and_authentic(checker, synthetic, authentic)
    assert both["synthetic"] is not None
    assert both["authentic"] is not None
    assert both["synthetic"]["dataset_name"] == "synthetic"
    assert both["authentic"]["dataset_name"] == "authentic"

    only_syn = evaluate_synthetic_and_authentic(checker, synthetic, None)
    assert only_syn["synthetic"] is not None
    assert only_syn["authentic"] is None

    mixed_authentic = authentic + synthetic
    with pytest.raises(ValueError, match="separate"):
        evaluate_synthetic_and_authentic(checker, synthetic, mixed_authentic)

    assert check_dataset_overlap(synthetic, authentic)["has_overlap"] is False
    overlap = check_dataset_overlap(synthetic, synthetic)
    assert overlap["has_overlap"] is True
    assert "አማርኛ" in overlap["shared_correct_words"]


def test_load_evaluation_dataset_and_save_results(tmp_path: Path) -> None:
    syn_csv = tmp_path / "synthetic.csv"
    save_error_dataset_csv(
        [
            {
                "correct_word": "አማርኛ",
                "incorrect_word": "አማረኛ",
                "error_type": "substitution",
                "source": "synthetic",
                "split": "test",
            },
            {
                "correct_word": "ሰላም",
                "incorrect_word": "ሠላም",
                "error_type": "homophone",
                "source": "synthetic",
                "split": "train",
            },
        ],
        str(syn_csv),
    )

    test_only = load_evaluation_dataset(syn_csv, split="test", expected_source="synthetic")
    assert len(test_only) == 1
    assert test_only[0]["correct_word"] == "አማርኛ"

    with pytest.raises(ValueError, match="separate"):
        load_evaluation_dataset(syn_csv, expected_source="authentic")

    out_json = tmp_path / "results.json"
    saved = save_evaluation_results({"word": "አማርኛ", "score": 1.0}, out_json)
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["word"] == "አማርኛ"

    with pytest.raises(TypeError):
        save_evaluation_results("invalid", out_json)  # type: ignore[arg-type]


def test_compare_systems_with_baseline_and_context_ranker(tmp_path: Path) -> None:
    dictionary = {"ሰላም": 200, "ሀገር": 180, "ኢትዮጵያ": 150, "ነው": 300}
    lm = train_language_model(["ሰላም ለኢትዮጵያ ሀገር ነው"], n=2)
    rules = {
        "default_homophone_substitution_cost": 0.25,
        "homophone_groups": {
            "sa_family": {"orders": [["ሰ", "ሠ"]]},
            "ha_family": {"orders": [["ሀ", "ሐ", "ኀ"]]},
        },
    }

    baseline = BaselineSpellChecker(dictionary=dictionary, max_distance=2, top_k=3)
    improved = ContextRanker(
        dictionary=dictionary,
        language_model=lm,
        confusion_rules=rules,
        max_distance=2.0,
        top_k=3,
    )

    data = [
        {
            "correct_word": "ሰላም",
            "incorrect_word": "ሠላም",
            "context": "ሠላም ለኢትዮጵያ ሀገር ነው",
            "error_type": "homophone",
            "source": "synthetic",
            "split": "test",
        },
        {
            "correct_word": "ሀገር",
            "incorrect_word": "ሐገር",
            "context": "ሰላም ለኢትዮጵያ ሐገር ነው",
            "error_type": "homophone",
            "source": "synthetic",
            "split": "test",
        },
    ]

    comparison = compare_systems(data, baseline, improved, dataset_name="synthetic")
    assert comparison["baseline"]["num_samples"] == 2
    assert comparison["improved"]["num_samples"] == 2
    assert "top_k_deltas" in comparison["deltas"]
    assert "homophone" in comparison["per_error_type_deltas"]

    # Comparison report
    comp_md = generate_report(comparison, output_path=str(tmp_path / "comp.md"))
    assert "Delta (Imp - Base)" in comp_md
    assert "Per-Error-Type Comparison" in comp_md

    # Combined synthetic + authentic pending report
    combined_pending = generate_report({"synthetic": comparison, "authentic": None})
    assert "Synthetic Error Dataset" in combined_pending
    assert "Pending collection" in combined_pending

    # Combined report with both populated
    combined_both = generate_report({"synthetic": comparison, "authentic": comparison})
    assert "Synthetic vs. Authentic Summary" in combined_both

    with pytest.raises(TypeError):
        generate_report(["invalid"])  # type: ignore[arg-type]


def test_charts_generation(tmp_path: Path) -> None:
    base = {
        "num_samples": 10,
        "detection_metrics": {"precision": 0.9, "recall": 0.8, "f1": 0.85},
        "top_k_accuracy": {"top_1": 0.7, "top_3": 0.9},
        "mrr": 0.78,
        "timing": {"avg_ms_per_sample": 2.4},
        "by_error_type": {
            "substitution": {
                "detection_metrics": {"precision": 0.9, "recall": 0.85, "f1": 0.87},
                "top_k_accuracy": {"top_1": 0.75, "top_3": 0.92},
                "mrr": 0.82,
            },
            "homophone": {
                "detection_metrics": {"precision": 0.8, "recall": 0.7, "f1": 0.75},
                "top_k_accuracy": {"top_1": 0.6, "top_3": 0.85},
                "mrr": 0.71,
            },
        },
    }
    imp = {
        "num_samples": 10,
        "detection_metrics": {"precision": 0.95, "recall": 0.9, "f1": 0.92},
        "top_k_accuracy": {"top_1": 0.88, "top_3": 0.97},
        "mrr": 0.92,
        "timing": {"avg_ms_per_sample": 1.8},
        "by_error_type": {
            "substitution": {
                "detection_metrics": {"precision": 0.95, "recall": 0.9, "f1": 0.92},
                "top_k_accuracy": {"top_1": 0.86, "top_3": 0.96},
                "mrr": 0.9,
            },
            "homophone": {
                "detection_metrics": {"precision": 0.95, "recall": 0.9, "f1": 0.92},
                "top_k_accuracy": {"top_1": 0.9, "top_3": 0.98},
                "mrr": 0.94,
            },
        },
    }

    p1 = generate_comparison_chart(base, imp, str(tmp_path / "comparison.png"), title="Custom")
    assert Path(p1).is_file()

    comp = {"baseline": base, "improved": imp}
    p2 = generate_synthetic_authentic_chart(comp, None, str(tmp_path / "syn_only.png"))
    assert Path(p2).is_file()
    p3 = generate_synthetic_authentic_chart(comp, comp, str(tmp_path / "syn_vs_auth.png"))
    assert Path(p3).is_file()

    p4 = generate_error_type_chart(base, imp, str(tmp_path / "by_type.png"), metric="top_1")
    assert Path(p4).is_file()
    p5 = generate_error_type_chart(base, imp, str(tmp_path / "by_type_mrr.png"), metric="mrr")
    assert Path(p5).is_file()
    p6 = generate_error_type_chart(base, imp, str(tmp_path / "by_type_rec.png"), metric="recall")
    assert Path(p6).is_file()

    p7 = generate_latency_chart(base, imp, str(tmp_path / "latency.png"))
    assert Path(p7).is_file()

    with pytest.raises(ValueError):
        generate_comparison_chart(base, imp, "")
    with pytest.raises(ValueError):
        generate_synthetic_authentic_chart(None, None, str(tmp_path / "fail.png"))
    with pytest.raises(ValueError):
        generate_error_type_chart(base, imp, str(tmp_path / "fail.png"), metric="invalid")
    with pytest.raises(ValueError):
        generate_error_type_chart({}, {}, str(tmp_path / "fail.png"))
    with pytest.raises(TypeError):
        generate_latency_chart({}, imp, str(tmp_path / "fail.png"))


def test_evaluator_cli_end_to_end(tmp_path: Path) -> None:
    dict_path = tmp_path / "freq.json"
    dict_path.write_text(
        json.dumps({"አማርኛ": 100, "ሰላም": 90, "ትምህርት": 80}, ensure_ascii=False),
        encoding="utf-8",
    )
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            {
                "default_homophone_substitution_cost": 0.25,
                "homophone_groups": {"sa_family": {"orders": [["ሰ", "ሠ"]]}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    syn_csv = tmp_path / "syn_test.csv"
    save_error_dataset_csv(
        [
            {
                "correct_word": "አማርኛ",
                "incorrect_word": "አማረኛ",
                "error_type": "substitution",
                "source": "synthetic",
                "split": "test",
            },
            {
                "correct_word": "ሰላም",
                "incorrect_word": "ሠላም",
                "error_type": "homophone",
                "source": "synthetic",
                "split": "test",
            },
        ],
        str(syn_csv),
    )

    out_dir = tmp_path / "out"
    exit_code = main(
        [
            "--dictionary",
            str(dict_path),
            "--rules",
            str(rules_path),
            "--language-model",
            str(tmp_path / "missing_lm.json.gz"),
            "--synthetic-csv",
            str(syn_csv),
            "--authentic-csv",
            str(tmp_path / "missing_auth.csv"),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0
    assert (out_dir / "evaluation_results.json").is_file()
    assert (out_dir / "evaluation_report.md").is_file()
    assert (out_dir / "synthetic_comparison.png").is_file()
    assert (out_dir / "synthetic_by_error_type.png").is_file()
    assert (out_dir / "synthetic_latency.png").is_file()
    assert (out_dir / "synthetic_vs_authentic.png").is_file()
