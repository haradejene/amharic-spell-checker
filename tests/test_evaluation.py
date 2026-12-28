"""Unit tests for detection metrics, Top-k accuracy, and evaluation reporting.

Owner: Betselot Tigistu (Student ID: UGR/30296/15)
"""

from __future__ import annotations

from pathlib import Path

from src.evaluation.evaluator import evaluate_system
from src.evaluation.metrics import calculate_detection_metrics, calculate_top_k_accuracy
from src.evaluation.report_generator import generate_comparison_chart, generate_report
from src.spellchecker.spell_checker import BaselineSpellChecker


def test_detection_metrics_standard_and_empty() -> None:
    empty_metrics = calculate_detection_metrics([], [])
    assert empty_metrics["precision"] == 0.0
    assert empty_metrics["recall"] == 0.0
    assert empty_metrics["f1"] == 0.0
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


def test_top_k_accuracy_top1_and_top3() -> None:
    assert calculate_top_k_accuracy([], [], k=1) == 0.0

    predictions = [
        ["አማርኛ", "አማረኛ", "ማርኛ"],
        ["ትምህርት", "ትምርት", "ምህርት"],
        ["ሰላም", "ሰላማዊ", "ሠላም"],
    ]
    actuals = ["አማርኛ", "ትምርት", "ሠላም"]

    top1 = calculate_top_k_accuracy(predictions, actuals, k=1)
    top3 = calculate_top_k_accuracy(predictions, actuals, k=3)
    assert top1 == round(1 / 3, 6)
    assert top3 == 1.0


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
    ]

    results = evaluate_system(test_data, checker, k_values=(1, 3))
    assert results["num_samples"] == 2
    assert results["num_error_samples"] == 1
    assert results["detection_metrics"]["precision"] == 1.0
    assert results["detection_metrics"]["recall"] == 1.0
    assert results["top_k_accuracy"]["top_1"] == 1.0
    assert results["top_k_accuracy"]["top_3"] == 1.0

    empty_results = evaluate_system([], checker)
    assert empty_results["num_samples"] == 0

    report_path = tmp_path / "report.md"
    report_text = generate_report(results, output_path=str(report_path))
    assert report_path.is_file()
    assert "Detection Precision" in report_text


def test_generate_comparison_chart(tmp_path: Path) -> None:
    sample_results = {
        "num_samples": 10,
        "detection_metrics": {"precision": 0.9, "recall": 0.85, "f1": 0.87},
        "top_k_accuracy": {"top_1": 0.8, "top_3": 0.95},
    }
    chart_path = tmp_path / "comparison.png"
    saved_chart = generate_comparison_chart(sample_results, sample_results, str(chart_path))
    assert Path(saved_chart).is_file()
