"""Evaluation metrics, system evaluator, and report generation package."""

from src.evaluation.evaluator import evaluate_system
from src.evaluation.metrics import calculate_detection_metrics, calculate_top_k_accuracy
from src.evaluation.report_generator import generate_comparison_chart, generate_report

__all__ = [
    "calculate_detection_metrics",
    "calculate_top_k_accuracy",
    "evaluate_system",
    "generate_comparison_chart",
    "generate_report",
]
