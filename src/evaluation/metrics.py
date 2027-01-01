"""Evaluation metrics for spelling error detection and correction accuracy.

Provides detection metrics (precision, recall, F1, accuracy, confusion counts),
ranking metrics (Top-k accuracy, Mean Reciprocal Rank), and baseline-vs-improved
delta comparisons. Handles empty inputs and division-by-zero edge cases safely.

Owner: Betselot Tigistu (Student ID: UGR/30296/15)
"""

from __future__ import annotations


def _validate_positive_int(value: int, name: str) -> None:
    """Validate that ``value`` is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1.")


def calculate_detection_metrics(y_true: list, y_pred: list) -> dict:
    """Calculate precision, recall, F1 score, accuracy, and confusion counts.

    Args:
        y_true: Ground-truth boolean or binary (0/1) labels where True/1
            indicates an actual spelling error.
        y_pred: Predicted boolean or binary (0/1) labels where True/1
            indicates the checker flagged the word as suspicious.

    Returns:
        Dictionary containing ``precision``, ``recall``, ``f1``, ``accuracy``,
        ``true_positives``, ``false_positives``, ``false_negatives``,
        ``true_negatives``, and ``total``.

    Raises:
        TypeError: If ``y_true`` or ``y_pred`` are not lists.
        ValueError: If ``y_true`` and ``y_pred`` have different lengths.
    """
    if not isinstance(y_true, list) or not isinstance(y_pred, list):
        raise TypeError("y_true and y_pred must be lists.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    if not y_true:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": 0.0,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "true_negatives": 0,
            "total": 0,
        }

    tp = sum(1 for t, p in zip(y_true, y_pred) if bool(t) and bool(p))
    fp = sum(1 for t, p in zip(y_true, y_pred) if not bool(t) and bool(p))
    fn = sum(1 for t, p in zip(y_true, y_pred) if bool(t) and not bool(p))
    tn = sum(1 for t, p in zip(y_true, y_pred) if not bool(t) and not bool(p))
    total = len(y_true)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total

    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "total": total,
    }


def _extract_candidates(pred: object) -> list[str]:
    """Normalize a single prediction item into a list of candidate strings."""
    if isinstance(pred, str):
        return [pred]
    if isinstance(pred, (list, tuple)):
        return list(pred)
    return []


def calculate_top_k_accuracy(
    predictions: list,
    actual_words: list,
    k: int = 1,
) -> float:
    """Calculate Top-k correction accuracy.

    Args:
        predictions: List where each item is either a list of ranked candidate
            strings (e.g., ``['አማርኛ', 'አማረኛ']``) or a single predicted string.
        actual_words: List of ground-truth correct words.
        k: Number of top candidates to inspect (default 1).

    Returns:
        Accuracy as a float in [0.0, 1.0]. Returns 0.0 on empty inputs.

    Raises:
        TypeError: If ``predictions`` or ``actual_words`` are not lists.
        ValueError: If lengths differ or ``k`` < 1.
    """
    if not isinstance(predictions, list) or not isinstance(actual_words, list):
        raise TypeError("predictions and actual_words must be lists.")
    if len(predictions) != len(actual_words):
        raise ValueError("predictions and actual_words must have the same length.")
    _validate_positive_int(k, "k")

    if not actual_words:
        return 0.0

    correct = 0
    for pred, target in zip(predictions, actual_words):
        top_k = _extract_candidates(pred)[:k]
        if target in top_k:
            correct += 1

    return round(correct / len(actual_words), 6)


def calculate_mrr(predictions: list, actual_words: list) -> float:
    """Calculate Mean Reciprocal Rank (MRR) for ranked correction candidates.

    For each error sample, the reciprocal rank is ``1 / rank`` where ``rank``
    is the 1-based position of ``actual_word`` in the ranked candidates list
    (or ``0.0`` if absent).

    Args:
        predictions: List of ranked candidate lists/tuples or single strings.
        actual_words: List of ground-truth correct words.

    Returns:
        MRR score as a float in [0.0, 1.0]. Returns 0.0 on empty inputs.

    Raises:
        TypeError: If ``predictions`` or ``actual_words`` are not lists.
        ValueError: If lengths differ.
    """
    if not isinstance(predictions, list) or not isinstance(actual_words, list):
        raise TypeError("predictions and actual_words must be lists.")
    if len(predictions) != len(actual_words):
        raise ValueError("predictions and actual_words must have the same length.")

    if not actual_words:
        return 0.0

    reciprocal_sum = 0.0
    for pred, target in zip(predictions, actual_words):
        candidates = _extract_candidates(pred)
        try:
            rank = candidates.index(target) + 1
            reciprocal_sum += 1.0 / rank
        except ValueError:
            continue

    return round(reciprocal_sum / len(actual_words), 6)


def calculate_correction_metrics(
    predictions: list,
    actual_words: list,
    k_values: tuple[int, ...] = (1, 3),
) -> dict:
    """Calculate Top-k accuracy for each ``k`` plus Mean Reciprocal Rank (MRR).

    Args:
        predictions: List of ranked candidate lists/tuples or single strings.
        actual_words: List of ground-truth correct words.
        k_values: Non-empty tuple of positive integers (default ``(1, 3)``).

    Returns:
        Dictionary containing ``top_k_accuracy`` mapping and ``mrr``.
    """
    if not k_values:
        raise ValueError("k_values must not be empty.")
    for k in k_values:
        _validate_positive_int(k, "k")

    top_k = {
        f"top_{k}": calculate_top_k_accuracy(predictions, actual_words, k=k)
        for k in k_values
    }
    mrr = calculate_mrr(predictions, actual_words)
    return {"top_k_accuracy": top_k, "mrr": mrr}


def compare_metrics(baseline_results: dict, improved_results: dict) -> dict:
    """Compute metric deltas (``improved - baseline``) for two evaluation dicts.

    Args:
        baseline_results: Result dictionary returned by ``evaluate_system``.
        improved_results: Result dictionary returned by ``evaluate_system``.

    Returns:
        Dictionary with ``detection_deltas``, ``top_k_deltas``, ``mrr_delta``,
        and optional ``latency_delta_ms`` (negative means improved is faster).
    """
    if not isinstance(baseline_results, dict) or not isinstance(improved_results, dict):
        raise TypeError("baseline_results and improved_results must be dictionaries.")

    base_det = baseline_results.get("detection_metrics", {})
    imp_det = improved_results.get("detection_metrics", {})
    detection_keys = [
        key
        for key in ("precision", "recall", "f1", "accuracy")
        if key in base_det or key in imp_det
    ]
    detection_deltas = {
        key: round(float(imp_det.get(key, 0.0)) - float(base_det.get(key, 0.0)), 6)
        for key in detection_keys
    }

    base_top = baseline_results.get("top_k_accuracy", {})
    imp_top = improved_results.get("top_k_accuracy", {})
    all_k_keys = sorted(
        set(base_top.keys()) | set(imp_top.keys()),
        key=lambda name: int(name.split("_")[1]) if "_" in name and name.split("_")[1].isdigit() else 999,
    )
    top_k_deltas = {
        key: round(float(imp_top.get(key, 0.0)) - float(base_top.get(key, 0.0)), 6)
        for key in all_k_keys
    }

    mrr_delta = round(
        float(improved_results.get("mrr", 0.0)) - float(baseline_results.get("mrr", 0.0)),
        6,
    )

    result: dict = {
        "detection_deltas": detection_deltas,
        "top_k_deltas": top_k_deltas,
        "mrr_delta": mrr_delta,
    }

    base_timing = baseline_results.get("timing")
    imp_timing = improved_results.get("timing")
    if isinstance(base_timing, dict) and isinstance(imp_timing, dict):
        result["latency_delta_ms"] = round(
            float(imp_timing.get("avg_ms_per_sample", 0.0))
            - float(base_timing.get("avg_ms_per_sample", 0.0)),
            6,
        )

    return result
