"""Evaluation metrics for spelling error detection and correction accuracy.

Handles empty inputs and division-by-zero edge cases safely.

Owner: Betselot Tigistu (Student ID: UGR/30296/15)
"""

from __future__ import annotations


def calculate_detection_metrics(y_true: list, y_pred: list) -> dict:
    """Calculate precision, recall, F1 score, and confusion counts.

    Args:
        y_true: Ground-truth boolean or binary (0/1) labels where True/1
            indicates an actual spelling error.
        y_pred: Predicted boolean or binary (0/1) labels where True/1
            indicates the checker flagged the word as suspicious.

    Returns:
        Dictionary containing ``precision``, ``recall``, ``f1``,
        ``true_positives``, ``false_positives``, ``false_negatives``,
        ``true_negatives``, and ``total``.

    Raises:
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

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "total": len(y_true),
    }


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
        ValueError: If lengths differ or ``k`` < 1.
    """
    if not isinstance(predictions, list) or not isinstance(actual_words, list):
        raise TypeError("predictions and actual_words must be lists.")
    if len(predictions) != len(actual_words):
        raise ValueError("predictions and actual_words must have the same length.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    if not actual_words:
        return 0.0

    correct = 0
    for pred, target in zip(predictions, actual_words):
        if isinstance(pred, str):
            top_k = [pred] if k >= 1 else []
        elif isinstance(pred, (list, tuple)):
            top_k = list(pred)[:k]
        else:
            top_k = []

        if target in top_k:
            correct += 1

    return round(correct / len(actual_words), 6)
