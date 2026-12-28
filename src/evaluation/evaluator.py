"""System-level evaluation pipeline for synthetic and authentic error datasets.

Owner: Betselot Tigistu (Student ID: UGR/30296/15)
"""

from __future__ import annotations

from src.evaluation.metrics import calculate_detection_metrics, calculate_top_k_accuracy


def _run_checker(checker, text: str) -> list[dict]:
    """Invoke either a callable checker or an object exposing ``check_spelling``."""
    if hasattr(checker, "check_spelling") and callable(checker.check_spelling):
        return checker.check_spelling(text)
    if callable(checker):
        return checker(text)
    raise TypeError("checker must be callable or provide a check_spelling(text) method.")


def evaluate_system(
    test_data: list[dict],
    checker,
    k_values: tuple = (1, 3),
) -> dict:
    """Evaluate a spell checker on a list of test records.

    Each item in ``test_data`` is expected to follow the dataset schema:
    ``correct_word``, ``incorrect_word``, and optional ``context``, ``error_type``,
    ``source``, and ``split``.

    Note: Synthetic and authentic test sets should be passed to separate
    ``evaluate_system`` calls so their performance is reported independently.

    Args:
        test_data: List of test record dictionaries.
        checker: Spell checker instance (with ``check_spelling``) or callable.
        k_values: Tuple of ``k`` values for Top-k accuracy (default ``(1, 3)``).

    Returns:
        Dictionary containing ``num_samples``, ``detection_metrics``, and
        ``top_k_accuracy``.
    """
    if not isinstance(test_data, list):
        raise TypeError("test_data must be a list of dictionaries.")

    if not test_data:
        return {
            "num_samples": 0,
            "num_error_samples": 0,
            "detection_metrics": calculate_detection_metrics([], []),
            "top_k_accuracy": {f"top_{k}": 0.0 for k in k_values},
        }

    y_true: list[bool] = []
    y_pred: list[bool] = []
    predictions: list[list[str]] = []
    actual_words: list[str] = []

    for record in test_data:
        correct_word = str(record.get("correct_word", "")).strip()
        incorrect_word = str(record.get("incorrect_word", "")).strip()
        if not correct_word or not incorrect_word:
            continue

        # If a sentence context is provided, evaluate within that sentence;
        # otherwise evaluate the isolated target word.
        input_text = str(record.get("context") or incorrect_word)
        results = _run_checker(checker, input_text)

        matched = next(
            (item for item in results if item.get("original_word") == incorrect_word),
            results[0] if results else None,
        )

        is_actual_error = correct_word != incorrect_word
        y_true.append(is_actual_error)

        if matched is None:
            y_pred.append(False)
            if is_actual_error:
                predictions.append([])
        else:
            y_pred.append(bool(matched.get("is_suspicious", False)))
            if is_actual_error:
                predictions.append(list(matched.get("candidates", [])))

        if is_actual_error:
            actual_words.append(correct_word)

    detection_metrics = calculate_detection_metrics(y_true, y_pred)
    top_k_accuracy = {
        f"top_{k}": calculate_top_k_accuracy(predictions, actual_words, k=k)
        for k in k_values
    }

    # TODO: Add stratified metric breakdowns by `error_type` (e.g., homophone vs. typo)
    # and by `source` (synthetic vs. authentic) for the final report.
    return {
        "num_samples": len(y_true),
        "num_error_samples": len(actual_words),
        "detection_metrics": detection_metrics,
        "top_k_accuracy": top_k_accuracy,
    }
