"""System-level evaluation pipeline for synthetic and authentic error datasets.

Supports separate evaluation of synthetic and authentic Amharic error sets,
stratified breakdowns by ``error_type`` and ``source``, latency benchmarking,
error example collection, dataset overlap verification, baseline-vs-improved
comparisons, JSON result persistence, and a command-line runner.

Owner: Betselot Tigistu (Student ID: UGR/30296/15)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from src.errors.error_generator import load_error_dataset_csv
from src.evaluation.metrics import (
    calculate_correction_metrics,
    calculate_detection_metrics,
    compare_metrics,
)

DEFAULT_SYNTHETIC_TEST_CSV = Path("data/synthetic/test.csv")
DEFAULT_AUTHENTIC_CSV = Path("data/authentic/authentic_errors.csv")
DEFAULT_DICTIONARY_PATH = Path("data/processed/frequency_dictionary.json")
DEFAULT_HOMOPHONE_RULES_PATH = Path("data/homophones/homophone_pairs.json")
DEFAULT_LM_PATH = Path("data/processed/language_model.json.gz")
DEFAULT_RESULTS_DIR = Path("results")


def _run_checker(checker, text: str) -> list[dict]:
    """Invoke either a callable checker or an object exposing ``check_spelling``."""
    if hasattr(checker, "check_spelling") and callable(checker.check_spelling):
        return checker.check_spelling(text)
    if callable(checker):
        return checker(text)
    raise TypeError("checker must be callable or provide a check_spelling(text) method.")


def _normalize_label(value: object, default: str = "unknown") -> str:
    """Return a clean lowercase string label, or ``default`` when empty."""
    text = str(value).strip() if value is not None else ""
    return text.lower() if text else default


def _compute_group_metrics(
    y_true: list[bool],
    y_pred: list[bool],
    predictions: list[list[str]],
    actual_words: list[str],
    k_values: tuple[int, ...],
) -> dict:
    """Compute detection, Top-k accuracy, and MRR for a group of samples."""
    detection_metrics = calculate_detection_metrics(y_true, y_pred)
    correction_metrics = calculate_correction_metrics(predictions, actual_words, k_values=k_values)
    return {
        "num_samples": len(y_true),
        "num_error_samples": len(actual_words),
        "detection_metrics": detection_metrics,
        "top_k_accuracy": correction_metrics["top_k_accuracy"],
        "mrr": correction_metrics["mrr"],
    }


def load_evaluation_dataset(
    file_path: str | Path,
    split: str | None = None,
    expected_source: str | None = None,
) -> list[dict]:
    """Load an evaluation CSV dataset following the project schema.

    Args:
        file_path: Path to a UTF-8 CSV file containing at least
            ``correct_word``, ``incorrect_word``, ``error_type``, ``source``,
            and ``split``.
        split: Optional split filter (e.g., ``'test'``). Comparison is
            case-insensitive.
        expected_source: Optional source policy check:
            - ``'synthetic'`` keeps only records with ``source == 'synthetic'``.
            - ``'authentic'`` rejects files containing any record explicitly
              labeled ``source == 'synthetic'`` to preserve separate evaluation.

    Returns:
        List of dataset record dictionaries.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If required columns are missing or source separation is violated.
    """
    records = load_error_dataset_csv(str(file_path))

    if expected_source is not None:
        policy = expected_source.strip().lower()
        if policy == "synthetic":
            records = [
                row for row in records if _normalize_label(row.get("source")) == "synthetic"
            ]
        elif policy == "authentic":
            synthetic_count = sum(
                1 for row in records if _normalize_label(row.get("source")) == "synthetic"
            )
            if synthetic_count > 0:
                raise ValueError(
                    f"Authentic dataset '{file_path}' contains {synthetic_count} record(s) "
                    "labeled source='synthetic'. Keep synthetic and authentic data separate."
                )

    if split is not None:
        target_split = split.strip().lower()
        records = [
            row for row in records if _normalize_label(row.get("split")) == target_split
        ]

    return records


def check_dataset_overlap(dataset_a: list[dict], dataset_b: list[dict]) -> dict:
    """Check whether two evaluation datasets share any words.

    Useful for verifying zero leakage between synthetic train/test splits or
    between synthetic and authentic datasets before evaluation.

    Args:
        dataset_a: First list of dataset records.
        dataset_b: Second list of dataset records.

    Returns:
        Dictionary with ``has_overlap``, ``shared_correct_words``,
        ``shared_incorrect_words``, and ``shared_any_words``.
    """
    correct_a = {str(r.get("correct_word", "")).strip() for r in dataset_a} - {""}
    correct_b = {str(r.get("correct_word", "")).strip() for r in dataset_b} - {""}
    incorrect_a = {str(r.get("incorrect_word", "")).strip() for r in dataset_a} - {""}
    incorrect_b = {str(r.get("incorrect_word", "")).strip() for r in dataset_b} - {""}

    shared_correct = sorted(correct_a & correct_b)
    shared_incorrect = sorted(incorrect_a & incorrect_b)
    shared_any = sorted((correct_a | incorrect_a) & (correct_b | incorrect_b))

    return {
        "has_overlap": bool(shared_any),
        "shared_correct_words": shared_correct,
        "shared_incorrect_words": shared_incorrect,
        "shared_any_words": shared_any,
    }


def evaluate_system(
    test_data: list[dict],
    checker,
    k_values: tuple[int, ...] = (1, 3),
    dataset_name: str | None = None,
    max_error_examples: int = 20,
) -> dict:
    """Evaluate a spell checker on a list of test records.

    Each item in ``test_data`` is expected to follow the dataset schema:
    ``correct_word``, ``incorrect_word``, and optional ``context``, ``error_type``,
    ``source``, and ``split``.

    Note: Synthetic and authentic test sets must be passed to separate
    ``evaluate_system`` calls (or via :func:`evaluate_synthetic_and_authentic`)
    so their performance is reported independently.

    Args:
        test_data: List of test record dictionaries.
        checker: Spell checker instance (with ``check_spelling``) or callable.
        k_values: Tuple of ``k`` values for Top-k accuracy (default ``(1, 3)``).
        dataset_name: Optional label (e.g., ``'synthetic'`` or ``'authentic'``).
        max_error_examples: Maximum number of error analysis examples to store.

    Returns:
        Dictionary containing ``dataset_name``, ``num_samples``,
        ``num_error_samples``, ``num_valid_samples``, ``skipped_samples``,
        ``detection_metrics``, ``top_k_accuracy``, ``mrr``, ``by_error_type``,
        ``by_source``, ``timing``, and ``error_examples``.
    """
    if not isinstance(test_data, list):
        raise TypeError("test_data must be a list of dictionaries.")
    if not k_values:
        raise ValueError("k_values must not be empty.")
    if max_error_examples < 0:
        raise ValueError("max_error_examples must be non-negative.")

    if not test_data:
        return {
            "dataset_name": dataset_name,
            "num_samples": 0,
            "num_error_samples": 0,
            "num_valid_samples": 0,
            "skipped_samples": 0,
            "detection_metrics": calculate_detection_metrics([], []),
            "top_k_accuracy": {f"top_{k}": 0.0 for k in k_values},
            "mrr": 0.0,
            "by_error_type": {},
            "by_source": {},
            "timing": {
                "total_seconds": 0.0,
                "avg_ms_per_sample": 0.0,
                "samples_per_second": 0.0,
            },
            "error_examples": [],
        }

    y_true: list[bool] = []
    y_pred: list[bool] = []
    predictions: list[list[str]] = []
    actual_words: list[str] = []
    error_examples: list[dict] = []
    skipped_samples = 0

    type_buckets: dict[str, tuple[list[bool], list[bool], list[list[str]], list[str]]] = (
        defaultdict(lambda: ([], [], [], []))
    )
    source_buckets: dict[str, tuple[list[bool], list[bool], list[list[str]], list[str]]] = (
        defaultdict(lambda: ([], [], [], []))
    )

    start_time = time.perf_counter()

    for record in test_data:
        if not isinstance(record, dict):
            skipped_samples += 1
            continue

        correct_word = str(record.get("correct_word", "")).strip()
        incorrect_word = str(record.get("incorrect_word", "")).strip()
        if not correct_word or not incorrect_word:
            skipped_samples += 1
            continue

        context_raw = record.get("context")
        context = str(context_raw).strip() if context_raw is not None else ""
        error_type = _normalize_label(record.get("error_type"))
        source = _normalize_label(record.get("source"))

        # If a sentence context is provided, evaluate within that sentence;
        # otherwise evaluate the isolated target word.
        input_text = context if context else incorrect_word
        results = _run_checker(checker, input_text)

        matched = next(
            (item for item in results if item.get("original_word") == incorrect_word),
            results[0] if (len(results) == 1 and not context) else None,
        )

        is_actual_error = correct_word != incorrect_word
        predicted_suspicious = (
            bool(matched.get("is_suspicious", False)) if matched is not None else False
        )
        candidates = list(matched.get("candidates", [])) if matched is not None else []

        y_true.append(is_actual_error)
        y_pred.append(predicted_suspicious)

        t_true, t_pred, t_preds, t_actual = type_buckets[error_type]
        t_true.append(is_actual_error)
        t_pred.append(predicted_suspicious)

        s_true, s_pred, s_preds, s_actual = source_buckets[source]
        s_true.append(is_actual_error)
        s_pred.append(predicted_suspicious)

        if is_actual_error:
            predictions.append(candidates)
            actual_words.append(correct_word)
            t_preds.append(candidates)
            t_actual.append(correct_word)
            s_preds.append(candidates)
            s_actual.append(correct_word)

        if len(error_examples) < max_error_examples:
            category: str | None = None
            if is_actual_error and not predicted_suspicious:
                category = "false_negative"
            elif not is_actual_error and predicted_suspicious:
                category = "false_positive"
            elif is_actual_error and correct_word not in candidates[:3]:
                category = "missed_top_3"
            elif is_actual_error and (not candidates or candidates[0] != correct_word):
                category = "missed_top_1"

            if category is not None:
                error_examples.append(
                    {
                        "category": category,
                        "correct_word": correct_word,
                        "incorrect_word": incorrect_word,
                        "error_type": error_type,
                        "source": source,
                        "context": context,
                        "predicted_suspicious": predicted_suspicious,
                        "candidates": candidates[:3],
                    }
                )

    elapsed = max(time.perf_counter() - start_time, 0.0)
    num_samples = len(y_true)
    avg_ms = (elapsed / num_samples * 1000.0) if num_samples > 0 else 0.0
    sps = (num_samples / elapsed) if elapsed > 0 and num_samples > 0 else 0.0

    overall = _compute_group_metrics(y_true, y_pred, predictions, actual_words, k_values)

    by_error_type = {
        label: _compute_group_metrics(vals[0], vals[1], vals[2], vals[3], k_values)
        for label, vals in sorted(type_buckets.items())
    }
    by_source = {
        label: _compute_group_metrics(vals[0], vals[1], vals[2], vals[3], k_values)
        for label, vals in sorted(source_buckets.items())
    }

    return {
        "dataset_name": dataset_name,
        "num_samples": overall["num_samples"],
        "num_error_samples": overall["num_error_samples"],
        "num_valid_samples": num_samples - len(actual_words),
        "skipped_samples": skipped_samples,
        "detection_metrics": overall["detection_metrics"],
        "top_k_accuracy": overall["top_k_accuracy"],
        "mrr": overall["mrr"],
        "by_error_type": by_error_type,
        "by_source": by_source,
        "timing": {
            "total_seconds": round(elapsed, 6),
            "avg_ms_per_sample": round(avg_ms, 4),
            "samples_per_second": round(sps, 2),
        },
        "error_examples": error_examples,
    }


def evaluate_synthetic_and_authentic(
    checker,
    synthetic_data: list[dict] | None = None,
    authentic_data: list[dict] | None = None,
    k_values: tuple[int, ...] = (1, 3),
    max_error_examples: int = 20,
) -> dict:
    """Evaluate synthetic and authentic error datasets strictly separately.

    Args:
        checker: Spell checker instance or callable.
        synthetic_data: Optional list of synthetic test records.
        authentic_data: Optional list of authentic human-error test records.
        k_values: Tuple of ``k`` values for Top-k accuracy.
        max_error_examples: Maximum error examples retained per dataset.

    Returns:
        Dictionary ``{"synthetic": result_or_none, "authentic": result_or_none}``.

    Raises:
        ValueError: If ``authentic_data`` contains records labeled ``source='synthetic'``.
    """
    if authentic_data is not None:
        synthetic_in_authentic = sum(
            1
            for row in authentic_data
            if isinstance(row, dict) and _normalize_label(row.get("source")) == "synthetic"
        )
        if synthetic_in_authentic > 0:
            raise ValueError(
                f"authentic_data contains {synthetic_in_authentic} record(s) labeled "
                "source='synthetic'. Synthetic and authentic errors must be evaluated separately."
            )

    synthetic_results = (
        evaluate_system(
            synthetic_data,
            checker,
            k_values=k_values,
            dataset_name="synthetic",
            max_error_examples=max_error_examples,
        )
        if synthetic_data is not None
        else None
    )
    authentic_results = (
        evaluate_system(
            authentic_data,
            checker,
            k_values=k_values,
            dataset_name="authentic",
            max_error_examples=max_error_examples,
        )
        if authentic_data is not None
        else None
    )

    return {
        "synthetic": synthetic_results,
        "authentic": authentic_results,
    }


def compare_systems(
    test_data: list[dict],
    baseline_checker,
    improved_checker,
    k_values: tuple[int, ...] = (1, 3),
    dataset_name: str | None = None,
    max_error_examples: int = 20,
) -> dict:
    """Evaluate baseline and improved checkers on identical test data.

    Args:
        test_data: List of test record dictionaries.
        baseline_checker: Baseline spell checker instance or callable.
        improved_checker: Context-aware spell checker instance or callable.
        k_values: Tuple of ``k`` values for Top-k accuracy.
        dataset_name: Optional label (e.g., ``'synthetic'`` or ``'authentic'``).
        max_error_examples: Maximum error examples retained per system.

    Returns:
        Dictionary containing ``dataset_name``, ``baseline``, ``improved``,
        ``deltas``, and ``per_error_type_deltas``.
    """
    baseline_results = evaluate_system(
        test_data,
        baseline_checker,
        k_values=k_values,
        dataset_name=dataset_name,
        max_error_examples=max_error_examples,
    )
    improved_results = evaluate_system(
        test_data,
        improved_checker,
        k_values=k_values,
        dataset_name=dataset_name,
        max_error_examples=max_error_examples,
    )

    deltas = compare_metrics(baseline_results, improved_results)

    base_types = baseline_results.get("by_error_type", {})
    imp_types = improved_results.get("by_error_type", {})
    per_error_type_deltas = {
        error_type: compare_metrics(
            base_types.get(error_type, {}),
            imp_types.get(error_type, {}),
        )
        for error_type in sorted(set(base_types) | set(imp_types))
    }

    return {
        "dataset_name": dataset_name,
        "baseline": baseline_results,
        "improved": improved_results,
        "deltas": deltas,
        "per_error_type_deltas": per_error_type_deltas,
    }


def save_evaluation_results(results: dict, output_path: str | Path) -> Path:
    """Persist evaluation results dictionary as UTF-8 JSON."""
    if not isinstance(results, dict):
        raise TypeError("results must be a dictionary.")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return destination


def _configure_utf8_stdout() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")


def _load_optional_language_model(lm_path: Path) -> dict:
    """Load either a ``.json.gz`` or plain ``.json`` n-gram language model."""
    if not lm_path.is_file():
        return {}
    if lm_path.suffix == ".gz":
        from src.context.language_model import load_language_model

        return load_language_model(lm_path)
    from src.integration import load_language_model as load_json_lm

    return load_json_lm(lm_path)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: evaluate Baseline vs. Improved on separate test sets."""
    from src.context.context_ranker import ContextRanker
    from src.data.frequency_dictionary import load_frequency_dictionary
    from src.errors.homophone_rules import load_homophone_rules
    from src.evaluation.report_generator import (
        generate_comparison_chart,
        generate_error_type_chart,
        generate_latency_chart,
        generate_report,
        generate_synthetic_authentic_chart,
    )
    from src.spellchecker.spell_checker import BaselineSpellChecker

    parser = argparse.ArgumentParser(
        description="Evaluate Baseline vs. Context-Aware Amharic spell checkers."
    )
    parser.add_argument(
        "--dictionary",
        default=str(DEFAULT_DICTIONARY_PATH),
        help="Path to the processed JSON frequency dictionary.",
    )
    parser.add_argument(
        "--rules",
        default=str(DEFAULT_HOMOPHONE_RULES_PATH),
        help="Path to homophone confusion rules JSON.",
    )
    parser.add_argument(
        "--language-model",
        default=str(DEFAULT_LM_PATH),
        help="Path to trained n-gram language model (.json.gz or .json).",
    )
    parser.add_argument(
        "--synthetic-csv",
        default=str(DEFAULT_SYNTHETIC_TEST_CSV),
        help="Path to synthetic test CSV file.",
    )
    parser.add_argument(
        "--authentic-csv",
        default=str(DEFAULT_AUTHENTIC_CSV),
        help="Path to authentic human-error CSV file (evaluated separately).",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Optional split filter applied when loading CSVs (e.g., 'test').",
    )
    parser.add_argument(
        "--max-distance",
        type=int,
        default=2,
        help="Maximum edit distance for candidate generation (default: 2).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of suggestions returned per word (default: 3).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on samples per dataset for quick benchmarks.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory to write JSON metrics, Markdown report, and charts.",
    )
    args = parser.parse_args(argv)

    _configure_utf8_stdout()

    dict_path = Path(args.dictionary)
    if not dict_path.is_file():
        parser.error(
            f"Frequency dictionary not found at {dict_path}. "
            "Build it with `python -m src.data.frequency_dictionary` or pass --dictionary."
        )

    dictionary = load_frequency_dictionary(str(dict_path))
    rules_path = Path(args.rules)
    confusion_rules = load_homophone_rules(str(rules_path)) if rules_path.is_file() else {}
    language_model = _load_optional_language_model(Path(args.language_model))

    baseline_checker = BaselineSpellChecker(
        dictionary=dictionary,
        max_distance=args.max_distance,
        top_k=args.top_k,
    )
    improved_checker = ContextRanker(
        dictionary=dictionary,
        language_model=language_model,
        confusion_rules=confusion_rules,
        max_distance=float(args.max_distance),
        top_k=args.top_k,
    )

    synthetic_path = Path(args.synthetic_csv)
    authentic_path = Path(args.authentic_csv)

    synthetic_data: list[dict] | None = None
    authentic_data: list[dict] | None = None

    if synthetic_path.is_file():
        synthetic_data = load_evaluation_dataset(
            synthetic_path, split=args.split, expected_source="synthetic"
        )
        if args.max_samples is not None:
            synthetic_data = synthetic_data[: args.max_samples]

    if authentic_path.is_file():
        authentic_data = load_evaluation_dataset(
            authentic_path, split=args.split, expected_source="authentic"
        )
        if args.max_samples is not None:
            authentic_data = authentic_data[: args.max_samples]

    if synthetic_data is None and authentic_data is None:
        parser.error(
            f"Neither synthetic CSV ({synthetic_path}) nor authentic CSV ({authentic_path}) "
            "was found. Provide at least one dataset to evaluate."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    combined: dict[str, dict | None] = {
        "synthetic": None,
        "authentic": None,
    }

    if synthetic_data is not None:
        print(f"Evaluating on synthetic dataset ({len(synthetic_data)} samples)...")
        combined["synthetic"] = compare_systems(
            synthetic_data,
            baseline_checker,
            improved_checker,
            dataset_name="synthetic",
        )
        generate_comparison_chart(
            combined["synthetic"]["baseline"],
            combined["synthetic"]["improved"],
            str(output_dir / "synthetic_comparison.png"),
            title="Synthetic Errors: Baseline vs. Context-Aware",
        )
        if combined["synthetic"]["baseline"].get("by_error_type"):
            generate_error_type_chart(
                combined["synthetic"]["baseline"],
                combined["synthetic"]["improved"],
                str(output_dir / "synthetic_by_error_type.png"),
                metric="top_1",
            )
        generate_latency_chart(
            combined["synthetic"]["baseline"],
            combined["synthetic"]["improved"],
            str(output_dir / "synthetic_latency.png"),
        )

    if authentic_data is not None:
        print(f"Evaluating on authentic dataset ({len(authentic_data)} samples)...")
        combined["authentic"] = compare_systems(
            authentic_data,
            baseline_checker,
            improved_checker,
            dataset_name="authentic",
        )
        generate_comparison_chart(
            combined["authentic"]["baseline"],
            combined["authentic"]["improved"],
            str(output_dir / "authentic_comparison.png"),
            title="Authentic Errors: Baseline vs. Context-Aware",
        )
    else:
        print(
            f"Note: No authentic dataset found at {authentic_path}. "
            "Collect authentic errors with permission and re-run to populate authentic metrics."
        )

    generate_synthetic_authentic_chart(
        combined["synthetic"],
        combined["authentic"],
        str(output_dir / "synthetic_vs_authentic.png"),
    )

    json_path = save_evaluation_results(combined, output_dir / "evaluation_results.json")
    report_path = output_dir / "evaluation_report.md"
    generate_report(combined, output_path=str(report_path))

    print(f"Saved evaluation JSON to: {json_path}")
    print(f"Saved evaluation report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
