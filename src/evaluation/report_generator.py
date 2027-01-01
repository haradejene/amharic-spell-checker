"""Evaluation report formatting and comparison chart generation.

Produces Markdown evaluation reports for single runs, Baseline-vs-Improved
comparisons, and side-by-side Synthetic-vs-Authentic summaries (including
stratified breakdowns by ``error_type`` and ``source``, latency stats, and
qualitative error examples). Also generates Matplotlib PNG charts for reports.

Owner: Betselot Tigistu (Student ID: UGR/30296/15)
"""

from __future__ import annotations

from pathlib import Path


def _format_signed_delta(value: float) -> str:
    """Format a metric delta with an explicit sign."""
    if value > 0:
        return f"+{value:.4f}"
    return f"{value:.4f}"


def _format_single_run_sections(results: dict, heading_level: str = "##") -> list[str]:
    """Render detailed Markdown sections for one ``evaluate_system`` dictionary."""
    detection = results.get("detection_metrics", {})
    top_k = results.get("top_k_accuracy", {})
    timing = results.get("timing")
    by_error_type = results.get("by_error_type", {})
    by_source = results.get("by_source", {})
    error_examples = results.get("error_examples", [])

    lines = [
        f"- **Samples evaluated:** {results.get('num_samples', 0)}",
    ]
    if "num_error_samples" in results:
        lines.append(f"- **Error samples:** {results.get('num_error_samples', 0)}")
    if "num_valid_samples" in results:
        lines.append(f"- **Valid (control) samples:** {results.get('num_valid_samples', 0)}")
    if results.get("skipped_samples"):
        lines.append(f"- **Skipped incomplete samples:** {results.get('skipped_samples', 0)}")

    lines.extend(
        [
            f"- **Detection Precision:** {detection.get('precision', 0.0):.4f}",
            f"- **Detection Recall:** {detection.get('recall', 0.0):.4f}",
            f"- **Detection F1:** {detection.get('f1', 0.0):.4f}",
        ]
    )
    if "accuracy" in detection:
        lines.append(f"- **Detection Accuracy:** {detection.get('accuracy', 0.0):.4f}")

    for k_name, acc in top_k.items():
        lines.append(f"- **{k_name.upper()} Accuracy:** {acc:.4f}")
    if "mrr" in results:
        lines.append(f"- **MRR:** {results.get('mrr', 0.0):.4f}")

    if any(key in detection for key in ("true_positives", "false_positives", "false_negatives", "true_negatives")):
        lines.extend(
            [
                "",
                f"{heading_level} Confusion Matrix",
                "",
                "| Metric | Count |",
                "|---|---|",
                f"| True Positives (TP) | {detection.get('true_positives', 0)} |",
                f"| False Positives (FP) | {detection.get('false_positives', 0)} |",
                f"| False Negatives (FN) | {detection.get('false_negatives', 0)} |",
                f"| True Negatives (TN) | {detection.get('true_negatives', 0)} |",
            ]
        )

    if isinstance(timing, dict):
        lines.extend(
            [
                "",
                f"{heading_level} Performance / Latency",
                "",
                f"- **Total runtime:** {timing.get('total_seconds', 0.0):.4f} s",
                f"- **Average latency:** {timing.get('avg_ms_per_sample', 0.0):.4f} ms/sample",
                f"- **Throughput:** {timing.get('samples_per_second', 0.0):.2f} samples/s",
            ]
        )

    if by_error_type:
        lines.extend(
            [
                "",
                f"{heading_level} Breakdown by Error Type",
                "",
                "| Error Type | Samples | Precision | Recall | F1 | Top-1 | Top-3 | MRR |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for error_type, bucket in by_error_type.items():
            b_det = bucket.get("detection_metrics", {})
            b_top = bucket.get("top_k_accuracy", {})
            lines.append(
                f"| {error_type} | {bucket.get('num_samples', 0)} | "
                f"{b_det.get('precision', 0.0):.4f} | {b_det.get('recall', 0.0):.4f} | "
                f"{b_det.get('f1', 0.0):.4f} | {b_top.get('top_1', 0.0):.4f} | "
                f"{b_top.get('top_3', 0.0):.4f} | {bucket.get('mrr', 0.0):.4f} |"
            )

    if by_source:
        lines.extend(
            [
                "",
                f"{heading_level} Breakdown by Source",
                "",
                "| Source | Samples | Precision | Recall | F1 | Top-1 | Top-3 | MRR |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for source, bucket in by_source.items():
            b_det = bucket.get("detection_metrics", {})
            b_top = bucket.get("top_k_accuracy", {})
            lines.append(
                f"| {source} | {bucket.get('num_samples', 0)} | "
                f"{b_det.get('precision', 0.0):.4f} | {b_det.get('recall', 0.0):.4f} | "
                f"{b_det.get('f1', 0.0):.4f} | {b_top.get('top_1', 0.0):.4f} | "
                f"{b_top.get('top_3', 0.0):.4f} | {bucket.get('mrr', 0.0):.4f} |"
            )

    if error_examples:
        lines.extend(
            [
                "",
                f"{heading_level} Error Analysis Samples",
                "",
                "| Category | Error Type | Input Word | Expected | Top-3 Candidates |",
                "|---|---|---|---|---|",
            ]
        )
        for example in error_examples[:10]:
            cands = ", ".join(example.get("candidates", [])) or "*(none)*"
            lines.append(
                f"| {example.get('category', '')} | {example.get('error_type', '')} | "
                f"`{example.get('incorrect_word', '')}` | `{example.get('correct_word', '')}` | "
                f"{cands} |"
            )

    return lines


def _format_comparison_sections(comparison: dict, heading_level: str = "##") -> list[str]:
    """Render side-by-side Baseline vs. Improved Markdown tables with deltas."""
    baseline = comparison.get("baseline", {})
    improved = comparison.get("improved", {})
    base_det = baseline.get("detection_metrics", {})
    imp_det = improved.get("detection_metrics", {})
    base_top = baseline.get("top_k_accuracy", {})
    imp_top = improved.get("top_k_accuracy", {})

    lines = [
        f"- **Samples evaluated:** {baseline.get('num_samples', 0)}",
        "",
        "| Metric | Baseline | Improved | Delta (Imp - Base) |",
        "|---|---|---|---|",
    ]

    for key, label in (
        ("precision", "Detection Precision"),
        ("recall", "Detection Recall"),
        ("f1", "Detection F1"),
        ("accuracy", "Detection Accuracy"),
    ):
        b_val = float(base_det.get(key, 0.0))
        i_val = float(imp_det.get(key, 0.0))
        lines.append(f"| {label} | {b_val:.4f} | {i_val:.4f} | {_format_signed_delta(i_val - b_val)} |")

    all_k_keys = sorted(
        set(base_top.keys()) | set(imp_top.keys()),
        key=lambda name: int(name.split("_")[1]) if "_" in name and name.split("_")[1].isdigit() else 999,
    )
    for k_key in all_k_keys:
        b_val = float(base_top.get(k_key, 0.0))
        i_val = float(imp_top.get(k_key, 0.0))
        lines.append(
            f"| {k_key.upper()} Accuracy | {b_val:.4f} | {i_val:.4f} | "
            f"{_format_signed_delta(i_val - b_val)} |"
        )

    b_mrr = float(baseline.get("mrr", 0.0))
    i_mrr = float(improved.get("mrr", 0.0))
    lines.append(f"| MRR | {b_mrr:.4f} | {i_mrr:.4f} | {_format_signed_delta(i_mrr - b_mrr)} |")

    base_timing = baseline.get("timing")
    imp_timing = improved.get("timing")
    if isinstance(base_timing, dict) and isinstance(imp_timing, dict):
        b_ms = float(base_timing.get("avg_ms_per_sample", 0.0))
        i_ms = float(imp_timing.get("avg_ms_per_sample", 0.0))
        lines.append(
            f"| Latency (ms/sample) | {b_ms:.4f} | {i_ms:.4f} | {_format_signed_delta(i_ms - b_ms)} |"
        )

    base_types = baseline.get("by_error_type", {})
    imp_types = improved.get("by_error_type", {})
    all_types = sorted(set(base_types) | set(imp_types))
    if all_types:
        lines.extend(
            [
                "",
                f"{heading_level} Per-Error-Type Comparison (Top-1 / Top-3 / Recall)",
                "",
                "| Error Type | Samples | Base Top-1 | Imp Top-1 | Base Top-3 | Imp Top-3 | Base Recall | Imp Recall |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for error_type in all_types:
            b_entry = base_types.get(error_type, {})
            i_entry = imp_types.get(error_type, {})
            bt = b_entry.get("top_k_accuracy", {})
            it = i_entry.get("top_k_accuracy", {})
            bd = b_entry.get("detection_metrics", {})
            id_ = i_entry.get("detection_metrics", {})
            lines.append(
                f"| {error_type} | {b_entry.get('num_samples', i_entry.get('num_samples', 0))} | "
                f"{bt.get('top_1', 0.0):.4f} | {it.get('top_1', 0.0):.4f} | "
                f"{bt.get('top_3', 0.0):.4f} | {it.get('top_3', 0.0):.4f} | "
                f"{bd.get('recall', 0.0):.4f} | {id_.get('recall', 0.0):.4f} |"
            )

    return lines


def generate_report(results: dict, output_path: str | None = None) -> str:
    """Format evaluation metrics into a human-readable Markdown report.

    Supports three input shapes:
    1. A single result dictionary returned by :func:`evaluate_system`.
    2. A comparison dictionary returned by :func:`compare_systems` (containing
       ``baseline`` and ``improved`` keys).
    3. A combined Synthetic vs. Authentic dictionary containing ``synthetic``
       and/or ``authentic`` keys (each holding either a single evaluation dict,
       a comparison dict, or ``None``).

    Args:
        results: Evaluation result dictionary.
        output_path: Optional file path to save the Markdown report.

    Returns:
        Formatted Markdown report string.

    Raises:
        TypeError: If ``results`` is not a dictionary.
    """
    if not isinstance(results, dict):
        raise TypeError("results must be a dictionary.")

    lines = ["# Evaluation Report", ""]

    if "synthetic" in results or "authentic" in results:
        lines.append(
            "Synthetic and authentic Amharic error datasets are evaluated "
            "**separately** so real-world performance is measured without synthetic bias."
        )
        lines.append("")

        for key, title in (
            ("synthetic", "Synthetic Error Dataset"),
            ("authentic", "Authentic Error Dataset"),
        ):
            payload = results.get(key)
            lines.append(f"## {title}")
            lines.append("")
            if payload is None:
                if key == "authentic":
                    lines.append(
                        "*Pending collection: No authentic error dataset was evaluated. "
                        "Authentic errors must be collected with permission and placed in "
                        "`data/authentic/`.*"
                    )
                else:
                    lines.append("*No synthetic error dataset was evaluated.*")
                lines.append("")
                continue

            if "baseline" in payload and "improved" in payload:
                lines.extend(_format_comparison_sections(payload, heading_level="###"))
            else:
                lines.extend(_format_single_run_sections(payload, heading_level="###"))
            lines.append("")

        # Compact side-by-side summary table when both datasets are evaluated.
        syn = results.get("synthetic")
        auth = results.get("authentic")
        if syn is not None and auth is not None:
            syn_target = syn["improved"] if ("baseline" in syn and "improved" in syn) else syn
            auth_target = auth["improved"] if ("baseline" in auth and "improved" in auth) else auth
            lines.extend(
                [
                    "## Synthetic vs. Authentic Summary",
                    "",
                    "| Metric | Synthetic | Authentic |",
                    "|---|---|---|",
                    f"| Samples | {syn_target.get('num_samples', 0)} | {auth_target.get('num_samples', 0)} |",
                    (
                        f"| Detection Precision | {syn_target.get('detection_metrics', {}).get('precision', 0.0):.4f} | "
                        f"{auth_target.get('detection_metrics', {}).get('precision', 0.0):.4f} |"
                    ),
                    (
                        f"| Detection Recall | {syn_target.get('detection_metrics', {}).get('recall', 0.0):.4f} | "
                        f"{auth_target.get('detection_metrics', {}).get('recall', 0.0):.4f} |"
                    ),
                    (
                        f"| Detection F1 | {syn_target.get('detection_metrics', {}).get('f1', 0.0):.4f} | "
                        f"{auth_target.get('detection_metrics', {}).get('f1', 0.0):.4f} |"
                    ),
                    (
                        f"| Top-1 Accuracy | {syn_target.get('top_k_accuracy', {}).get('top_1', 0.0):.4f} | "
                        f"{auth_target.get('top_k_accuracy', {}).get('top_1', 0.0):.4f} |"
                    ),
                    (
                        f"| Top-3 Accuracy | {syn_target.get('top_k_accuracy', {}).get('top_3', 0.0):.4f} | "
                        f"{auth_target.get('top_k_accuracy', {}).get('top_3', 0.0):.4f} |"
                    ),
                    f"| MRR | {syn_target.get('mrr', 0.0):.4f} | {auth_target.get('mrr', 0.0):.4f} |",
                ]
            )
    elif "baseline" in results and "improved" in results:
        dataset_name = results.get("dataset_name")
        if dataset_name:
            lines.append(f"**Dataset:** `{dataset_name}`")
            lines.append("")
        lines.extend(_format_comparison_sections(results, heading_level="##"))
    else:
        dataset_name = results.get("dataset_name")
        if dataset_name:
            lines.append(f"**Dataset:** `{dataset_name}`")
            lines.append("")
        lines.extend(_format_single_run_sections(results, heading_level="##"))

    report_text = "\n".join(lines).rstrip() + "\n"

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report_text, encoding="utf-8")

    return report_text


def _extract_comparison_series(
    baseline_results: dict,
    improved_results: dict,
) -> tuple[list[str], list[float], list[float]]:
    """Extract aligned metric labels and score vectors for plotting."""
    base_det = baseline_results.get("detection_metrics", {})
    base_top = baseline_results.get("top_k_accuracy", {})
    imp_det = improved_results.get("detection_metrics", {})
    imp_top = improved_results.get("top_k_accuracy", {})

    labels = ["Precision", "Recall", "F1", "Top-1", "Top-3"]
    baseline_scores = [
        float(base_det.get("precision", 0.0)),
        float(base_det.get("recall", 0.0)),
        float(base_det.get("f1", 0.0)),
        float(base_top.get("top_1", 0.0)),
        float(base_top.get("top_3", 0.0)),
    ]
    improved_scores = [
        float(imp_det.get("precision", 0.0)),
        float(imp_det.get("recall", 0.0)),
        float(imp_det.get("f1", 0.0)),
        float(imp_top.get("top_1", 0.0)),
        float(imp_top.get("top_3", 0.0)),
    ]

    if "mrr" in baseline_results or "mrr" in improved_results:
        labels.append("MRR")
        baseline_scores.append(float(baseline_results.get("mrr", 0.0)))
        improved_scores.append(float(improved_results.get("mrr", 0.0)))

    return labels, baseline_scores, improved_scores


def _annotate_bars(ax, bars) -> None:
    """Place compact value labels above plotted bars."""
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def _save_figure(fig, output_path: str) -> str:
    """Save a Matplotlib figure safely and close it."""
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def generate_comparison_chart(
    baseline_results: dict,
    improved_results: dict,
    output_path: str,
    title: str | None = None,
) -> str:
    """Generate a bar chart comparing baseline and improved spell-checker metrics.

    Args:
        baseline_results: Evaluation dictionary for the baseline spell checker.
        improved_results: Evaluation dictionary for the context-aware checker.
        output_path: Destination image path (e.g., ``results/comparison.png``).
        title: Optional chart title override.

    Returns:
        Path string where the chart was saved.
    """
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, baseline_scores, improved_scores = _extract_comparison_series(
        baseline_results, improved_results
    )

    x_positions = list(range(len(labels)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    base_bars = ax.bar(
        [x - width / 2 for x in x_positions], baseline_scores, width, label="Baseline"
    )
    imp_bars = ax.bar(
        [x + width / 2 for x in x_positions], improved_scores, width, label="Improved"
    )
    _annotate_bars(ax, base_bars)
    _annotate_bars(ax, imp_bars)

    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.12)
    ax.set_title(title or "Baseline vs. Context-Aware Amharic Spell Checker")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()

    return _save_figure(fig, output_path)


def generate_synthetic_authentic_chart(
    synthetic_comparison: dict | None,
    authentic_comparison: dict | None,
    output_path: str,
) -> str:
    """Generate separate side-by-side subplots for synthetic vs. authentic datasets.

    Each input may be a dictionary returned by :func:`compare_systems` (with
    ``baseline`` and ``improved`` keys) or ``None`` if that dataset has not yet
    been evaluated.

    Args:
        synthetic_comparison: Comparison results on synthetic test data.
        authentic_comparison: Comparison results on authentic human-error data.
        output_path: Destination image path.

    Returns:
        Path string where the chart was saved.
    """
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")
    if synthetic_comparison is None and authentic_comparison is None:
        raise ValueError("At least one of synthetic_comparison or authentic_comparison must be provided.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    panels = (
        (axes[0], "Synthetic Errors", synthetic_comparison),
        (axes[1], "Authentic Errors", authentic_comparison),
    )

    for ax, panel_title, payload in panels:
        ax.set_title(panel_title)
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

        if payload is None:
            ax.text(
                0.5,
                0.5,
                "No data evaluated yet\n(collect with permission)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=10,
                color="gray",
            )
            ax.set_xticks([])
            continue

        baseline = payload.get("baseline", payload)
        improved = payload.get("improved")
        if improved is not None:
            labels, base_scores, imp_scores = _extract_comparison_series(baseline, improved)
            x_positions = list(range(len(labels)))
            width = 0.35
            base_bars = ax.bar(
                [x - width / 2 for x in x_positions], base_scores, width, label="Baseline"
            )
            imp_bars = ax.bar(
                [x + width / 2 for x in x_positions], imp_scores, width, label="Improved"
            )
            _annotate_bars(ax, base_bars)
            _annotate_bars(ax, imp_bars)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(labels)
            ax.legend()
        else:
            labels, base_scores, _ = _extract_comparison_series(baseline, baseline)
            x_positions = list(range(len(labels)))
            bars = ax.bar(x_positions, base_scores, 0.5, label="System")
            _annotate_bars(ax, bars)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(labels)
            ax.legend()

    axes[0].set_ylabel("Score")
    fig.suptitle("Amharic Spell Checker: Synthetic vs. Authentic Evaluation")
    fig.tight_layout()

    return _save_figure(fig, output_path)


def generate_error_type_chart(
    baseline_results: dict,
    improved_results: dict,
    output_path: str,
    metric: str = "top_1",
) -> str:
    """Generate a grouped bar chart comparing Baseline vs. Improved by error type.

    Args:
        baseline_results: Evaluation dictionary for the baseline spell checker.
        improved_results: Evaluation dictionary for the improved spell checker.
        output_path: Destination image path.
        metric: Metric to plot per error type: ``'top_1'``, ``'top_3'``,
            ``'mrr'``, ``'recall'``, ``'precision'``, or ``'f1'``.

    Returns:
        Path string where the chart was saved.
    """
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")

    valid_metrics = {"top_1", "top_3", "mrr", "recall", "precision", "f1"}
    if metric not in valid_metrics:
        raise ValueError(f"Unsupported metric '{metric}'. Choose one of {sorted(valid_metrics)}.")

    base_types = baseline_results.get("by_error_type", {})
    imp_types = improved_results.get("by_error_type", {})
    error_types = sorted(set(base_types) | set(imp_types))
    if not error_types:
        raise ValueError("No stratified by_error_type data available to plot.")

    def _pick_score(bucket: dict) -> float:
        if metric in ("top_1", "top_3"):
            return float(bucket.get("top_k_accuracy", {}).get(metric, 0.0))
        if metric == "mrr":
            return float(bucket.get("mrr", 0.0))
        return float(bucket.get("detection_metrics", {}).get(metric, 0.0))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base_scores = [_pick_score(base_types.get(et, {})) for et in error_types]
    imp_scores = [_pick_score(imp_types.get(et, {})) for et in error_types]
    x_positions = list(range(len(error_types)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8.0, 1.5 * len(error_types)), 4.8))
    base_bars = ax.bar(
        [x - width / 2 for x in x_positions], base_scores, width, label="Baseline"
    )
    imp_bars = ax.bar(
        [x + width / 2 for x in x_positions], imp_scores, width, label="Improved"
    )
    _annotate_bars(ax, base_bars)
    _annotate_bars(ax, imp_bars)

    ax.set_ylabel(metric.upper().replace("_", "-"))
    ax.set_ylim(0.0, 1.12)
    ax.set_title(f"Performance by Error Type ({metric.upper().replace('_', '-')})")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(error_types)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()

    return _save_figure(fig, output_path)


def generate_latency_chart(
    baseline_results: dict,
    improved_results: dict,
    output_path: str,
) -> str:
    """Generate a bar chart comparing average latency (ms/sample)."""
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")

    base_timing = baseline_results.get("timing")
    imp_timing = improved_results.get("timing")
    if not isinstance(base_timing, dict) or not isinstance(imp_timing, dict):
        raise TypeError("Both baseline_results and improved_results must contain 'timing' dicts.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Baseline", "Improved"]
    latencies = [
        float(base_timing.get("avg_ms_per_sample", 0.0)),
        float(imp_timing.get("avg_ms_per_sample", 0.0)),
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(labels, latencies, width=0.45)
    _annotate_bars(ax, bars)

    max_latency = max(latencies) if latencies else 1.0
    ax.set_ylim(0.0, max(max_latency * 1.25, 0.1))
    ax.set_ylabel("Average Latency (ms / sample)")
    ax.set_title("Runtime Comparison: Baseline vs. Context-Aware")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()

    return _save_figure(fig, output_path)
