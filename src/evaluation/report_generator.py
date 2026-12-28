"""Evaluation report formatting and comparison chart generation.

Owner: Betselot Tigistu (Student ID: UGR/30296/15)
"""

from __future__ import annotations

from pathlib import Path


def generate_report(results: dict, output_path: str | None = None) -> str:
    """Format evaluation metrics into a human-readable Markdown summary.

    Args:
        results: Dictionary returned by :func:`evaluate_system` (or a mapping
            of named experiment results).
        output_path: Optional file path to save the Markdown report.

    Returns:
        Formatted Markdown report string.
    """
    if not isinstance(results, dict):
        raise TypeError("results must be a dictionary.")

    detection = results.get("detection_metrics", {})
    top_k = results.get("top_k_accuracy", {})

    lines = [
        "# Evaluation Report",
        "",
        f"- **Samples evaluated:** {results.get('num_samples', 0)}",
        f"- **Detection Precision:** {detection.get('precision', 0.0):.4f}",
        f"- **Detection Recall:** {detection.get('recall', 0.0):.4f}",
        f"- **Detection F1:** {detection.get('f1', 0.0):.4f}",
    ]
    for k_name, acc in top_k.items():
        lines.append(f"- **{k_name.upper()} Accuracy:** {acc:.4f}")

    # TODO: Add side-by-side synthetic vs. authentic tables and error analysis notes.
    report_text = "\n".join(lines) + "\n"

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report_text, encoding="utf-8")

    return report_text


def generate_comparison_chart(
    baseline_results: dict,
    improved_results: dict,
    output_path: str,
) -> str:
    """Generate a bar chart comparing baseline and improved spell-checker metrics.

    Args:
        baseline_results: Evaluation dictionary for the baseline spell checker.
        improved_results: Evaluation dictionary for the context-aware checker.
        output_path: Destination image path (e.g., ``results/comparison.png``).

    Returns:
        Path string where the chart was saved.
    """
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_labels = ["Precision", "Recall", "Top-1", "Top-3"]
    base_det = baseline_results.get("detection_metrics", {})
    base_top = baseline_results.get("top_k_accuracy", {})
    imp_det = improved_results.get("detection_metrics", {})
    imp_top = improved_results.get("top_k_accuracy", {})

    baseline_scores = [
        float(base_det.get("precision", 0.0)),
        float(base_det.get("recall", 0.0)),
        float(base_top.get("top_1", 0.0)),
        float(base_top.get("top_3", 0.0)),
    ]
    improved_scores = [
        float(imp_det.get("precision", 0.0)),
        float(imp_det.get("recall", 0.0)),
        float(imp_top.get("top_1", 0.0)),
        float(imp_top.get("top_3", 0.0)),
    ]

    x_positions = list(range(len(metrics_labels)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([x - width / 2 for x in x_positions], baseline_scores, width, label="Baseline")
    ax.bar([x + width / 2 for x in x_positions], improved_scores, width, label="Improved")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Baseline vs. Context-Aware Amharic Spell Checker")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(metrics_labels)
    ax.legend()
    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

    # TODO: Add separate subplots for synthetic vs. authentic error evaluation.
    return str(path)
