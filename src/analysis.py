"""Post-hoc analysis: "unsure" threshold, confusion heatmap, most-confused pairs, run comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# "Unsure" option based on the top-1 confidence (softmax probability)
# ---------------------------------------------------------------------------

def selective_accuracy(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Accuracy on the images the model answers (confidence >= threshold)."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    answered = confidence >= threshold
    coverage = float(answered.mean())
    accuracy = float(correct[answered].mean()) if answered.any() else float("nan")
    return {"threshold": float(threshold), "coverage": coverage,
            "unsure_rate": 1.0 - coverage, "answered_accuracy": accuracy}


def choose_unsure_threshold(labels: np.ndarray, probabilities: np.ndarray,
                            target_accuracy: float) -> float:
    """Lowest threshold whose answered validation accuracy reaches the target.

    The threshold is chosen on the validation split only, then applied to test.
    """
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    order = np.argsort(-confidence)
    # Accuracy of the k most confident predictions, for every k.
    running_accuracy = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    reaching = np.nonzero(running_accuracy >= target_accuracy)[0]
    if len(reaching) == 0:
        return float(confidence.max())
    # Largest k that still meets the target -> lowest usable threshold.
    return float(confidence[order][reaching[-1]])


def coverage_table(labels: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    thresholds = np.round(np.arange(0.0, 1.0, 0.1), 1)
    return pd.DataFrame([selective_accuracy(labels, probabilities, t) for t in thresholds])


def unsure_analysis(val_npz: Path, test_npz: Path, output_dir: Path, prefix: str,
                    target_accuracy: float) -> dict:
    val, test = np.load(val_npz), np.load(test_npz)
    threshold = choose_unsure_threshold(val["labels"], val["probabilities"], target_accuracy)
    summary = {
        "target_validation_accuracy": target_accuracy,
        "threshold_chosen_on_validation": threshold,
        "validation": selective_accuracy(val["labels"], val["probabilities"], threshold),
        "test": selective_accuracy(test["labels"], test["probabilities"], threshold),
    }
    (output_dir / f"{prefix}_unsure.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = coverage_table(test["labels"], test["probabilities"])
    table.to_csv(output_dir / f"{prefix}_test_coverage_vs_accuracy.csv", index=False)
    _plot_coverage(test["labels"], test["probabilities"], threshold,
                   output_dir / f"{prefix}_test_coverage_vs_accuracy.png")
    return summary


def _plot_coverage(labels, probabilities, threshold, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thresholds = np.linspace(0, 0.99, 100)
    rows = [selective_accuracy(labels, probabilities, t) for t in thresholds]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([r["coverage"] for r in rows], [r["answered_accuracy"] for r in rows])
    chosen = selective_accuracy(labels, probabilities, threshold)
    ax.scatter([chosen["coverage"]], [chosen["answered_accuracy"]], color="red", zorder=3,
               label=f"threshold {threshold:.2f}")
    ax.set_xlabel("Coverage (fraction answered, not 'Unsure')")
    ax.set_ylabel("Accuracy on answered images")
    ax.set_title("Test: coverage vs accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Confusion analysis
# ---------------------------------------------------------------------------

def most_confused_pairs(confusion_csv: Path, top_n: int = 10) -> pd.DataFrame:
    matrix = pd.read_csv(confusion_csv, index_col=0)
    counts = matrix.to_numpy().copy()
    support = counts.sum(axis=1)
    np.fill_diagonal(counts, 0)
    flat = np.argsort(-counts, axis=None)[:top_n]
    rows = []
    for i, j in zip(*np.unravel_index(flat, counts.shape)):
        true_name, pred_name = matrix.index[i], matrix.columns[j]
        rows.append({
            "true_species": true_name,
            "predicted_as": pred_name,
            "count": int(counts[i, j]),
            "share_of_true_class": round(float(counts[i, j] / max(support[i], 1)), 3),
            "same_genus": true_name.split()[0] == pred_name.split()[0],
        })
    return pd.DataFrame(rows)


def plot_confusion_heatmap(confusion_csv: Path, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = pd.read_csv(confusion_csv, index_col=0)
    counts = matrix.to_numpy().astype(float)
    # Row-normalise so each row shows where that species' images went.
    normalised = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
    n = len(matrix)
    fig, ax = plt.subplots(figsize=(18, 16))
    image = ax.imshow(normalised, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(matrix.columns, rotation=90, fontsize=4)
    ax.set_yticklabels(matrix.index, fontsize=4)
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("True species")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.03, label="Fraction of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def confusion_report(results_dir: Path, prefix: str, top_n: int = 10) -> pd.DataFrame:
    confusion_csv = results_dir / f"{prefix}_test_confusion_matrix.csv"
    pairs = most_confused_pairs(confusion_csv, top_n)
    pairs.to_csv(results_dir / f"{prefix}_test_top{top_n}_confused_pairs.csv", index=False)
    plot_confusion_heatmap(confusion_csv, results_dir / f"{prefix}_test_confusion_heatmap.png",
                           f"{prefix}: row-normalised test confusion matrix")
    return pairs


# ---------------------------------------------------------------------------
# Frozen baseline vs fine-tuned comparison
# ---------------------------------------------------------------------------

def compare_runs(results_dir: Path, runs: list[str], top_n: int = 10) -> None:
    results_dir = Path(results_dir)
    out = results_dir / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Headline metrics side by side.
    rows = []
    for run in runs:
        metrics = json.loads((results_dir / f"{run}_test_metrics.json").read_text(encoding="utf-8"))
        unsure_path = results_dir / f"{run}_unsure.json"
        if unsure_path.exists():
            unsure = json.loads(unsure_path.read_text(encoding="utf-8"))
            metrics["unsure_threshold"] = unsure["threshold_chosen_on_validation"]
            metrics["unsure_test_coverage"] = unsure["test"]["coverage"]
            metrics["unsure_test_answered_accuracy"] = unsure["test"]["answered_accuracy"]
        rows.append({"run": run, **metrics})
    table = pd.DataFrame(rows).set_index("run").T
    table.to_csv(out / "metrics_comparison.csv")

    # 2. Per-class F1 change (last run minus first run).
    base, new = runs[0], runs[-1]
    f1 = {}
    for run in (base, new):
        per_class = pd.read_csv(results_dir / f"{run}_test_per_class_metrics.csv", index_col=0)
        per_class = per_class.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
        f1[run] = per_class["f1-score"]
    delta = pd.DataFrame({f"{base}_f1": f1[base], f"{new}_f1": f1[new]})
    delta["change"] = delta[f"{new}_f1"] - delta[f"{base}_f1"]
    delta.sort_values("change", ascending=False).to_csv(out / "per_class_f1_change.csv")

    # 3. The baseline's most-confused pairs, and how often the new model still confuses them.
    pairs = most_confused_pairs(results_dir / f"{base}_test_confusion_matrix.csv", top_n)
    new_matrix = pd.read_csv(results_dir / f"{new}_test_confusion_matrix.csv", index_col=0)
    pairs = pairs.rename(columns={"count": f"{base}_count"})
    pairs[f"{new}_count"] = [int(new_matrix.loc[t, p])
                             for t, p in zip(pairs["true_species"], pairs["predicted_as"])]
    pairs.to_csv(out / f"top{top_n}_confused_pairs_{base}_vs_{new}.csv", index=False)

    lines = [f"# {base} vs {new}", "", "## Test metrics", "", _markdown(table.round(4)), "",
             f"## Top {top_n} confused pairs of {base}, and counts for {new}", "",
             _markdown(pairs), "",
             "## Largest per-class F1 gains", "",
             _markdown(delta.sort_values("change", ascending=False).head(10).round(3)), "",
             "## Largest per-class F1 drops", "",
             _markdown(delta.sort_values("change").head(5).round(3)), ""]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print((out / "comparison.md").read_text(encoding="utf-8"))


def _markdown(frame: pd.DataFrame) -> str:
    """Small Markdown table writer (avoids the optional `tabulate` dependency)."""
    frame = frame.reset_index() if frame.index.name or not isinstance(frame.index, pd.RangeIndex) else frame
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *body])
