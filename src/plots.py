"""Report figures comparing the frozen baseline with the fine-tuned model.

Figures carry only titles, axis labels, legends and tick labels; explanations belong in the report text.
Run after `train`/`evaluate` for both runs and `compare`:
    python -m src.plots --results-dir results --data-dir <DATA> --splits-dir data/splits
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from PIL import Image

RUNS = {"frozen": "Frozen baseline", "finetune": "Fine-tuned"}
COLORS = {"frozen": "#9aa0a6", "finetune": "#2a6fdb"}
INK = "#222222"
SWEEP_SHADES = ["#b9cdf2", "#7fa4e6", "#2a6fdb", "#163d7a"]  # small -> large LR

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": "#555555",
    "ytick.color": "#555555", "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_probs(results: Path, run: str):
    data = np.load(results / f"{run}_test_probabilities.npz")
    return data["probabilities"], data["labels"]


def metrics_bar(results: Path, out: Path, extra: tuple[str, str] | None = None):
    """Grouped bars; `extra` = (run name, legend label) adds a third run, e.g. the final model."""
    runs, colors = dict(RUNS), dict(COLORS)
    if extra:
        runs[extra[0]], colors[extra[0]] = extra[1], "#163d7a"
    keys = [("accuracy", "Accuracy"), ("top5_accuracy", "Top-5 accuracy"),
            ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1")]
    metrics = {r: _json(results / f"{r}_test_metrics.json") for r in runs}
    fig, ax = plt.subplots(figsize=(8 if len(runs) == 2 else 9, 4.2))
    x, width = np.arange(len(keys)), 0.72 / len(runs)
    for i, run in enumerate(runs):
        vals = [metrics[run][k] for k, _ in keys]
        offset = (i - (len(runs) - 1) / 2) * (width + 0.02)
        bars = ax.bar(x + offset, vals, width, color=colors[run], label=runs[run])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [label for _, label in keys])
    ax.set_ylim(0, 1.08 if len(runs) == 2 else 1.16)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Test score")
    ax.set_title("Test-set metrics")
    ax.legend(loc="upper left", ncol=len(runs))
    fig.savefig(out / "metrics_bar.png")
    plt.close(fig)


def training_curves(results: Path, out: Path):
    hist = {r: pd.read_csv(results / f"{r}_training_history.csv") for r in RUNS}
    panels = [("train_loss", "Train loss", "Loss"), ("val_loss", "Validation loss", "Loss"),
              ("val_accuracy", "Validation accuracy", "Accuracy"), ("val_macro_f1", "Validation macro-F1", "Macro-F1")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (col, title, ylabel) in zip(axes.flat, panels):
        for run in RUNS:
            ax.plot(hist[run].epoch, hist[run][col], color=COLORS[run], marker="o", ms=3, lw=1.8, label=RUNS[run])
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def confused_pairs(results: Path, out: Path):
    pairs = pd.read_csv(results / "comparison" / "top10_confused_pairs_frozen_vs_finetune.csv").iloc[::-1]
    labels = [f"{t} → {p}" for t, p in zip(pairs.true_species, pairs.predicted_as)]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    y, h = np.arange(len(pairs)), 0.38
    ax.barh(y + h / 2 + 0.01, pairs.frozen_count, h, color=COLORS["frozen"], label=RUNS["frozen"])
    ax.barh(y - h / 2 - 0.01, pairs.finetune_count, h, color=COLORS["finetune"], label=RUNS["finetune"])
    ax.set_yticks(y, labels, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Misclassified test images")
    ax.set_title("Top-10 confused pairs (True → Predicted)")
    ax.legend(loc="lower right")
    fig.savefig(out / "top10_confused_pairs.png")
    plt.close(fig)


def per_class_scatter(results: Path, out: Path):
    pc = pd.read_csv(results / "comparison" / "per_class_f1_change.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--", zorder=1)
    ax.scatter(pc.frozen_f1, pc.finetune_f1, s=26, color=COLORS["finetune"],
               edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("Frozen baseline F1")
    ax.set_ylabel("Fine-tuned F1")
    ax.set_title("Per-species test F1")
    fig.savefig(out / "per_class_f1_scatter.png")
    plt.close(fig)


def coverage_accuracy(results: Path, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for run in RUNS:
        probs, labels = _load_probs(results, run)
        conf, pred = probs.max(1), probs.argmax(1)
        correct = (pred == labels)[np.argsort(-conf)]
        n = np.arange(1, len(labels) + 1)
        ax.plot(n / len(labels), np.cumsum(correct) / n, color=COLORS[run], lw=2, label=RUNS[run])
        t = _json(results / f"{run}_unsure.json")["test"]
        ax.plot(t["coverage"], t["answered_accuracy"], "o", ms=9, color=COLORS[run], mec="white", mew=2, zorder=5)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.55, 1.01)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accuracy on answered images")
    ax.set_title("Coverage vs accuracy")
    ax.legend(loc="lower left")
    fig.savefig(out / "coverage_accuracy_both.png")
    plt.close(fig)


def lr_sweep(results: Path, out: Path, frozen_best_val_f1: float):
    sweep = results / "sweep"
    summary = pd.read_csv(sweep / "sweep_summary.csv").sort_values("learning_rate")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})

    left.plot(summary.learning_rate, summary.best_val_macro_f1, color=COLORS["finetune"], lw=2, marker="o", ms=7,
              label="Fine-tuned (best epoch)")
    left.set_xscale("log")
    left.set_xticks(summary.learning_rate, [f"{v:g}" for v in summary.learning_rate])
    left.minorticks_off()
    left.set_xlabel("Backbone learning rate")
    left.set_ylabel("Best validation macro-F1")
    left.set_title("Best macro-F1 per learning rate")

    for color, (_, row) in zip(SWEEP_SHADES, summary.iterrows()):
        hist = pd.read_csv(sweep / f"{row.run_name}_training_history.csv")
        right.plot(hist.epoch, hist.val_macro_f1, color=color, lw=1.8, marker="o", ms=4, label=f"LR {row.learning_rate:g}")
    right.set_xlabel("Epoch")
    right.set_ylabel("Validation macro-F1")
    right.set_title("Validation macro-F1 per epoch")

    for ax in (left, right):
        ax.axhline(frozen_best_val_f1, color=COLORS["frozen"], ls="--", lw=1.4, label="Frozen baseline (best)")
    left.set_ylim(min(frozen_best_val_f1, summary.best_val_macro_f1.min()) - 0.05,
                  summary.best_val_macro_f1.max() + 0.03)
    left.legend(loc="lower right")
    right.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "lr_sweep.png")
    plt.close(fig)


def misclassified_examples(results: Path, out: Path, data_dir: Path, splits_dir: Path, n: int = 9):
    probs, labels = _load_probs(results, "finetune")
    test = pd.read_csv(splits_dir / "test.csv")
    if len(test) != len(labels) or not np.array_equal(test["label"].to_numpy(), labels):
        raise ValueError("test.csv rows do not match the order of finetune_test_probabilities.npz")
    classes = _json(splits_dir / "classes.json")
    pred, conf = probs.argmax(1), probs.max(1)
    wrong = np.where(pred != labels)[0]
    worst = wrong[np.argsort(-conf[wrong])][:n]

    cols = 3
    rows = int(np.ceil(len(worst) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, worst):
        image = Image.open(data_dir / test.path[idx]).convert("RGB")
        side = min(image.size)  # center square crop keeps the grid even
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize((448, 448))
        ax.imshow(image)
        ax.set_title(f"True: {classes[labels[idx]]}\nPred: {classes[pred[idx]]}", fontsize=8.5,
                     fontweight="normal", color=INK)
    fig.tight_layout()
    fig.savefig(out / "misclassified_examples.png", dpi=110)
    plt.close(fig)


def confusion_heatmaps(results: Path, out: Path):
    for run in RUNS:
        cm = pd.read_csv(results / f"{run}_test_confusion_matrix.csv", index_col=0).to_numpy(dtype=float)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7, 6.2))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.grid(False)
        ax.set_xlabel("Predicted class index")
        ax.set_ylabel("True class index")
        ax.set_title(f"Confusion matrix: {RUNS[run]}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Share of true class")
        fig.savefig(out / f"{run}_test_confusion_heatmap.png")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--final-run", default=None, help="Extra run shown in metrics_bar.png")
    parser.add_argument("--final-label", default="Final model")
    args = parser.parse_args()

    results = Path(args.results_dir)
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)

    frozen_history = pd.read_csv(results / "frozen_training_history.csv")
    metrics_bar(results, out, (args.final_run, args.final_label) if args.final_run else None)
    training_curves(results, out)
    confused_pairs(results, out)
    per_class_scatter(results, out)
    coverage_accuracy(results, out)
    lr_sweep(results, out, float(frozen_history.val_macro_f1.max()))
    misclassified_examples(results, out, Path(args.data_dir), Path(args.splits_dir))
    confusion_heatmaps(results, out)
    for path in sorted(out.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
