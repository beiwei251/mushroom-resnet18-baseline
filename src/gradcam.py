"""Grad-CAM heatmaps: where in the photo each model looks when it makes its prediction.

    python -m src.gradcam --data-dir <DATA> [--results-dir results] [--splits-dir data/splits] [--n 3]

Rows are test images the frozen baseline gets wrong and the fine-tuned model gets right, taken from the
frozen model's top confused pairs. Columns: input crop | frozen baseline | fine-tuned. Grad-CAM is computed
on layer4 for each model's own predicted class; the cell title is that prediction (green correct, red wrong).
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
import torch
import torch.nn.functional as F

from src.config import IMAGE_MEAN, IMAGE_STD
from src.model import create_model
from src.utils import load_rgb_image, make_transforms

RUNS = {"frozen": ("Frozen baseline", "checkpoints/resnet18_frozen_best.pth"),
        "finetune": ("Fine-tuned", "checkpoints/resnet18_finetune_best.pth")}


def load_model(path: str, num_classes: int, device):
    model = create_model(num_classes, pretrained=False, freeze_backbone=False)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def grad_cam(model, x: torch.Tensor):
    """Return (heatmap in [0,1] at input size, predicted class, its probability)."""
    store = {}
    layer = model.layer4
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        model.zero_grad()
        logits = model(x)
        probs = logits.softmax(1)
        cls = int(probs.argmax(1))
        logits[0, cls].backward()
    finally:
        h1.remove()
        h2.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), cls, probs[0, cls].item()


def pick_examples(results: Path, classes: list[str], n: int = 3):
    """Test images the frozen baseline gets wrong and the fine-tuned model gets right,
    one per pair from the frozen model's top confused pairs (most confident fine-tuned prediction)."""
    fz = np.load(results / "frozen_test_probabilities.npz")
    ft = np.load(results / "finetune_test_probabilities.npz")
    y = ft["labels"]
    fz_pred, ft_pred = fz["probabilities"].argmax(1), ft["probabilities"].argmax(1)
    pairs = pd.read_csv(results / "comparison" / "top10_confused_pairs_frozen_vs_finetune.csv")
    name_to_id = {c: k for k, c in enumerate(classes)}
    chosen = []
    for t, p in zip(pairs.true_species, pairs.predicted_as):
        cand = np.where((y == name_to_id[t]) & (fz_pred == name_to_id[p]) & (ft_pred == y))[0]
        if len(cand):
            chosen.append(int(cand[np.argmax(ft["probabilities"][cand].max(1))]))
        if len(chosen) == n:
            break
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--output", default=None)
    parser.add_argument("--n", type=int, default=3, help="number of example rows")
    args = parser.parse_args()

    results, splits = Path(args.results_dir), Path(args.splits_dir)
    classes = json.loads((splits / "classes.json").read_text(encoding="utf-8"))
    test = pd.read_csv(splits / "test.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {run: load_model(path, len(classes), device) for run, (_, path) in RUNS.items()}
    transform = make_transforms(training=False)
    mean, std = np.array(IMAGE_MEAN), np.array(IMAGE_STD)

    indices = pick_examples(results, classes, args.n)
    fig, axes = plt.subplots(len(indices), 3, figsize=(9, 3.2 * len(indices)), squeeze=False)
    for row, idx in enumerate(indices):
        x = transform(load_rgb_image(Path(args.data_dir) / test.path[idx])).unsqueeze(0).to(device)
        shown = np.clip(x[0].permute(1, 2, 0).cpu().numpy() * std + mean, 0, 1)
        axes[row, 0].imshow(shown)
        axes[row, 0].set_title(f"True: {classes[int(test.label[idx])]}", fontsize=9)
        for col, run in enumerate(RUNS, start=1):
            cam, cls, _ = grad_cam(models[run], x.clone().requires_grad_(True))
            ax = axes[row, col]
            ax.imshow(shown)
            ax.imshow(cam, cmap="jet", alpha=0.45)
            ax.set_title(classes[cls], fontsize=9,
                         color="#1e7b34" if cls == int(test.label[idx]) else "#b3261e")
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for col, header in enumerate(["Original", RUNS["frozen"][0], RUNS["finetune"][0]]):
        axes[0, col].annotate(header, (0.5, 1.13), xycoords="axes fraction", ha="center",
                              fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = Path(args.output) if args.output else results / "figures" / "gradcam_examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()

