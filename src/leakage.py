"""Check how much near-duplicate images between train and test affect the test scores.

MO106 has no observation IDs, so several photos of the same mushroom can end up in
different splits. We look for them in two ways:
  * a 64-bit difference hash (catches resized / re-encoded copies of the same photo)
  * cosine similarity of ImageNet ResNet-18 features (catches different photos of
    the same specimen). We use the original ImageNet weights, not our trained
    checkpoints, so the similarity is not shaped by what our models learned.
Then the test set is split into "likely leaked" and "clean" and both runs are
scored on each part.

    python -m src.leakage --data-dir <DATA> [--cos-threshold 0.90] [--hash-threshold 5]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import models

from src.utils import make_transforms, select_device, top_k_accuracy


def dhash(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


@torch.no_grad()
def features_and_hashes(paths, data_dir: Path, device, batch_size: int = 128):
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net = net.eval().to(device)
    transform = make_transforms(training=False)
    feats, hashes, batch = [], [], []
    for i, rel in enumerate(paths):
        image = Image.open(data_dir / rel).convert("RGB")
        hashes.append(dhash(image))
        batch.append(transform(image))
        if len(batch) == batch_size or i == len(paths) - 1:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = net(torch.stack(batch).to(device))
            feats.append(torch.nn.functional.normalize(out.float(), dim=1).cpu())
            batch = []
    return torch.cat(feats), np.stack(hashes)


def nearest_train(test_feats, train_feats, test_hash, train_hash, device):
    sims = test_feats.to(device) @ train_feats.to(device).T
    best_sim, best_idx = sims.max(1)
    # Hamming distance of the 64-bit hashes, in chunks to keep memory small
    t = torch.from_numpy(train_hash).to(device)
    ham_min, ham_idx = [], []
    for start in range(0, len(test_hash), 256):
        q = torch.from_numpy(test_hash[start:start + 256]).to(device)
        d = (q[:, None, :] != t[None, :, :]).sum(2)
        m, j = d.min(1)
        ham_min.append(m.cpu()); ham_idx.append(j.cpu())
    return (best_sim.cpu().numpy(), best_idx.cpu().numpy(),
            torch.cat(ham_min).numpy(), torch.cat(ham_idx).numpy())


def scores(labels, probs, mask):
    y, p = labels[mask], probs[mask]
    pred = p.argmax(1)
    return {"n": int(mask.sum()),
            "accuracy": round(float((pred == y).mean()), 4),
            "top5_accuracy": round(float(top_k_accuracy(y, p, 5)), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4)}


def example_grid(table: pd.DataFrame, data_dir: Path, path: Path, n: int = 8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # spread the examples over the similarity range, highest first
    ordered = table.sort_values("max_cos", ascending=False).reset_index(drop=True)
    picks = np.unique(np.linspace(0, len(ordered) - 1, n * 3) ** 2 / (len(ordered) - 1)).astype(int)[:n]
    fig, axes = plt.subplots(2, len(picks), figsize=(2.2 * len(picks), 5))
    for col, i in enumerate(picks):
        row = ordered.iloc[i]
        for r, rel in enumerate([row.path, row.nearest_train_path]):
            img = Image.open(data_dir / rel).convert("RGB")
            side = min(img.size)
            left, top = (img.width - side) // 2, (img.height - side) // 2
            axes[r, col].imshow(img.crop((left, top, left + side, top + side)).resize((256, 256)))
            axes[r, col].axis("off")
        axes[0, col].set_title(f"cos {row.max_cos:.2f}\nhash {int(row.min_hamming)}", fontsize=9)
    axes[0, 0].text(-0.08, 0.5, "Test", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.08, 0.5, "Nearest train", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--cos-threshold", type=float, default=0.90)
    parser.add_argument("--hash-threshold", type=int, default=5)
    parser.add_argument("--runs", nargs="+", default=["frozen", "finetune"])
    args = parser.parse_args()

    data_dir, splits, results = Path(args.data_dir), Path(args.splits_dir), Path(args.results_dir)
    out = results / "leakage"
    out.mkdir(parents=True, exist_ok=True)
    device = select_device()

    train = pd.read_csv(splits / "train.csv")
    test = pd.read_csv(splits / "test.csv")
    train_f, train_h = features_and_hashes(train.path.tolist(), data_dir, device)
    test_f, test_h = features_and_hashes(test.path.tolist(), data_dir, device)
    cos, cos_idx, ham, ham_idx = nearest_train(test_f, train_f, test_h, train_h, device)

    table = test.copy()
    table["max_cos"] = cos.round(4)
    table["nearest_train_path"] = train.path.values[cos_idx]
    table["nearest_same_class"] = train.label.values[cos_idx] == test.label.values
    table["min_hamming"] = ham
    table["nearest_hash_path"] = train.path.values[ham_idx]
    leaked = (table.max_cos >= args.cos_threshold) | (table.min_hamming <= args.hash_threshold)
    table["likely_leaked"] = leaked
    table.to_csv(out / "test_nearest_train.csv", index=False)
    table[leaked].sort_values("max_cos", ascending=False).to_csv(out / "flagged_test_images.csv", index=False)
    example_grid(table, data_dir, out / "pairs_examples.png")

    summary = {
        "n_test": len(test),
        "cos_threshold": args.cos_threshold,
        "hash_threshold": args.hash_threshold,
        "max_cos_percentiles": {str(q): round(float(np.percentile(cos, q)), 4) for q in (50, 90, 95, 99, 99.9)},
        "count_cos_ge_0.90": int((cos >= 0.90).sum()),
        "count_cos_ge_0.95": int((cos >= 0.95).sum()),
        "count_hash_le_5": int((ham <= 5).sum()),
        "count_hash_le_10": int((ham <= 10).sum()),
        "likely_leaked": int(leaked.sum()),
        "likely_leaked_nearest_same_class": int((leaked & table.nearest_same_class).sum()),
        "runs": {},
    }
    mask = leaked.values
    for run in args.runs:
        npz = np.load(results / f"{run}_test_probabilities.npz")
        labels, probs = npz["labels"], npz["probabilities"]
        assert (labels == test.label.values).all(), "test.csv order does not match saved predictions"
        summary["runs"][run] = {"all": scores(labels, probs, np.ones_like(mask)),
                                "clean": scores(labels, probs, ~mask),
                                "leaked": scores(labels, probs, mask) if mask.any() else None}
    per_class = table.groupby("class_name").likely_leaked.mean().sort_values(ascending=False)
    summary["classes_most_leaked"] = per_class.head(5).round(3).to_dict()
    (out / "leakage_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
