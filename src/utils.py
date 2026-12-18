"""Data, metrics, and checkpoint helpers."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker a reproducible NumPy/random seed for augmentation."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_rgb_image(path: str | Path) -> Image.Image:
    """Open an image, apply its EXIF rotation (phone photos), and convert to RGB."""
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def select_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_transforms(training: bool, image_size: int = IMAGE_SIZE, augment: str = "basic"):
    if training:
        steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
        ]
        if augment == "trivial":
            steps.append(transforms.TrivialAugmentWide())
        return transforms.Compose(steps + [
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ])
    # Same resize/crop ratio as the usual 256 -> 224.
    return transforms.Compose([
        transforms.Resize(round(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
    ])


class MushroomCSVDataset(Dataset):
    """Loads images listed by prepare_splits, preserving original image files."""

    def __init__(self, root: str | Path, manifest: str | Path, transform=None):
        self.root = Path(root).expanduser().resolve()
        self.rows = pd.read_csv(manifest)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        image_path = self.root / str(row["path"])
        image = load_rgb_image(image_path)
        if self.transform:
            image = self.transform(image)
        return image, int(row["label"])


def collect_labeled_images(data_dir: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read class-folder data: data_dir/<class_name>/<image-file>."""
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    class_dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not class_dirs:
        raise ValueError(
            f"No class folders found in {root}. Expected one folder per label, "
            "with image files inside each folder."
        )

    class_names = [p.name for p in class_dirs]
    rows: list[dict[str, Any]] = []
    for label, class_dir in enumerate(class_dirs):
        files = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No supported images found under class folder: {class_dir}")
        for path in files:
            rows.append({"path": path.relative_to(root).as_posix(), "label": label,
                         "class_name": class_dir.name})
    return rows, class_names


def top_k_accuracy(y_true: np.ndarray, probabilities: np.ndarray, k: int = 5) -> float:
    """Fraction of images whose true class is among the k most probable classes."""
    k = min(k, probabilities.shape[1])
    top_k = np.argsort(-probabilities, axis=1)[:, :k]
    return float((top_k == np.asarray(y_true)[:, None]).any(axis=1).mean())


def compute_metrics(y_true, probabilities: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top5_accuracy": top_k_accuracy(y_true, probabilities, 5),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def save_evaluation(
    y_true,
    probabilities: np.ndarray,
    class_names: list[str],
    output_dir: str | Path,
    split_name: str,
) -> dict[str, float]:
    """Save metrics, per-class report, confusion matrix and raw probabilities for one split."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    y_pred = probabilities.argmax(axis=1)
    metrics = compute_metrics(y_true, probabilities)
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(output / f"{split_name}_per_class_metrics.csv")
    pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))),
        index=class_names, columns=class_names,
    ).to_csv(output / f"{split_name}_confusion_matrix.csv")
    # Raw probabilities allow later analysis (unsure threshold, top-k) without re-running the model.
    np.savez_compressed(output / f"{split_name}_probabilities.npz",
                        labels=y_true, probabilities=probabilities.astype(np.float32))
    with (output / f"{split_name}_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def write_prediction_csv(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("image,rank,class_name,probability\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "rank", "class_name", "probability"])
        writer.writeheader()
        writer.writerows(rows)
