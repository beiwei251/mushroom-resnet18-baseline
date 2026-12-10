"""Prepare data and train/evaluate the frozen-backbone ResNet-18 baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    BATCH_SIZE, EPOCHS, FINETUNE_LR, FROZEN_HEAD_LR, NUM_WORKERS,
    SEED, WEIGHT_DECAY, VALIDATION_RATIO, TEST_RATIO,
)
from src.model import create_model
from src.utils import (
    MushroomCSVDataset, collect_labeled_images, make_transforms,
    save_evaluation, select_device, set_seed,
)


def prepare_splits(data_dir: str, output_dir: str, seed: int = SEED) -> None:
    # Discover images and assign a stable numeric label to each class.
    rows, class_names = collect_labeled_images(data_dir)
    labels = np.array([row["label"] for row in rows])
    all_indices = np.arange(len(rows))
    # Split by class in two stages: 70% training, then 15% each for validation and test.
    train_idx, remainder_idx = train_test_split(
        all_indices, test_size=VALIDATION_RATIO + TEST_RATIO, random_state=seed, stratify=labels
    )
    val_idx, test_idx = train_test_split(
        remainder_idx, test_size=TEST_RATIO / (VALIDATION_RATIO + TEST_RATIO), random_state=seed,
        stratify=labels[remainder_idx],
    )

    # Save relative paths and the class order; the image files remain in place.
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        pd.DataFrame([rows[i] for i in indices]).to_csv(destination / f"{name}.csv", index=False)
    (destination / "classes.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Found {len(class_names)} classes and {len(rows):,} images.")
    print(f"Saved split manifests to {destination} ({len(train_idx):,} train / {len(val_idx):,} validation / {len(test_idx):,} test).")


def run_epoch(model, loader, criterion, device, optimizer=None, frozen_backbone=False):
    # An optimizer indicates training; evaluation runs without gradient tracking.
    training = optimizer is not None
    model.train(training)
    if training and frozen_backbone:
        # Keep BatchNorm running statistics fixed as well as backbone weights.
        model.eval()
        model.fc.train()
    total_loss, total = 0.0, 0
    y_true, y_pred = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            # Only training batches update the model parameters.
            if training:
                loss.backward()
                optimizer.step()
            predictions = logits.argmax(dim=1)
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(predictions.detach().cpu().tolist())
    return total_loss / max(total, 1), y_true, y_pred


def train(args) -> None:
    set_seed(args.seed)
    root = Path(args.data_dir).expanduser().resolve()
    splits = Path(args.splits_dir)
    classes = json.loads((splits / "classes.json").read_text(encoding="utf-8"))
    device = select_device(args.cpu)
    frozen = args.mode == "frozen"

    # Apply augmentation only to training images, and preserve the held-out splits.
    train_data = MushroomCSVDataset(root, splits / "train.csv", make_transforms(True))
    val_data = MushroomCSVDataset(root, splits / "val.csv", make_transforms(False))
    test_data = MushroomCSVDataset(root, splits / "test.csv", make_transforms(False))
    loader_args = {"batch_size": args.batch_size, "num_workers": args.num_workers,
                   "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    test_loader = DataLoader(test_data, shuffle=False, **loader_args)

    # The frozen mode trains only the classifier; fine-tuning trains the full model.
    model = create_model(len(classes), pretrained=not args.no_pretrained,
                         freeze_backbone=frozen).to(device)
    learning_rate = FROZEN_HEAD_LR if frozen else FINETUNE_LR
    if args.learning_rate is not None:
        learning_rate = args.learning_rate
    # Pass only trainable parameters to the optimizer.
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    checkpoint_dir = Path(args.checkpoint_dir)
    result_dir = Path(args.results_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"resnet18_{args.mode}_best.pth"
    best_macro_f1 = -1.0
    history = []

    print(f"Device: {device}; mode: {args.mode}; classes: {len(classes)}")
    print(f"Training images: {len(train_data):,}; validation: {len(val_data):,}; test: {len(test_data):,}")
    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer, frozen_backbone=frozen
        )
        # Use validation results to monitor training and choose a checkpoint.
        val_loss, y_true, y_pred = run_epoch(model, val_loader, criterion, device)
        val_metrics = save_evaluation(y_true, y_pred, classes, result_dir, "_val_current")
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               "val_accuracy": val_metrics["accuracy"], "val_macro_f1": val_metrics["macro_f1"]}
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} | "
              f"val loss {val_loss:.4f} | val acc {val_metrics['accuracy']:.4f} | "
              f"val macro-F1 {val_metrics['macro_f1']:.4f}")
        # Macro-F1 weights each class equally when selecting the best epoch.
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            torch.save({
                "state_dict": model.state_dict(),
                "class_names": classes,
                "image_size": 224,
                "mode": args.mode,
                "seed": args.seed,
                "epoch": epoch,
                "validation_macro_f1": best_macro_f1,
                "pretrained_imagenet": not args.no_pretrained,
            }, checkpoint_path)

    pd.DataFrame(history).to_csv(result_dir / f"{args.mode}_training_history.csv", index=False)
    print(f"Best checkpoint: {checkpoint_path}")

    # Evaluate the validation-selected checkpoint once on the held-out test set.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    _, y_true, y_pred = run_epoch(model, test_loader, criterion, device)
    test_metrics = save_evaluation(y_true, y_pred, classes, result_dir, f"{args.mode}_test")
    print("Held-out test metrics:", json.dumps(test_metrics, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    # Expose separate commands for creating splits and training the model.
    subparsers = parser.add_subparsers(dest="command", required=True)
    prep = subparsers.add_parser("prepare", help="Create reproducible stratified split CSV files")
    prep.add_argument("--data-dir", required=True, help="Folder containing one subfolder per class")
    prep.add_argument("--output-dir", default="data/splits")
    prep.add_argument("--seed", type=int, default=SEED)

    fit = subparsers.add_parser("train", help="Train the frozen-backbone or fine-tuned ResNet-18")
    fit.add_argument("--data-dir", required=True, help="Same class-folder dataset root used by prepare")
    fit.add_argument("--splits-dir", default="data/splits")
    fit.add_argument("--checkpoint-dir", default="checkpoints")
    fit.add_argument("--results-dir", default="results")
    fit.add_argument("--mode", choices=("frozen", "finetune"), default="frozen")
    fit.add_argument("--epochs", type=int, default=EPOCHS)
    fit.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    fit.add_argument("--learning-rate", type=float, default=None)
    fit.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    fit.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    fit.add_argument("--seed", type=int, default=SEED)
    fit.add_argument("--no-pretrained", action="store_true", help="Initialize from random weights")
    fit.add_argument("--cpu", action="store_true", help="Force CPU even when CUDA is available")
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "prepare":
        prepare_splits(args.data_dir, args.output_dir, args.seed)
    elif args.command == "train":
        train(args)


if __name__ == "__main__":
    main()
