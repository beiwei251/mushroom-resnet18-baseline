"""Prepare data, train (frozen baseline or full fine-tuning), evaluate, compare and sweep."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.analysis import compare_runs, confusion_report, unsure_analysis
from src.config import (
    BATCH_SIZE, EPOCHS, FINETUNE_BATCH_SIZE, FINETUNE_EPOCHS, FINETUNE_LR, FROZEN_HEAD_LR,
    HEAD_LR_MULTIPLIER, IMAGE_SIZE, LABEL_SMOOTHING, NUM_WORKERS, SEED, SWEEP_EPOCHS,
    SWEEP_LEARNING_RATES, TEST_RATIO, UNSURE_TARGET_ACCURACY, VALIDATION_RATIO, WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from src.model import create_model
from src.utils import (
    MushroomCSVDataset, collect_labeled_images, compute_metrics, make_transforms,
    save_evaluation, seed_worker, select_device, set_seed,
)


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# training helpers
# ---------------------------------------------------------------------------

def make_loader(dataset, args, device, shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", worker_init_fn=seed_worker, generator=generator,
        persistent_workers=args.num_workers > 0,
    )


def warmup_cosine(total_steps: int, warmup_steps: int):
    """LR multiplier: linear warmup from ~0 to 1, then cosine decay to 0."""
    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return factor


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, scaler=None,
              frozen_backbone=False, use_amp=False, tta=False):
    """One pass over `loader`. Returns mean loss, labels and softmax probabilities.

    With tta=True (evaluation only) the softmax of each image and its horizontal flip is averaged.
    """
    training = optimizer is not None
    model.train(training)
    if training and frozen_backbone:
        # Keep BatchNorm running statistics fixed as well as backbone weights.
        model.eval()
        model.fc.train()
    total_loss, total = 0.0, 0
    all_labels, all_probs = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            all_labels.append(labels.cpu())
            if not training:
                probs = torch.softmax(logits.float(), dim=1)
                if tta:
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        flipped = model(torch.flip(images, dims=[3]))
                    probs = (probs + torch.softmax(flipped.float(), dim=1)) / 2
                all_probs.append(probs.cpu())
    labels_np = torch.cat(all_labels).numpy()
    probs_np = torch.cat(all_probs).numpy() if all_probs else None
    return total_loss / max(total, 1), labels_np, probs_np


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------

def train(args) -> dict:
    set_seed(args.seed)
    frozen = args.mode == "frozen"
    # Mode-specific defaults (explicit command-line values always win).
    if args.epochs is None:
        args.epochs = EPOCHS if frozen else FINETUNE_EPOCHS
    if args.batch_size is None:
        args.batch_size = BATCH_SIZE if frozen else FINETUNE_BATCH_SIZE
    if args.learning_rate is None:
        args.learning_rate = FROZEN_HEAD_LR if frozen else FINETUNE_LR
    if args.scheduler is None:
        args.scheduler = "none" if frozen else "cosine"
    if args.label_smoothing is None:
        args.label_smoothing = 0.0 if frozen else LABEL_SMOOTHING
    run_name = args.run_name or args.mode

    root = Path(args.data_dir).expanduser().resolve()
    splits = Path(args.splits_dir)
    classes = json.loads((splits / "classes.json").read_text(encoding="utf-8"))
    device = select_device(args.cpu)
    use_amp = device.type == "cuda" and not args.no_amp

    # Augmentation only on training images; validation/test use the fixed resize + center crop.
    train_data = MushroomCSVDataset(root, splits / "train.csv",
                                    make_transforms(True, args.image_size, args.augment))
    val_data = MushroomCSVDataset(root, splits / "val.csv", make_transforms(False, args.image_size))
    train_loader = make_loader(train_data, args, device, shuffle=True)  # new random order each epoch
    val_loader = make_loader(val_data, args, device, shuffle=False)

    model = create_model(len(classes), pretrained=not args.no_pretrained, freeze_backbone=frozen)
    model = model.to(device).to(memory_format=torch.channels_last)

    if frozen:
        param_groups = [{"params": model.fc.parameters(), "lr": args.learning_rate}]
    else:
        # Discriminative learning rates: the pretrained backbone moves slowly, the new head faster.
        head_params = list(model.fc.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
        param_groups = [
            {"params": backbone_params, "lr": args.learning_rate},
            {"params": head_params, "lr": args.learning_rate * args.head_lr_multiplier},
        ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        steps_per_epoch = len(train_loader)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, warmup_cosine(args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch)
        )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    checkpoint_dir = Path(args.checkpoint_dir)
    result_dir = Path(args.results_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"resnet18_{run_name}_best.pth"
    config = {k: v for k, v in vars(args).items() if k != "func"}
    config.update({"run_name": run_name, "git_commit": git_commit(), "device": str(device),
                   "amp": use_amp, "num_classes": len(classes)})
    (result_dir / f"{run_name}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Device: {device}; mode: {args.mode}; run: {run_name}; AMP: {use_amp}; classes: {len(classes)}")
    print(f"Training images: {len(train_data):,}; validation: {len(val_data):,}")
    print(f"Epochs {args.epochs}, batch {args.batch_size}, LR {args.learning_rate:g}"
          + ("" if frozen else f" (head x{args.head_lr_multiplier:g})")
          + f", scheduler {args.scheduler}, label smoothing {args.label_smoothing}")

    best_macro_f1, best_epoch = -1.0, 0
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_loss, _, _ = run_epoch(model, train_loader, criterion, device, optimizer, scheduler,
                                     scaler, frozen_backbone=frozen, use_amp=use_amp)
        # Validation results monitor training and choose the checkpoint.
        val_loss, val_labels, val_probs = run_epoch(model, val_loader, criterion, device,
                                                    use_amp=use_amp)
        val_metrics = compute_metrics(val_labels, val_probs)
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": train_loss,
               "val_loss": val_loss, "val_accuracy": val_metrics["accuracy"],
               "val_top5_accuracy": val_metrics["top5_accuracy"],
               "val_macro_f1": val_metrics["macro_f1"], "epoch_seconds": time.time() - epoch_start}
        history.append(row)
        pd.DataFrame(history).to_csv(result_dir / f"{run_name}_training_history.csv", index=False)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} | "
              f"val loss {val_loss:.4f} | val acc {val_metrics['accuracy']:.4f} | "
              f"val top-5 {val_metrics['top5_accuracy']:.4f} | "
              f"val macro-F1 {val_metrics['macro_f1']:.4f} | {row['epoch_seconds']:.0f}s")
        # Macro-F1 weights each class equally when selecting the best epoch.
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1, best_epoch = val_metrics["macro_f1"], epoch
            torch.save({
                "state_dict": model.state_dict(),
                "class_names": classes,
                "image_size": args.image_size,
                "augment": args.augment,
                "mode": args.mode,
                "run_name": run_name,
                "seed": args.seed,
                "epoch": epoch,
                "validation_macro_f1": best_macro_f1,
                "pretrained_imagenet": not args.no_pretrained,
                "config": config,
            }, checkpoint_path)

    minutes = (time.time() - start) / 60
    print(f"Training took {minutes:.1f} min. Best validation macro-F1 {best_macro_f1:.4f} "
          f"at epoch {best_epoch}. Checkpoint: {checkpoint_path}")
    summary = {"run_name": run_name, "learning_rate": args.learning_rate,
               "best_val_macro_f1": best_macro_f1, "best_epoch": best_epoch,
               "train_minutes": minutes, "checkpoint": str(checkpoint_path)}

    if not args.skip_test:
        # Evaluate the validation-selected checkpoint once on the held-out test set.
        evaluate_checkpoint(checkpoint_path, root, splits, result_dir, run_name, args)
    return summary


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

def evaluate_checkpoint(checkpoint_path, data_dir, splits_dir, results_dir, run_name, args) -> dict:
    """Evaluate a saved checkpoint on val + test; also run the unsure and confusion analyses.

    Works for checkpoints from this branch and for the original frozen baseline release.
    """
    device = select_device(args.cpu)
    use_amp = device.type == "cuda" and not args.no_amp
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = checkpoint["class_names"]
    splits = Path(splits_dir)
    split_classes = json.loads((splits / "classes.json").read_text(encoding="utf-8"))
    if split_classes != classes:
        raise ValueError("Class order in the checkpoint does not match classes.json of the split.")
    model = create_model(len(classes), pretrained=False, freeze_backbone=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).to(memory_format=torch.channels_last)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    root = Path(data_dir).expanduser().resolve()
    transform = make_transforms(False, int(checkpoint.get("image_size", IMAGE_SIZE)))
    criterion = nn.CrossEntropyLoss()
    test_metrics = {}
    for split in ("val", "test"):
        dataset = MushroomCSVDataset(root, splits / f"{split}.csv", transform)
        loader = make_loader(dataset, args, device, shuffle=False)
        _, labels, probs = run_epoch(model, loader, criterion, device, use_amp=use_amp,
                                     tta=getattr(args, "tta", False))
        metrics = save_evaluation(labels, probs, classes, results_dir, f"{run_name}_{split}")
        print(f"{run_name} {split}: " + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
        if split == "test":
            test_metrics = metrics

    unsure = unsure_analysis(results_dir / f"{run_name}_val_probabilities.npz",
                             results_dir / f"{run_name}_test_probabilities.npz",
                             results_dir, run_name, args.unsure_target)
    print(f"Unsure threshold {unsure['threshold_chosen_on_validation']:.3f} (chosen on validation): "
          f"test answers {unsure['test']['coverage']:.1%} of images with "
          f"{unsure['test']['answered_accuracy']:.1%} accuracy; the rest are 'Unsure'.")
    pairs = confusion_report(results_dir, run_name)
    print("Most confused test pairs:\n" + pairs.to_string(index=False))

    # Store the threshold in the checkpoint so the demo can say "Unsure".
    checkpoint["unsure_threshold"] = unsure["threshold_chosen_on_validation"]
    torch.save(checkpoint, checkpoint_path)
    return test_metrics


def evaluate(args) -> None:
    evaluate_checkpoint(args.checkpoint, args.data_dir, args.splits_dir, args.results_dir,
                        args.run_name, args)


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------

def sweep(args) -> None:
    """Short fine-tuning runs at a few learning rates; pick the best by validation macro-F1.

    The test set is never touched here, so choosing the LR does not leak test information.
    """
    summaries = []
    base_results = Path(args.results_dir)
    for lr in args.learning_rates:
        run_args = argparse.Namespace(**vars(args))
        run_args.mode = "finetune"
        run_args.learning_rate = lr
        run_args.run_name = f"sweep_lr{lr:g}"
        run_args.results_dir = str(base_results / "sweep")
        run_args.checkpoint_dir = str(Path(args.checkpoint_dir) / "sweep")
        run_args.skip_test = True
        print(f"\n=== Sweep: backbone LR {lr:g} ===")
        summaries.append(train(run_args))
        table = pd.DataFrame(summaries).sort_values("best_val_macro_f1", ascending=False)
        table.to_csv(base_results / "sweep" / "sweep_summary.csv", index=False)
    best = table.iloc[0]
    print("\n" + table.to_string(index=False))
    print(f"\nBest backbone LR: {best['learning_rate']:g}. Run the full fine-tune with:\n"
          f"  python -m src.main train --data-dir {args.data_dir} --mode finetune "
          f"--learning-rate {best['learning_rate']:g}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_common(parser, training: bool = True) -> None:
    parser.add_argument("--data-dir", required=True, help="Same class-folder dataset root used by prepare")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=None if training else 128)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even when CUDA is available")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA")
    parser.add_argument("--unsure-target", type=float, default=UNSURE_TARGET_ACCURACY,
                        help="Validation accuracy the answered (non-'Unsure') predictions must reach")


def add_training(parser) -> None:
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"Default {EPOCHS} (frozen) / {FINETUNE_EPOCHS} (finetune)")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--head-lr-multiplier", type=float, default=HEAD_LR_MULTIPLIER)
    parser.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS)
    parser.add_argument("--scheduler", choices=("none", "cosine"), default=None,
                        help="Default: none (frozen) / cosine with warmup (finetune)")
    parser.add_argument("--label-smoothing", type=float, default=None,
                        help=f"Default 0 (frozen) / {LABEL_SMOOTHING} (finetune)")
    parser.add_argument("--no-pretrained", action="store_true", help="Initialize from random weights")
    parser.add_argument("--run-name", default=None, help="Prefix for result files (default: the mode)")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE,
                        help="Crop size for training and evaluation (stored in the checkpoint)")
    parser.add_argument("--augment", choices=("basic", "trivial"), default="basic",
                        help="basic = crop/flip/rotate; trivial = basic + TrivialAugmentWide")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep = subparsers.add_parser("prepare", help="Create reproducible stratified split CSV files")
    prep.add_argument("--data-dir", required=True, help="Folder containing one subfolder per class")
    prep.add_argument("--output-dir", default="data/splits")
    prep.add_argument("--seed", type=int, default=SEED)

    fit = subparsers.add_parser("train", help="Train the frozen-backbone or fine-tuned ResNet-18")
    add_common(fit)
    add_training(fit)
    fit.add_argument("--mode", choices=("frozen", "finetune"), default="frozen")
    fit.add_argument("--learning-rate", type=float, default=None,
                     help=f"Default {FROZEN_HEAD_LR:g} (frozen head) / {FINETUNE_LR:g} (finetune backbone)")
    fit.add_argument("--skip-test", action="store_true", help="Do not evaluate on the test set")

    ev = subparsers.add_parser("evaluate", help="Evaluate a saved checkpoint (top-5, unsure, confusion)")
    add_common(ev, training=False)
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--run-name", required=True, help="Prefix for result files, e.g. frozen or finetune")
    ev.add_argument("--tta", action="store_true",
                    help="Average predictions of the center crop and its horizontal flip")

    cmp_ = subparsers.add_parser("compare", help="Compare evaluated runs (first = baseline)")
    cmp_.add_argument("--results-dir", default="results")
    cmp_.add_argument("--runs", nargs="+", default=["frozen", "finetune"])

    sw = subparsers.add_parser("sweep", help="Short fine-tuning runs at several learning rates")
    add_common(sw)
    add_training(sw)
    sw.add_argument("--learning-rates", type=float, nargs="+", default=list(SWEEP_LEARNING_RATES))
    sw.set_defaults(epochs=SWEEP_EPOCHS, warmup_epochs=1)
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "prepare":
        prepare_splits(args.data_dir, args.output_dir, args.seed)
    elif args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "compare":
        compare_runs(Path(args.results_dir), args.runs)
    elif args.command == "sweep":
        sweep(args)


if __name__ == "__main__":
    main()
