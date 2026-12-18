"""Predict mushroom species from one image or every image in a folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.config import IMAGE_SIZE
from src.model import create_model
from src.utils import (
    IMAGE_EXTENSIONS, load_rgb_image, make_transforms, select_device, write_prediction_csv,
)


def display_path(path: Path) -> str:
    # Relative to the current folder when possible, so the CSV does not contain local user paths.
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.name


def predict_image(model, image_path: Path, transform, class_names: list[str], device, top_k: int):
    # Convert to RGB and apply the same preprocessing used for validation.
    image = transform(load_rgb_image(image_path)).unsqueeze(0).to(device)
    # Disable gradients for inference and rank the model scores.
    with torch.no_grad():
        probabilities = torch.softmax(model(image), dim=1)[0]
    values, indices = probabilities.topk(min(top_k, len(class_names)))
    return [
        {"image": display_path(image_path), "rank": rank,
         "class_name": class_names[int(index)], "probability": float(value)}
        for rank, (value, index) in enumerate(zip(values.cpu(), indices.cpu()), start=1)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Image file or folder of images")
    parser.add_argument("--checkpoint", default="checkpoints/resnet18_finetune_320_best.pth")
    parser.add_argument("--output", default="results/demo_predictions.csv")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--unsure-threshold", type=float, default=None,
                        help="Say 'Unsure' when the top-1 probability is below this. Default: the "
                             "threshold stored in the checkpoint by `src.main evaluate`, if any.")
    args = parser.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    # Restore the trained weights and the class order stored in the checkpoint.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]
    device = select_device(args.cpu)
    model = create_model(len(class_names), pretrained=False, freeze_backbone=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    # Accept either a single image or all supported images in a directory.
    if image_path.is_file():
        image_paths = [image_path]
    elif image_path.is_dir():
        image_paths = sorted(p for p in image_path.rglob("*")
                             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        raise FileNotFoundError(f"Input not found: {image_path}")
    if not image_paths:
        raise ValueError(f"No supported images found in {image_path}")

    threshold = args.unsure_threshold
    if threshold is None:
        threshold = checkpoint.get("unsure_threshold")
    if threshold is not None:
        print(f"Unsure threshold: {threshold:.2f}")

    transform = make_transforms(False, int(checkpoint.get("image_size", IMAGE_SIZE)))
    rows = []
    for path in image_paths:
        results = predict_image(model, path, transform, class_names, device, args.top_k)
        rows.extend(results)
        print(f"\n{path.name}")
        if threshold is not None and results[0]["probability"] < threshold:
            print(f"  Unsure: top-1 confidence {results[0]['probability']:.1%} is below "
                  f"{threshold:.1%}. Likely candidates:")
        for result in results:
            print(f"  {result['rank']}. {result['class_name']}: {result['probability']:.1%}")
    # Save one CSV row per image and predicted rank.
    write_prediction_csv(rows, args.output)
    print(f"\nSaved predictions to {args.output}")
    print("Species predictions are model estimates, not safety or edibility advice.")


if __name__ == "__main__":
    main()
