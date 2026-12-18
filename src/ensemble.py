"""Average the saved softmax outputs of several evaluated runs and score the result.

Each run must have been evaluated already (results/<run>_{val,test}_probabilities.npz).
The output is written like any other run, so `compare` and the plots can use it.

    python -m src.ensemble --runs finetune_tta finetune_320_tta --run-name ensemble_224_320_tta
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.analysis import confusion_report, unsure_analysis
from src.config import UNSURE_TARGET_ACCURACY
from src.utils import save_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--unsure-target", type=float, default=UNSURE_TARGET_ACCURACY)
    args = parser.parse_args()

    results = Path(args.results_dir)
    classes = json.loads((Path(args.splits_dir) / "classes.json").read_text(encoding="utf-8"))
    for split in ("val", "test"):
        loaded = [np.load(results / f"{run}_{split}_probabilities.npz") for run in args.runs]
        labels = loaded[0]["labels"]
        for item in loaded[1:]:
            assert (item["labels"] == labels).all(), f"{split}: runs were evaluated on different images"
        probs = np.mean([item["probabilities"] for item in loaded], axis=0)
        metrics = save_evaluation(labels, probs, classes, results, f"{args.run_name}_{split}")
        print(f"{args.run_name} {split}: " + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

    unsure = unsure_analysis(results / f"{args.run_name}_val_probabilities.npz",
                             results / f"{args.run_name}_test_probabilities.npz",
                             results, args.run_name, args.unsure_target)
    print(f"Unsure threshold {unsure['threshold_chosen_on_validation']:.3f}: test answers "
          f"{unsure['test']['coverage']:.1%} with {unsure['test']['answered_accuracy']:.1%} accuracy")
    confusion_report(results, args.run_name)
    (results / f"{args.run_name}_config.json").write_text(
        json.dumps({"ensemble_of": args.runs}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
