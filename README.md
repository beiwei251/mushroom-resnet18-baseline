# Mushroom Species Recognition with Transfer Learning

This project uses transfer learning to classify mushroom photographs into 106 species in the MO106 dataset. We compare ways of adapting an ImageNet-pretrained ResNet-18 to this task and evaluate every model on the same held-out test set.

**Baseline.** We freeze the ResNet-18 backbone and train only a new 106-class output layer (about 54K parameters). This measures how well the features learned from ImageNet distinguish mushroom species.

**Fine-tuning.** We fine-tune the whole network (11.2M parameters) with warmup and cosine learning-rate decay, a short learning-rate search, label smoothing and mixed precision. A second round raises the input size from 224 to 320 px and adds flip test-time augmentation.

| Test set (4,365 images) | Frozen baseline | Fine-tuned 224 | Fine-tuned 320 + TTA (final) |
| --- | --- | --- | --- |
| Accuracy | 0.593 | 0.797 | 0.844 |
| Top-5 accuracy | 0.863 | 0.940 | 0.957 |
| Macro-F1 | 0.584 | 0.785 | 0.835 |

Details are in the results sections below.

> This is an image-classification project, not a mushroom safety tool. A predicted species or confidence score must not be used to decide whether a mushroom is safe to eat.

## Project structure

```text
README.md
requirements.txt
src/
  config.py
  main.py
  model.py
  utils.py
  analysis.py   # Unsure threshold, confusion pairs, run comparison
  plots.py      # report figures
  gradcam.py    # Grad-CAM examples
  ensemble.py   # average saved predictions of several runs
  leakage.py    # near-duplicate check between train and test
data/
  README.md
  raw/          # put the extracted dataset here, or pass another path
  splits/       # generated stratified CSV manifests
checkpoints/    # generated model checkpoint; not committed to Git
demo/
  demo.py       # command-line demo
  demo.ipynb    # Colab notebook version of the demo
  images/       # sample input images
results/        # metrics, comparison tables, figures and demo predictions
```

## Dataset

Download MO106 from the [official KEPLAB page](https://keplab.mik.uni-pannon.hu/en/mo106eng) and extract it. The dataset page describes 29,100 images across 106 classes and gives the citation guidance. The dataset is not included in this repository.

The extracted directory must have one subfolder per class, with that class's images inside. The folder name is used as the label. For example:

```text
MO106/
  Amanita_example/
    image_001.jpg
  Boletus_example/
    image_002.jpg
```

## Setup

From the repository root, create and activate a virtual environment (Python 3.11+), install the CUDA build of PyTorch, then the rest of the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
# NVIDIA GPU (required for RTX 50-series such as the RTX 5070: CUDA 12.8+ build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# CPU only (enough for the demo):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, 'CUDA available:', torch.cuda.is_available())"
```

The first training run downloads the standard ImageNet ResNet-18 initialization from TorchVision. Training can run on CPU, but a CUDA-enabled GPU is recommended for speed.

## Reproduce the baseline

Run from the repository root. Replace `/path/to/MO106` with the extracted dataset directory on your computer:

```bash
python -m src.main prepare --data-dir /path/to/MO106 --output-dir data/splits --seed 42
python -m src.main train --data-dir /path/to/MO106 --splits-dir data/splits \
  --mode frozen --epochs 15 --batch-size 32 --seed 42
```

The split is stratified by class: 70% train, 15% validation, and 15% held-out test. The split manifests are generated from the original image paths; images are not duplicated. In the baseline, ResNet-18 starts from ImageNet weights, all backbone parameters and BatchNorm running statistics stay fixed, and only the final fully connected layer is optimized. Training uses 224×224 inputs, random resized crop / horizontal flip / rotation for training augmentation, ImageNet normalization, cross-entropy loss, AdamW, learning rate 0.001, weight decay 0.0001, and random seed 42. The best checkpoint is selected by validation macro-F1. These settings can be changed through command-line options and `src/config.py`.

## Fine-tuning (branch `fine-tune`)

Fine-tuning starts from the same ImageNet-pretrained ResNet-18 as the baseline (transfer learning, not training from scratch), replaces the last layer with a 106-class layer, and then updates the whole network. It reuses the exact same split, so it is directly comparable with the frozen baseline.

Fine-tuning defaults (`src/config.py`): 25 epochs, batch 64, AdamW, backbone LR 1e-4 and head LR 10x higher, 2-epoch linear warmup then cosine decay to zero (stepped every batch), label smoothing 0.1, mixed precision (AMP) on CUDA, shuffled training order every epoch, checkpoint chosen by validation macro-F1.

Run all steps from the repository root:

```bash
# 0. Split (skip if data/splits/*.csv is already committed: everyone must use the same files)
python -m src.main prepare --data-dir /path/to/MO106

# 1. Short learning-rate sweep: 8 epochs at backbone LR 3e-5, 1e-4, 3e-4, 1e-3.
#    Uses validation macro-F1 only; the test set is not touched. Prints the best LR.
python -m src.main sweep --data-dir /path/to/MO106

# 2. Full fine-tune with the best LR from step 1 (example: 1e-4)
python -m src.main train --data-dir /path/to/MO106 --mode finetune --learning-rate 1e-4

# 3. Re-evaluate the frozen baseline checkpoint with the new metrics (top-5, unsure, heatmap)
python -m src.main evaluate --data-dir /path/to/MO106 \
  --checkpoint checkpoints/resnet18_frozen_best.pth --run-name frozen

# 4. Side-by-side comparison
python -m src.main compare --runs frozen finetune

# 5. Report figures (results/figures/) and Grad-CAM examples (needs both checkpoints)
python -m src.plots --data-dir /path/to/MO106
python -m src.gradcam --data-dir /path/to/MO106

# 6. Higher input resolution (320 instead of 224), same settings otherwise
python -m src.main train --data-dir /path/to/MO106 --mode finetune --learning-rate 3e-4 \
  --image-size 320 --run-name finetune_320

# 7. Test-time augmentation: average the prediction of each image and its horizontal flip.
#    evaluate stores the Unsure threshold in the checkpoint, so use a copy.
cp checkpoints/resnet18_finetune_320_best.pth checkpoints/resnet18_finetune_320_tta_eval.pth
python -m src.main evaluate --data-dir /path/to/MO106 --tta \
  --checkpoint checkpoints/resnet18_finetune_320_tta_eval.pth --run-name finetune_320_tta

# 8. Average two evaluated runs (from the saved probabilities, no GPU needed)
python -m src.ensemble --runs finetune_tta finetune_320_tta --run-name ensemble_224_320_tta

# 9. Near-duplicate check between train and test, and scores without the duplicates
python -m src.leakage --data-dir /path/to/MO106
```

Step 2 evaluates the best checkpoint on the test set automatically. Each evaluation (steps 2 and 3) writes to `results/`:

- `<run>_test_metrics.json`: accuracy, top-5 accuracy, macro-F1, weighted-F1
- `<run>_test_confusion_heatmap.png` and `<run>_test_top10_confused_pairs.csv`
- `<run>_unsure.json`, `<run>_test_coverage_vs_accuracy.png/.csv`: the "Unsure" option. A confidence threshold is chosen on the validation set as the lowest one where the answered images reach 90% accuracy (`--unsure-target`); the test set reports how many images are answered and how accurate those answers are. The threshold is also saved into the checkpoint, so the demo prints "Unsure" for low-confidence photos.
- `<run>_val_*` / `<run>_test_probabilities.npz`: raw probabilities for further analysis
- `<run>_config.json` and `<run>_training_history.csv` (for training runs; history includes seconds per epoch)

Step 4 writes `results/comparison/`: `comparison.md` (metrics table, the baseline's 10 most-confused pairs with the fine-tuned counts, largest per-class F1 gains/drops) plus CSVs. `results/` is git-ignored, so use `git add -f` for the files you want to keep.

Step 5 writes `results/figures/`: test metrics bars, training curves, coverage vs accuracy, top-10 confused pairs, per-species F1, the LR sweep, the fine-tuned model's most confident errors, both confusion matrices, and `gradcam_examples.png` (layer4 Grad-CAM for images the frozen model gets wrong and the fine-tuned model gets right; `--n` sets how many).

Step 9 writes `results/leakage/`: `leakage_summary.json`, the flagged test images with their nearest training image, and `pairs_examples.png`.

Useful options: `--epochs`, `--batch-size`, `--num-workers` (default up to 8, 4 on Windows), `--warmup-epochs`, `--label-smoothing`, `--head-lr-multiplier`, `--no-amp`, `--run-name`, `--image-size` (default 224), `--augment` (`basic` by default; `trivial` adds TrivialAugmentWide, which also changes colours and was not used for the results below), `--tta` (evaluate only). Do not compare models trained on different test splits.

## Baseline results

Using seed 42, the 29,100 images were stratified into 20,370 training, 4,365 validation and 4,365 test images. The best validation macro-F1 was 0.5765 at epoch 12. On the held-out test set, accuracy was 0.5929, macro-F1 was 0.5838 and weighted F1 was 0.5924. Re-evaluating the released checkpoint with the current code gives the same accuracy (0.5929; macro-F1 0.5839, weighted F1 0.5927).

## Fine-tuning results

The learning-rate sweep (8 epochs each, validation macro-F1) gave 0.7021 for 3e-5, 0.7546 for 1e-4, 0.7708 for 3e-4 and 0.7618 for 1e-3, so the full run used a backbone LR of 3e-4 for 25 epochs. Training took 20.5 minutes on an RTX 5070 (about 48 s per epoch); the best validation macro-F1 was 0.8058 at the last epoch. Test results on the same split:

| Test set | Frozen baseline | Fine-tuned |
| --- | --- | --- |
| Accuracy | 0.5929 | 0.7973 |
| Top-5 accuracy | 0.8625 | 0.9400 |
| Macro-F1 | 0.5839 | 0.7850 |
| Weighted F1 | 0.5927 | 0.7956 |
| Unsure: images answered | 36.2% | 81.7% |
| Unsure: accuracy on answered | 88.8% | 89.5% |

Every one of the 106 species has a higher test F1 after fine-tuning. The hardest pair is still *Pleurotus ostreatus* vs *P. pulmonarius*. Full tables are in `results/comparison/comparison.md` and the figures in `results/figures/`.

### Higher resolution and test-time augmentation

Training the same model at 320×320 instead of 224×224 (LR 3e-4, 25 epochs, same augmentation, 41 minutes, about 97 s per epoch) gave the largest further gain. Flip TTA adds a little on top. Averaging the 224 and 320 models did not beat the 320 model alone, so the final model is the 320 model with TTA.

| Test set | Frozen | Fine-tuned 224 | 224 + TTA | Fine-tuned 320 | 320 + TTA | Ensemble 224+320, TTA |
| --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 0.5929 | 0.7973 | 0.8060 | 0.8410 | 0.8442 | 0.8428 |
| Top-5 accuracy | 0.8625 | 0.9400 | 0.9450 | 0.9540 | 0.9569 | 0.9620 |
| Macro-F1 | 0.5839 | 0.7850 | 0.7945 | 0.8307 | 0.8345 | 0.8327 |
| Weighted F1 | 0.5927 | 0.7956 | 0.8046 | 0.8401 | 0.8436 | 0.8421 |
| Unsure: images answered | 36.2% | 81.7% | 82.7% | 87.9% | 89.1% | 90.1% |
| Unsure: accuracy on answered | 88.8% | 89.5% | 89.5% | 90.4% | 90.4% | 89.5% |
| Accuracy, clean subset | 0.5734 | 0.7755 | 0.7855 | 0.8238 | 0.8275 | 0.8252 |
| Macro-F1, clean subset | 0.5649 | 0.7618 | 0.7729 | 0.8124 | 0.8168 | 0.8141 |

All runs are in `results/comparison/final_table.csv`.

### Near-duplicates between train and test

MO106 has no observation IDs, and the split is by image, so several photos of the same mushroom can end up in both train and test. `src.leakage` compares every test image with every training image using a 64-bit difference hash and ImageNet ResNet-18 features (not our trained models). 556 of the 4,365 test images (12.7%) have a training image with cosine similarity of at least 0.90 or a hash distance of at most 5; in the pairs we looked at, these are usually the same specimen photographed at the same time. Removing them lowers accuracy by about 2 points for every model (the "clean subset" rows above), so the gain from fine-tuning does not depend on them.

### Comparison with the MO106 paper

Kiss and Czúni, who built MO106, report 78% accuracy for EfficientNet-B0 at 224 px with ImageNet weights, and 92.6% at best with EfficientNet-B5 at 456 px, Noisy Student weights and training on a growing number of classes. They report validation accuracy only (35 images per class) and have no separate test set; our numbers are on a held-out test set. Our ResNet-18 at 224 px is in the same range as their B0, and the larger part of their gain comes from the bigger network and higher resolution.

## Demo

The demo loads a trained checkpoint, predicts the sample images in `demo/images/`, prints the top five species for each image and writes the predictions to `results/demo_predictions.csv`. It does not retrain the model and runs on CPU in a few seconds.

1. Complete the setup above.
2. Download the final model ([release v2.1.0](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v2.1.0/resnet18_finetune_320_best.pth)) and save it as `checkpoints/resnet18_finetune_320_best.pth`. See [Trained model](#trained-model) for the other checkpoints.
3. From the repository root, run:

```bash
python -m demo.demo --image demo/images
```

Use `--image path/to/photo.jpg` for a single image, `--checkpoint` to choose another checkpoint and `--cpu` to force CPU. The demo is run as a module (`python -m demo.demo`) so it can import the code in `src/`.

You can also [open the demo in Google Colab](https://colab.research.google.com/github/beiwei251/mushroom-resnet18-baseline/blob/main/demo/demo.ipynb) and run the cells in order; they download the code and the final checkpoint and save the predictions as a CSV.

The included `demo/images/mushroom_photo.jpg` is a user-provided photograph with no verified species label, and `synthetic_mushroom.png` is a synthetic illustration. Predictions are model estimates, not verified identification.

### Expected output

With the final 320 px checkpoint on CPU:

```text
Unsure threshold: 0.17

mushroom_photo.jpg
  1. Tricholoma murrillianum: 45.1%
  2. Amanita phalloides: 8.7%
  3. Amanita calyptroderma: 7.3%
  4. Boletus rex-veris: 2.5%
  5. Amanita velosa: 2.0%

synthetic_mushroom.png
  Unsure: top-1 confidence 4.9% is below 17.4%. Likely candidates:
  1. Panaeolus papilionaceus: 4.9%
  2. Tapinella atrotomentosa: 4.5%
  3. Psilocybe cubensis: 4.4%
  4. Entoloma abortivum: 3.7%
  5. Crucibulum laeve: 3.4%

Saved predictions to results/demo_predictions.csv
Species predictions are model estimates, not safety or edibility advice.
```

The model answers "Unsure" when its top probability is below the threshold stored in the checkpoint, as for the synthetic image above. Probabilities can differ slightly on GPU. `results/demo_predictions.csv` has one row per image and rank (`image`, `rank`, `class_name`, `probability`).

## Trained model

**Final model (recommended):** the fine-tuned 320 px checkpoint below, used by the demo by default.

**Frozen baseline:** [Download the trained checkpoint](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v1.0.0/resnet18_frozen_best.pth) (42.92 MB). Save it to `checkpoints/resnet18_frozen_best.pth`.

**Fine-tuned model:** [Download the fine-tuned checkpoint](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v2.0.0/resnet18_finetune_best.pth) (42.92 MB, [release v2.0.0](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/tag/v2.0.0)). Save it to `checkpoints/resnet18_finetune_best.pth` and pass it to the demo with `--checkpoint`. It also stores the "Unsure" threshold, so the demo prints "Unsure" for low-confidence photos.

**Fine-tuned model, 320 px:** [Download the 320 px checkpoint](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v2.1.0/resnet18_finetune_320_best.pth) (42.92 MB, [release v2.1.0](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/tag/v2.1.0)). Save it to `checkpoints/resnet18_finetune_320_best.pth` (the demo default). The demo reads the input size from the checkpoint. The stored Unsure threshold (0.174) is the one chosen without TTA, and the demo does not use TTA.

The checkpoint contains the model weights, ordered class labels, input size, training mode, and selected validation score. Load it with the supplied demo rather than constructing the network manually.

## Acknowledgments

- Dataset: [MO106 mushroom image dataset](https://keplab.mik.uni-pannon.hu/en/mo106eng), Image Processing Laboratory, University of Pannonia / KEPLAB. Follow the dataset page's citation guidance when presenting or publishing results.
- Model architecture and ImageNet initialization: [TorchVision ResNet-18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- Framework and model saving/loading: [PyTorch](https://pytorch.org/tutorials/beginner/saving_loading_models.html).
