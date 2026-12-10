# Mushroom Species Recognition with Transfer Learning

This project uses transfer learning to classify mushroom photographs into 106 species in the MO106 dataset. We compare two ways of adapting an ImageNet-pretrained ResNet-18 to this task.

**Baseline.** We freeze the ResNet-18 backbone and train only a new 106-class output layer. This measures how well the features learned from ImageNet distinguish mushroom species.

**Fine-tuning.** We plan to fine-tune the pretrained backbone together with the output layer so the model can learn features specific to mushrooms. We will compare both models on the same held-out test set using accuracy and macro-F1 to evaluate whether fine-tuning improves classification.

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
data/
  README.md
  raw/          # put the extracted dataset here, or pass another path
  splits/       # generated stratified CSV manifests
checkpoints/    # generated model checkpoint; not committed to Git
demo/
  demo.py
results/        # generated metrics and demo predictions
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

The versions in `requirements.txt` were tested with Python 3.12. From the repository root, create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first training run downloads the standard ImageNet ResNet-18 initialization from TorchVision. Training can run on CPU, but a CUDA-enabled GPU is recommended for speed.

### Google Colab

For a guided Colab run, open `notebooks/train_baseline_colab.ipynb`. Before running its cells, upload both `mushroom-baseline-starter.zip` and your MO106 ZIP archive to a folder such as `My Drive/mushroom_project/`. The notebook mounts Drive, copies the archives to the Colab VM, extracts them, and trains the baseline. It asks you to set `DATA_DIR` to the extracted folder that directly contains the class/label folders.

## Reproduce the baseline

Run from the repository root. Replace `/path/to/MO106` with the extracted dataset directory on your computer:

```bash
python -m src.main prepare --data-dir /path/to/MO106 --output-dir data/splits --seed 42
python -m src.main train --data-dir /path/to/MO106 --splits-dir data/splits \
  --mode frozen --epochs 15 --batch-size 32 --seed 42
```

The split is stratified by class: 70% train, 15% validation, and 15% held-out test. The split manifests are generated from the original image paths; images are not duplicated. In the baseline, ResNet-18 starts from ImageNet weights, all backbone parameters and BatchNorm running statistics stay fixed, and only the final fully connected layer is optimized. Training uses 224×224 inputs, random resized crop / horizontal flip / rotation for training augmentation, ImageNet normalization, cross-entropy loss, AdamW, learning rate 0.001, weight decay 0.0001, and random seed 42. The best checkpoint is selected by validation macro-F1. These settings can be changed through command-line options and `src/config.py`.

For a later full fine-tuning comparison, reuse the exact same split and run:

```bash
python -m src.main train --data-dir /path/to/MO106 --splits-dir data/splits \
  --mode finetune --epochs 15 --batch-size 32 --learning-rate 0.0001 --seed 42
```

Training writes checkpoints to `checkpoints/` and metrics to `results/`: accuracy, macro-F1, weighted-F1, per-class precision/recall/F1, confusion matrices, and per-epoch loss/validation history. Do not compare models trained on different test splits.

## Baseline results

Using seed 42, the 29,100 images were stratified into 20,370 training, 4,365 validation and 4,365 test images. The best validation macro-F1 was 0.5765 at epoch 12. On the held-out test set, accuracy was 0.5929, macro-F1 was 0.5838 and weighted F1 was 0.5924. These results describe the frozen baseline; fine-tuning was not run.

## Demo

Download the trained baseline checkpoint from the link below and save it as `checkpoints/resnet18_frozen_best.pth`. The demo does not retrain the model. The included `demo/images/synthetic_mushroom.png` is a synthetic illustration for checking the workflow, not an example from the dataset; its predictions are not meaningful species identification.

```bash
python -m demo.demo --image demo/images/synthetic_mushroom.png \
  --checkpoint checkpoints/resnet18_frozen_best.pth
```

To classify every supported image in a folder:

```bash
python -m demo.demo --image demo/images \
  --checkpoint checkpoints/resnet18_frozen_best.pth
```

### Expected output

The command prints the top five predicted labels and their model probabilities, for example:

```text
mushroom.jpg
  1. <predicted label>: 42.1%
  2. <another label>: 18.7%
  ...
Saved predictions to results/demo_predictions.csv
```

The exact labels and probabilities depend on the input image and the trained checkpoint. `results/demo_predictions.csv` contains one row per image and rank.

## Trained model

**Download:** [Download the trained checkpoint](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v1.0.0/resnet18_frozen_best.pth) (42.92 MB). Save it to `checkpoints/resnet18_frozen_best.pth`.

The checkpoint contains the model weights, ordered class labels, input size, training mode, and selected validation score. Load it with the supplied demo rather than constructing the network manually.

## Acknowledgments

- Dataset: [MO106 mushroom image dataset](https://keplab.mik.uni-pannon.hu/en/mo106eng), Image Processing Laboratory, University of Pannonia / KEPLAB. Follow the dataset page's citation guidance when presenting or publishing results.
- Model architecture and ImageNet initialization: [TorchVision ResNet-18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- Framework and model saving/loading: [PyTorch](https://pytorch.org/tutorials/beginner/saving_loading_models.html).
