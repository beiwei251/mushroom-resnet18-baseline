# Model checkpoints

Download the checkpoints from the GitHub releases and save them in this directory:

| File | Model | Release |
| --- | --- | --- |
| `resnet18_finetune_320_best.pth` | Final model: full fine-tuning, 320 px (demo default) | [v2.1.0](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v2.1.0/resnet18_finetune_320_best.pth) |
| `resnet18_finetune_best.pth` | Full fine-tuning, 224 px | [v2.0.0](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v2.0.0/resnet18_finetune_best.pth) |
| `resnet18_frozen_best.pth` | Frozen baseline, 224 px | [v1.0.0](https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v1.0.0/resnet18_frozen_best.pth) |

Each checkpoint contains the model weights, the class labels and the input size; the fine-tuned ones also store the "Unsure" threshold. Each was selected by validation macro-F1.
