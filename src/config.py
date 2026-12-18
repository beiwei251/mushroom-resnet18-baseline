"""Shared settings for the reproducible ResNet-18 baseline and fine-tuning runs."""

import os

SEED = 42
IMAGE_SIZE = 224
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4
# Data loading is usually the bottleneck on a fast GPU, so use up to 8 CPU workers.
# On Windows every worker is a separate process that loads the CUDA libraries again;
# 8 train + 8 validation workers ran out of page file on an RTX 5070 machine, 4 was as fast.
NUM_WORKERS = 4 if os.name == "nt" else min(8, os.cpu_count() or 2)

# Frozen baseline (same settings as the original run).
EPOCHS = 15
FROZEN_HEAD_LR = 1e-3

# Full fine-tuning.
FINETUNE_EPOCHS = 25
FINETUNE_BATCH_SIZE = 64
FINETUNE_LR = 1e-4            # backbone learning rate
HEAD_LR_MULTIPLIER = 10.0     # the new 106-class layer learns 10x faster than the backbone
WARMUP_EPOCHS = 2             # linear warmup, then cosine decay to zero
LABEL_SMOOTHING = 0.1

# Short learning-rate sweep for fine-tuning (backbone LR; the head uses the multiplier).
SWEEP_LEARNING_RATES = (3e-5, 1e-4, 3e-4, 1e-3)
SWEEP_EPOCHS = 8

# "Unsure" option: the lowest confidence threshold whose answered validation
# predictions reach this accuracy is used on the test set and in the demo.
UNSURE_TARGET_ACCURACY = 0.90

# Standard normalization used by the ImageNet-pretrained ResNet-18 weights.
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
