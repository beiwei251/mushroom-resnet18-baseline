"""Shared settings for the reproducible ResNet-18 baseline."""

SEED = 42
IMAGE_SIZE = 224
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
BATCH_SIZE = 32
EPOCHS = 15
FROZEN_HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 2

# Standard normalization used by the ImageNet-pretrained ResNet-18 weights.
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
