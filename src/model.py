"""ResNet-18 model construction for frozen-feature and fine-tuning runs."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def create_model(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Create a ResNet-18 classifier.

    The baseline uses ImageNet-pretrained features with every backbone
    parameter frozen; only the replacement fully connected layer is trained.
    """
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
