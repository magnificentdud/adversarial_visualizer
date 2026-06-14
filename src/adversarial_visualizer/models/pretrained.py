"""Pretrained CNN builders for CIFAR-10."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def _adapt_for_cifar10(model: nn.Module, num_classes: int = 10) -> nn.Module:
    """Replace classifier head for 32x32 CIFAR-10 inputs."""
    if hasattr(model, "fc"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif hasattr(model, "classifier"):
        if isinstance(model.classifier, nn.Sequential):
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
        else:
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)
    return model


def build_resnet18(num_classes: int = 10) -> nn.Module:
    """Build ResNet18 adapted for CIFAR-10."""
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return _adapt_for_cifar10(model, num_classes)


def build_vgg16(num_classes: int = 10) -> nn.Module:
    """Build VGG16 adapted for CIFAR-10."""
    model = models.vgg16(weights=None)
    return _adapt_for_cifar10(model, num_classes)
