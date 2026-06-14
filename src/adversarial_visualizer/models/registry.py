"""Model registry."""

from __future__ import annotations

from collections.abc import Callable

import torch.nn as nn

from adversarial_visualizer.models.pretrained import build_resnet18, build_vgg16

MODEL_REGISTRY: dict[str, Callable[[], nn.Module]] = {
    "resnet18": build_resnet18,
    "vgg16": build_vgg16,
}
