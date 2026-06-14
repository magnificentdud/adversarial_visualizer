"""Shared pytest fixtures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pytest
import torch
import torch.nn as nn

from adversarial_visualizer.core.device import set_seed


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


@pytest.fixture
def tiny_cnn() -> TinyCNN:
    model = TinyCNN()
    model.eval()
    return model


@pytest.fixture
def fake_batch() -> tuple[torch.Tensor, torch.Tensor]:
    set_seed(42)
    x = torch.rand(4, 3, 32, 32)
    from adversarial_visualizer.data.transforms import normalize

    x = normalize(x)
    y = torch.tensor([0, 1, 2, 3])
    return x, y


@pytest.fixture
def device() -> torch.device:
    return torch.device("cpu")
