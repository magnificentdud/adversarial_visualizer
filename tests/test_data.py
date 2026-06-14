"""Data loading tests."""

import torch

from adversarial_visualizer.data.transforms import clamp_valid_range, denormalize, normalize


def test_denormalize_normalize_roundtrip():
    x = torch.rand(1, 3, 32, 32)
    x_norm = normalize(x)
    x_back = denormalize(x_norm)
    assert x_back.shape == x.shape


def test_clamp_valid_range():
    x = torch.tensor([[[[-0.5, 0.5, 1.5]]]])
    out = clamp_valid_range(x)
    assert out.min() >= 0.0
    assert out.max() <= 1.0
