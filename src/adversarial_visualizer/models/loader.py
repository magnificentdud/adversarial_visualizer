"""Model loading and inference."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from adversarial_visualizer.core.device import get_device
from adversarial_visualizer.models.registry import MODEL_REGISTRY


def load_pretrained_weights(model: nn.Module, path: str | Path) -> None:
    """Load checkpoint weights into model."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=False)


def load_model(
    name: str,
    device: torch.device | str | None = None,
    weights_path: str | Path | None = None,
    num_classes: int = 10,
) -> nn.Module:
    """Load a registered model in eval mode on the given device."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY)}")
    device = get_device(str(device) if device else None) if device is None else torch.device(device)
    builder = MODEL_REGISTRY[name]
    model = builder(num_classes) if name in ("resnet18", "vgg16") else builder()
    if weights_path:
        load_pretrained_weights(model, weights_path)
    model.to(device)
    model.eval()
    return model


def predict(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Run inference and return logits and predicted class."""
    with torch.no_grad():
        logits = model(x)
        pred = int(logits.argmax(dim=1).item())
    return logits, pred


def evaluate_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    max_batches: int | None = None,
) -> float:
    """Compute classification accuracy on a dataloader subset."""
    device = torch.device(device)
    correct = 0
    total = 0
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            preds_batch = model(x).argmax(dim=1)
        correct += (preds_batch == y).sum().item()
        total += y.size(0)
        if max_batches is not None and i + 1 >= max_batches:
            break
    return correct / total if total else 0.0
