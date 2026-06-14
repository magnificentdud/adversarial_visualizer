"""Perturbation visualization."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from adversarial_visualizer.data.transforms import denormalize, tensor_to_numpy
from adversarial_visualizer.visualization.style import COLORMAPS, DEFAULT_FIGSIZE, apply_style


def _perturbation_display(perturbation: torch.Tensor, scale_factor: float = 10.0) -> np.ndarray:
    p = perturbation.detach().cpu()
    if p.dim() == 4:
        p = p[0]
    p = denormalize(p) if p.abs().max() <= 2 else p
    arr = p.permute(1, 2, 0).numpy()
    arr = arr * scale_factor + 0.5
    return np.clip(arr, 0, 1)


def plot_perturbation(
    clean: torch.Tensor,
    adv: torch.Tensor,
    scale_factor: float = 10.0,
    ax: Axes | None = None,
) -> Axes:
    perturbation = adv - clean
    arr = _perturbation_display(perturbation, scale_factor)
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3, 3))
    ax.imshow(arr)
    ax.set_title("Perturbation (scaled)")
    ax.axis("off")
    return ax


def plot_perturbation_heatmap(
    perturbation: torch.Tensor,
    ax: Axes | None = None,
) -> Axes:
    p = perturbation.detach().cpu()
    if p.dim() == 4:
        p = p[0]
    magnitude = p.norm(p=2, dim=0).numpy()
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3, 3))
    im = ax.imshow(magnitude, cmap=COLORMAPS["heatmap"])
    ax.set_title("Perturbation magnitude")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)
    return ax


def plot_perturbation_figure(
    perturbation: torch.Tensor,
    scale_factor: float = 10.0,
) -> Figure:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=DEFAULT_FIGSIZE)
    arr = _perturbation_display(perturbation, scale_factor)
    axes[0].imshow(arr)
    axes[0].set_title("Scaled perturbation")
    axes[0].axis("off")
    magnitude = perturbation.detach().cpu()
    if magnitude.dim() == 4:
        magnitude = magnitude[0]
    mag = magnitude.norm(p=2, dim=0).numpy()
    im = axes[1].imshow(mag, cmap=COLORMAPS["heatmap"])
    axes[1].set_title("Heatmap")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    return fig
