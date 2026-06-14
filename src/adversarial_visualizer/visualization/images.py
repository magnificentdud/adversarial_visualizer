"""Image plotting utilities."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from adversarial_visualizer.data.transforms import tensor_to_numpy
from adversarial_visualizer.visualization.style import DEFAULT_FIGSIZE, apply_style


def show_tensor_image(
    tensor: torch.Tensor,
    title: str = "",
    ax: Axes | None = None,
) -> Axes:
    img = tensor_to_numpy(tensor)
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3, 3))
    ax.imshow(np.clip(img, 0, 1))
    ax.set_title(title)
    ax.axis("off")
    return ax


def plot_image_grid(
    images: Sequence[torch.Tensor],
    titles: Sequence[str] | None = None,
    ncols: int = 3,
) -> Figure:
    apply_style()
    n = len(images)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes_flat = np.array(axes).reshape(-1)
    for i, img_t in enumerate(images):
        show_tensor_image(img_t, title=titles[i] if titles else "", ax=axes_flat[i])
    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.tight_layout()
    return fig
