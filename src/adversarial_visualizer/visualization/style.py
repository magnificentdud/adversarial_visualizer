"""Matplotlib styling."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from adversarial_visualizer.config.defaults import FIGURES_DIR

COLORMAPS = {
    "perturbation": "RdBu_r",
    "heatmap": "viridis",
}

DEFAULT_FIGSIZE = (12.0, 4.0)
DEFAULT_DPI = 150


def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": DEFAULT_DPI,
            "savefig.dpi": DEFAULT_DPI,
            "font.size": 10,
        }
    )


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = DEFAULT_DPI) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def default_figure_path(name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR / name
