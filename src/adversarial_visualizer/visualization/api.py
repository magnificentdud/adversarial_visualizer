"""Web-safe visualization API (numpy / PIL / base64)."""

from __future__ import annotations

import base64
import io
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from adversarial_visualizer.attacks.base import AttackResult
from adversarial_visualizer.core.metrics import perturbation_l2, perturbation_linf
from adversarial_visualizer.data.transforms import denormalize, tensor_to_numpy


def _get_heatmap_colormap(theme: str) -> str:
    from adversarial_visualizer.webapp.theme import get_heatmap_colormap

    return get_heatmap_colormap(theme)


def _apply_colormap(magnitude: np.ndarray, cmap_name: str) -> np.ndarray:
    """Map scalar magnitude to RGB using matplotlib colormap without pyplot."""
    import matplotlib

    cmap = matplotlib.colormaps[cmap_name]
    normalized = magnitude / (magnitude.max() + 1e-8)
    colored = cmap(normalized)[:, :, :3]
    return (colored * 255).astype(np.uint8)


def tensor_to_image_array(tensor: torch.Tensor, denorm: bool = True) -> np.ndarray:
    """Convert tensor to H×W×3 uint8."""
    t = tensor.detach().cpu()
    if t.dim() == 4:
        t = t[0]
    if denorm:
        t = denormalize(t)
        t = torch.clamp(t, 0.0, 1.0)
    arr = t.permute(1, 2, 0).numpy()
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


def tensor_to_pil(tensor: torch.Tensor, denorm: bool = True) -> Image.Image:
    return Image.fromarray(tensor_to_image_array(tensor, denorm=denorm))


def array_to_base64(arr: np.ndarray, fmt: str = "PNG") -> str:
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    pil = Image.fromarray(arr)
    return pil_to_base64(pil, fmt=fmt)


def pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _perturbation_array(perturbation: torch.Tensor, scale_factor: float) -> np.ndarray:
    p = perturbation.detach().cpu()
    if p.dim() == 4:
        p = p[0]
    arr = p.permute(1, 2, 0).numpy()
    arr = arr * scale_factor + 0.5
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


def _heatmap_array(perturbation: torch.Tensor, theme: str = "dark") -> np.ndarray:
    p = perturbation.detach().cpu()
    if p.dim() == 4:
        p = p[0]
    magnitude = p.norm(p=2, dim=0).numpy()
    return _apply_colormap(magnitude, _get_heatmap_colormap(theme))


def render_attack_panel(
    result: AttackResult,
    class_names: Sequence[str] | None = None,
    scale_factor: float = 10.0,
    theme: str = "dark",
) -> dict[str, str]:
    """Return base64-encoded images for webapp display."""
    clean_b64 = pil_to_base64(tensor_to_pil(result.clean_input))
    adv_b64 = pil_to_base64(tensor_to_pil(result.adv_input))
    pert_b64 = array_to_base64(_perturbation_array(result.perturbation, scale_factor))
    heatmap_b64 = array_to_base64(_heatmap_array(result.perturbation, theme=theme))
    labels = {
        "clean_label": class_names[result.clean_pred] if class_names else str(result.clean_pred),
        "adv_label": class_names[result.adv_pred] if class_names else str(result.adv_pred),
    }
    return {
        "clean_b64": clean_b64,
        "adv_b64": adv_b64,
        "pert_b64": pert_b64,
        "heatmap_b64": heatmap_b64,
        **labels,
    }


def render_comparison_row(
    results: list[AttackResult],
    class_names: Sequence[str] | None = None,
    scale_factor: float = 10.0,
    theme: str = "dark",
) -> list[str]:
    return [
        render_attack_panel(r, class_names, scale_factor, theme)["adv_b64"] for r in results
    ]


def metrics_to_dict(result: AttackResult) -> dict:
    return {
        "clean_pred": result.clean_pred,
        "adv_pred": result.adv_pred,
        "success": result.success,
        "linf": perturbation_linf(result.perturbation),
        "l2": perturbation_l2(result.perturbation),
        "epsilon": result.epsilon,
        "attack_name": result.attack_name,
    }


def figure_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 PNG."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=120)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def sweep_curve_to_base64(epsilons: list[float], success_rates: list[float]) -> str:
    """Render sweep curve without keeping figure open."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epsilons, success_rates, marker="o")
    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Success Rate")
    ax.set_title("Attack Success vs Epsilon")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    b64 = figure_to_base64(fig)
    plt.close(fig)
    return b64
