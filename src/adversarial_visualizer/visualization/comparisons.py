"""Comparison plots for clean vs adversarial."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from adversarial_visualizer.attacks.base import AttackResult
from adversarial_visualizer.visualization.images import show_tensor_image
from adversarial_visualizer.visualization.perturbations import plot_perturbation
from adversarial_visualizer.visualization.style import DEFAULT_FIGSIZE, apply_style


def plot_clean_adv_pair(
    result: AttackResult,
    class_names: Sequence[str] | None = None,
    scale_factor: float = 10.0,
) -> Figure:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=DEFAULT_FIGSIZE)

    clean_title = "Clean"
    adv_title = "Adversarial"
    if class_names:
        clean_title += f"\n({class_names[result.clean_pred]})"
        adv_title += f"\n({class_names[result.adv_pred]})"

    show_tensor_image(result.clean_input, title=clean_title, ax=axes[0])
    plot_perturbation(result.clean_input, result.adv_input, scale_factor=scale_factor, ax=axes[1])
    show_tensor_image(result.adv_input, title=adv_title, ax=axes[2])
    fig.suptitle(
        f"{result.attack_name.upper()} ε={result.epsilon:.3f} — "
        f"{'SUCCESS' if result.success else 'FAILED'}"
    )
    fig.tight_layout()
    return fig


def plot_attack_comparison(
    result_fgsm: AttackResult,
    result_pgd: AttackResult,
    class_names: Sequence[str] | None = None,
    scale_factor: float = 10.0,
) -> Figure:
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for row, result in enumerate([result_fgsm, result_pgd]):
        clean_title = f"{result.attack_name.upper()} Clean"
        adv_title = f"{result.attack_name.upper()} Adv"
        if class_names:
            clean_title += f"\n({class_names[result.clean_pred]})"
            adv_title += f"\n({class_names[result.adv_pred]})"
        show_tensor_image(result.clean_input, title=clean_title, ax=axes[row, 0])
        plot_perturbation(
            result.clean_input, result.adv_input, scale_factor=scale_factor, ax=axes[row, 1]
        )
        show_tensor_image(result.adv_input, title=adv_title, ax=axes[row, 2])
    fig.tight_layout()
    return fig
