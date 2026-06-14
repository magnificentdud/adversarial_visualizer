"""Epsilon sweep experiments."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from adversarial_visualizer.config.schema import AttackConfig, ExperimentConfig
from adversarial_visualizer.core.device import get_device, set_seed
from adversarial_visualizer.core.metrics import (
    compute_success_rate,
    perturbation_l2,
    perturbation_linf,
)
from adversarial_visualizer.core.pipeline import AdversarialPipeline
from adversarial_visualizer.data.datasets import get_sample_batch, load_cifar10
from adversarial_visualizer.experiments.results import SweepResult
from adversarial_visualizer.models.loader import evaluate_accuracy
from adversarial_visualizer.visualization.style import apply_style


def run_epsilon_sweep(config: ExperimentConfig) -> SweepResult:
    set_seed(config.seed)
    device = get_device(config.device)
    loader = load_cifar10(batch_size=config.batch_size, train=False, download=True)
    x, y = get_sample_batch(loader, config.num_samples, device)

    attack_config = AttackConfig(attack_name=config.attack_name, epsilon=0.0)  # type: ignore[arg-type]
    pipeline = AdversarialPipeline(config.model_name, attack_config, device=device)
    clean_accuracy = evaluate_accuracy(pipeline.model, loader, device, max_batches=3)

    success_rates: list[float] = []
    avg_l2: list[float] = []
    avg_linf: list[float] = []

    for eps in config.epsilons:
        pipeline.attack_config.epsilon = eps
        pipeline._refresh_attack()
        results = pipeline.run_batch(x, y)
        success_rates.append(compute_success_rate(results))
        avg_l2.append(sum(perturbation_l2(r.perturbation) for r in results) / len(results))
        avg_linf.append(sum(perturbation_linf(r.perturbation) for r in results) / len(results))

    return SweepResult(
        model_name=config.model_name,
        attack_name=config.attack_name,
        epsilons=list(config.epsilons),
        success_rates=success_rates,
        avg_l2=avg_l2,
        avg_linf=avg_linf,
        clean_accuracy=clean_accuracy,
        num_samples=config.num_samples,
        seed=config.seed,
    )


def plot_sweep_curves(result: SweepResult) -> Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(result.epsilons, result.success_rates, marker="o", label="Success rate")
    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Success Rate")
    ax.set_title(f"{result.attack_name.upper()} on {result.model_name} (n={result.num_samples})")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
