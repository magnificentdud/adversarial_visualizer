#!/usr/bin/env python3
"""Run epsilon sweep experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adversarial_visualizer.config.defaults import EXPERIMENTS_DIR, FIGURES_DIR
from adversarial_visualizer.config.schema import ExperimentConfig
from adversarial_visualizer.core.device import set_seed
from adversarial_visualizer.experiments.epsilon_sweep import plot_sweep_curves, run_epsilon_sweep
from adversarial_visualizer.experiments.results import save_sweep_result
from adversarial_visualizer.visualization.style import save_figure


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run epsilon sweep")
    p.add_argument("--attack", choices=["fgsm", "pgd"], default="fgsm")
    p.add_argument("--model", default="resnet18")
    p.add_argument("--epsilons", default="0,0.01,0.03,0.1")
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--output-dir", type=Path, default=EXPERIMENTS_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    epsilons = [float(e.strip()) for e in args.epsilons.split(",")]

    config = ExperimentConfig(
        model_name=args.model,
        attack_name=args.attack,
        epsilons=epsilons,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=args.output_dir,
        device=args.device,
    )
    result = run_epsilon_sweep(config)
    base = args.output_dir / f"{args.attack}_{args.model}_sweep"
    json_path = save_sweep_result(result, base)
    fig = plot_sweep_curves(result)
    fig_path = FIGURES_DIR / f"{args.attack}_{args.model}_sweep.png"
    save_figure(fig, fig_path)

    print(f"Saved results: {json_path}")
    print(f"Saved figure:  {fig_path}")
    for eps, sr in zip(result.epsilons, result.success_rates):
        print(f"  ε={eps:.3f}  success_rate={sr:.3f}")


if __name__ == "__main__":
    main()
