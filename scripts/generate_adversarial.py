#!/usr/bin/env python3
"""Generate adversarial example and save visualization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adversarial_visualizer.config.defaults import CIFAR10_CLASS_NAMES, FIGURES_DIR
from adversarial_visualizer.config.schema import AttackConfig
from adversarial_visualizer.core.device import get_device, set_seed
from adversarial_visualizer.core.pipeline import AdversarialPipeline
from adversarial_visualizer.data.datasets import get_single_sample, load_cifar10
from adversarial_visualizer.visualization.comparisons import plot_clean_adv_pair
from adversarial_visualizer.visualization.style import save_figure


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate adversarial example")
    p.add_argument("--attack", choices=["fgsm", "pgd"], default="fgsm")
    p.add_argument("--epsilon", type=float, default=0.03)
    p.add_argument("--model", default="resnet18")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=FIGURES_DIR)
    p.add_argument("--weights-path", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    loader = load_cifar10(batch_size=1, train=False, download=True)
    x, y = get_single_sample(loader, args.index, device)

    config = AttackConfig(attack_name=args.attack, epsilon=args.epsilon)
    pipeline = AdversarialPipeline(
        args.model, config, device=device, weights_path=args.weights_path
    )
    result = pipeline.run_single(x, y)
    summary = pipeline.summarize([result])

    fig = plot_clean_adv_pair(result, CIFAR10_CLASS_NAMES)
    out_path = args.output_dir / f"{args.attack}_eps{args.epsilon}_idx{args.index}.png"
    save_figure(fig, out_path)

    print(f"Clean pred: {CIFAR10_CLASS_NAMES[result.clean_pred]}")
    print(f"Adv pred:   {CIFAR10_CLASS_NAMES[result.adv_pred]}")
    print(f"Success:    {result.success}")
    print(f"Summary:    {summary}")
    print(f"Saved:      {out_path}")


if __name__ == "__main__":
    main()
