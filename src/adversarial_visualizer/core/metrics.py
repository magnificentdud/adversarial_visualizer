"""Evaluation metrics."""

from __future__ import annotations

import torch

from adversarial_visualizer.attacks.base import AttackResult


def perturbation_linf(perturbation: torch.Tensor) -> float:
    return float(perturbation.abs().max().item())


def perturbation_l2(perturbation: torch.Tensor) -> float:
    flat = perturbation.view(perturbation.size(0), -1)
    return float(flat.norm(p=2, dim=1).mean().item())


def compute_success_rate(results: list[AttackResult]) -> float:
    if not results:
        return 0.0
    return sum(r.success for r in results) / len(results)


def summarize_results(results: list[AttackResult]) -> dict:
    return {
        "count": len(results),
        "success_rate": compute_success_rate(results),
        "avg_linf": sum(perturbation_linf(r.perturbation) for r in results) / max(len(results), 1),
        "avg_l2": sum(perturbation_l2(r.perturbation) for r in results) / max(len(results), 1),
    }
