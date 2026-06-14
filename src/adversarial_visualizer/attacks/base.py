"""Base attack classes and utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from adversarial_visualizer.config.schema import AttackConfig
from adversarial_visualizer.data.transforms import clamp_valid_range


@dataclass
class AttackResult:
    adv_input: torch.Tensor
    perturbation: torch.Tensor
    clean_pred: int
    adv_pred: int
    success: bool
    epsilon: float
    attack_name: str
    clean_input: torch.Tensor


class BaseAttack(ABC):
    def __init__(self, model: nn.Module, config: AttackConfig) -> None:
        self.model = model
        self.config = config

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> AttackResult:
        return self.generate(x, y)

    @abstractmethod
    def generate(self, x: torch.Tensor, y: torch.Tensor) -> AttackResult:
        raise NotImplementedError

    def _compute_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        targeted: bool | None = None,
    ) -> torch.Tensor:
        targeted = self.config.targeted if targeted is None else targeted
        logits = self.model(x)
        if targeted:
            return -F.cross_entropy(logits, y)
        return F.cross_entropy(logits, y)

    def _clamp_perturbation(
        self,
        delta: torch.Tensor,
        epsilon: float | None = None,
    ) -> torch.Tensor:
        eps = epsilon if epsilon is not None else self.config.epsilon
        if self.config.norm == "linf":
            return torch.clamp(delta, -eps, eps)
        flat = delta.view(delta.size(0), -1)
        norms = flat.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
        factor = torch.clamp(eps / norms, max=1.0)
        return (flat * factor).view_as(delta)

    def _project_to_valid_box(self, x_adv: torch.Tensor, x_clean: torch.Tensor) -> torch.Tensor:
        delta = x_adv - x_clean
        delta = self._clamp_perturbation(delta)
        return x_clean + delta

    def _build_result(
        self,
        x_clean: torch.Tensor,
        x_adv: torch.Tensor,
        y: torch.Tensor,
    ) -> AttackResult:
        with torch.no_grad():
            clean_pred = int(self.model(x_clean).argmax(dim=1).item())
            adv_pred = int(self.model(x_adv).argmax(dim=1).item())
        perturbation = x_adv - x_clean
        success = adv_pred != int(y.item())
        return AttackResult(
            adv_input=x_adv.detach(),
            perturbation=perturbation.detach(),
            clean_pred=clean_pred,
            adv_pred=adv_pred,
            success=success,
            epsilon=self.config.epsilon,
            attack_name=self.config.attack_name,
            clean_input=x_clean.detach(),
        )

    def _denorm_clamp(self, x_adv: torch.Tensor, x_clean: torch.Tensor) -> torch.Tensor:
        """Project adversarial example to valid normalized range via denorm clamp."""
        from adversarial_visualizer.data.transforms import denormalize, normalize

        denorm = denormalize(x_adv)
        denorm = clamp_valid_range(denorm)
        return normalize(denorm)
