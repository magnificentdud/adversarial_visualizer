"""Adversarial attack pipeline orchestrator."""

from __future__ import annotations

import torch
import torch.nn as nn

from adversarial_visualizer.attacks import get_attack
from adversarial_visualizer.attacks.base import AttackResult
from adversarial_visualizer.config.schema import AttackConfig
from adversarial_visualizer.core.device import get_device
from adversarial_visualizer.core.metrics import summarize_results
from adversarial_visualizer.models.loader import load_model


class AdversarialPipeline:
    def __init__(
        self,
        model_name: str,
        attack_config: AttackConfig,
        device: torch.device | str | None = None,
        weights_path: str | None = None,
        model: nn.Module | None = None,
    ) -> None:
        self.model_name = model_name
        self.attack_config = attack_config
        self.device = get_device(str(device) if device else None)
        self.model = model or load_model(model_name, self.device, weights_path)
        self._attack = get_attack(attack_config.attack_name, self.model, attack_config)

    def _refresh_attack(self) -> None:
        self._attack = get_attack(self.attack_config.attack_name, self.model, self.attack_config)

    def run_single(self, x: torch.Tensor, y: torch.Tensor) -> AttackResult:
        x = x.to(self.device)
        y = y.to(self.device)
        return self._attack.generate(x, y)

    def run_batch(self, x: torch.Tensor, y: torch.Tensor) -> list[AttackResult]:
        results = []
        for i in range(x.size(0)):
            results.append(self.run_single(x[i : i + 1], y[i : i + 1]))
        return results

    def summarize(self, results: list[AttackResult]) -> dict:
        return summarize_results(results)

    def run_live_preview(self, x: torch.Tensor, y: torch.Tensor, epsilon: float) -> AttackResult:
        """Update epsilon and re-run attack (webapp slider)."""
        self.attack_config.epsilon = epsilon
        self._refresh_attack()
        return self.run_single(x, y)

    def set_attack(self, attack_name: str) -> None:
        self.attack_config.attack_name = attack_name  # type: ignore[assignment]
        self._refresh_attack()
