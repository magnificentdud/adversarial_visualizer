"""Fast Gradient Sign Method (FGSM) attack."""

from __future__ import annotations

import torch

from adversarial_visualizer.attacks.base import AttackResult, BaseAttack


class FGSMAttack(BaseAttack):
    def generate(self, x: torch.Tensor, y: torch.Tensor) -> AttackResult:
        x_adv = x.clone().detach().requires_grad_(True)
        loss = self._compute_loss(x_adv, y)
        self.model.zero_grad()
        loss.backward()
        grad_sign = x_adv.grad.sign()
        perturbation = self.config.epsilon * grad_sign
        x_adv = x + perturbation
        x_adv = self._project_to_valid_box(x_adv, x)
        return self._build_result(x, x_adv.detach(), y)
