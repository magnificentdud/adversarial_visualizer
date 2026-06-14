"""Projected Gradient Descent (PGD) attack."""

from __future__ import annotations

import torch

from adversarial_visualizer.attacks.base import AttackResult, BaseAttack


class PGDAttack(BaseAttack):
    def generate(self, x: torch.Tensor, y: torch.Tensor) -> AttackResult:
        x_nat = x.detach()
        if self.config.random_start:
            x_adv = x_nat + torch.empty_like(x_nat).uniform_(
                -self.config.epsilon, self.config.epsilon
            )
            x_adv = self._project_to_valid_box(x_adv, x_nat)
        else:
            x_adv = x_nat.clone()

        for _ in range(self.config.num_steps):
            x_adv = x_adv.clone().detach().requires_grad_(True)
            loss = self._compute_loss(x_adv, y)
            self.model.zero_grad()
            loss.backward()
            grad = x_adv.grad
            if self.config.norm == "linf":
                x_adv = x_adv + self.config.step_size * grad.sign()
            else:
                grad_norm = grad.view(grad.size(0), -1).norm(p=2, dim=1, keepdim=True)
                grad_norm = grad_norm.view(-1, 1, 1, 1).clamp(min=1e-12)
                x_adv = x_adv + self.config.step_size * grad / grad_norm
            x_adv = self._project_to_valid_box(x_adv, x_nat)

        return self._build_result(x_nat, x_adv.detach(), y)
