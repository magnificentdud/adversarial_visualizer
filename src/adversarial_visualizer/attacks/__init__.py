"""Attack implementations."""

from __future__ import annotations

import torch.nn as nn

from adversarial_visualizer.attacks.base import AttackResult, BaseAttack
from adversarial_visualizer.attacks.fgsm import FGSMAttack
from adversarial_visualizer.attacks.pgd import PGDAttack
from adversarial_visualizer.config.schema import AttackConfig

_ATTACK_MAP: dict[str, type[BaseAttack]] = {
    "fgsm": FGSMAttack,
    "pgd": PGDAttack,
}


def get_attack(name: str, model: nn.Module, config: AttackConfig) -> BaseAttack:
    """Factory for attack instances."""
    if name not in _ATTACK_MAP:
        raise ValueError(f"Unknown attack: {name}. Available: {list(_ATTACK_MAP)}")
    return _ATTACK_MAP[name](model, config)


__all__ = ["AttackResult", "BaseAttack", "FGSMAttack", "PGDAttack", "get_attack"]
