"""Typed configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from adversarial_visualizer.config.defaults import (
    EXPERIMENTS_DIR,
    SUPPORTED_ATTACKS,
    SUPPORTED_MODELS,
    SUPPORTED_THEMES,
    WEBAPP_DEFAULT_EPSILON,
)


@dataclass
class AttackConfig:
    attack_name: Literal["fgsm", "pgd"]
    epsilon: float
    num_steps: int = 40
    step_size: float = 0.01
    norm: Literal["linf", "l2"] = "linf"
    targeted: bool = False
    random_start: bool = True

    def __post_init__(self) -> None:
        if self.attack_name not in SUPPORTED_ATTACKS:
            raise ValueError(f"Unsupported attack: {self.attack_name}")
        if self.epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if self.norm not in ("linf", "l2"):
            raise ValueError(f"Unsupported norm: {self.norm}")


@dataclass
class ExperimentConfig:
    model_name: str
    attack_name: str
    epsilons: list[float]
    num_samples: int = 100
    batch_size: int = 32
    seed: int = 42
    output_dir: Path = field(default_factory=lambda: EXPERIMENTS_DIR)
    device: str | None = None

    def __post_init__(self) -> None:
        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model: {self.model_name}")
        if self.attack_name not in SUPPORTED_ATTACKS:
            raise ValueError(f"Unsupported attack: {self.attack_name}")
        if not self.epsilons:
            raise ValueError("epsilons must not be empty")


@dataclass
class VisualizationConfig:
    scale_factor: float = 10.0
    dpi: int = 150
    figsize: tuple[float, float] = (12.0, 4.0)


@dataclass
class WebappConfig:
    model_name: str = "resnet18"
    attack_name: Literal["fgsm", "pgd"] = "fgsm"
    theme: Literal["dark", "neon", "minimal"] = "dark"
    epsilon: float = WEBAPP_DEFAULT_EPSILON
    sample_index: int = 0
    pgd_num_steps: int = 40
    scale_factor: float = 10.0

    def __post_init__(self) -> None:
        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model: {self.model_name}")
        if self.theme not in SUPPORTED_THEMES:
            raise ValueError(f"Unsupported theme: {self.theme}")
