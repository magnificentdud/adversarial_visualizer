"""Experiment result storage."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class SweepResult:
    model_name: str
    attack_name: str
    epsilons: list[float]
    success_rates: list[float]
    avg_l2: list[float]
    avg_linf: list[float]
    clean_accuracy: float
    num_samples: int
    seed: int
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SweepResult":
        return cls(**data)


def save_sweep_result(result: SweepResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    json_path = path.with_suffix(".json")
    csv_path = path.with_suffix(".csv")
    json_path.write_text(json.dumps(result.to_dict(), indent=2))
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epsilon", "success_rate", "avg_l2", "avg_linf"])
        for eps, sr, l2, linf in zip(
            result.epsilons, result.success_rates, result.avg_l2, result.avg_linf
        ):
            writer.writerow([eps, sr, l2, linf])
    return json_path


def load_sweep_result(path: str | Path) -> SweepResult:
    path = Path(path)
    if path.suffix != ".json":
        path = path.with_suffix(".json")
    data = json.loads(path.read_text())
    return SweepResult.from_dict(data)
