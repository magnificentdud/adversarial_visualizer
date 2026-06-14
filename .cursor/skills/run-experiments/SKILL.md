---
name: run-experiments
description: >-
  Executes epsilon-sweep experiments with ExperimentConfig and exports JSON/CSV results.
  Use when running epsilon sweeps, batch experiments, or sweep CLI scripts.
disable-model-invocation: true
---

# Run Experiments

## Workflow

```python
from adversarial_visualizer import ExperimentConfig, run_epsilon_sweep
from adversarial_visualizer.config.defaults import DEFAULT_EPSILONS
from adversarial_visualizer.experiments.results import save_sweep_result
from adversarial_visualizer.experiments.epsilon_sweep import plot_sweep_curves
from adversarial_visualizer.visualization.style import save_figure, default_figure_path

config = ExperimentConfig(
    model_name="resnet18",
    attack_name="fgsm",
    epsilons=DEFAULT_EPSILONS[:6],
    num_samples=100,
)
result = run_epsilon_sweep(config)
save_sweep_result(result, "outputs/experiments/fgsm_sweep")
fig = plot_sweep_curves(result)
save_figure(fig, default_figure_path("fgsm_sweep.png"))
```

## CLI

```bash
python scripts/run_epsilon_sweep.py --attack fgsm --epsilons 0,0.01,0.03,0.1
```

## Troubleshooting

- OOM: reduce `num_samples` or `batch_size`
- Slow PGD: reduce `num_steps` in AttackConfig inside sweep loop
