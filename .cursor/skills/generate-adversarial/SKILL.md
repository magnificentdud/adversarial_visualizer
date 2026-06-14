---
name: generate-adversarial
description: >-
  Produces adversarial examples via AdversarialPipeline for FGSM/PGD attacks.
  Use when generating adversarial examples, attacking images, or building CLI/notebook attack workflows.
disable-model-invocation: true
---

# Generate Adversarial

## Checklist

- [ ] Build `AttackConfig(attack_name, epsilon, ...)`
- [ ] Create `AdversarialPipeline(model_name, config, device=...)`
- [ ] Call `run_single(x, y)` or `run_batch(x, y)`
- [ ] Visualize with `plot_clean_adv_pair` or `render_attack_panel`
- [ ] Save to `outputs/figures/`

## Workflow

```python
from adversarial_visualizer import AdversarialPipeline, AttackConfig
from adversarial_visualizer.config.defaults import CIFAR10_CLASS_NAMES
from adversarial_visualizer.core.device import get_device, set_seed
from adversarial_visualizer.data.datasets import get_single_sample, load_cifar10
from adversarial_visualizer.visualization.comparisons import plot_clean_adv_pair
from adversarial_visualizer.visualization.style import save_figure, default_figure_path

set_seed(42)
device = get_device()
loader = load_cifar10(batch_size=1, train=False)
x, y = get_single_sample(loader, 0, device)

config = AttackConfig(attack_name="fgsm", epsilon=0.03)
pipeline = AdversarialPipeline("resnet18", config, device=device)
result = pipeline.run_single(x, y)

fig = plot_clean_adv_pair(result, CIFAR10_CLASS_NAMES)
save_figure(fig, default_figure_path("demo_fgsm.png"))
print(pipeline.summarize([result]))
```

## Verification

```bash
python scripts/generate_adversarial.py --attack fgsm --epsilon 0.03 --index 0
```
