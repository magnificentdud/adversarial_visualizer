---
name: generate-notebook
description: >-
  Scaffolds Jupyter notebooks demonstrating the adversarial visualizer library.
  Use when creating or extending demo.ipynb or documentation notebooks.
disable-model-invocation: true
---

# Generate Notebook

## Structure (notebooks/demo.ipynb)

1. Setup & imports
2. Load CIFAR-10 sample
3. Load model, clean accuracy
4. FGSM attack + visualization
5. PGD attack + visualization
6. FGSM vs PGD comparison
7. Epsilon sweep + curve
8. Save figures
9. Webapp pointer: `python scripts/launch_webapp.py`

## Rules

- `%matplotlib inline` in first code cell
- `set_seed(42)` for reproducibility
- Limit sweep to 50 samples for notebook speed
- Use relative paths from project root

## Verification

Run all cells top-to-bottom without manual fixes.
