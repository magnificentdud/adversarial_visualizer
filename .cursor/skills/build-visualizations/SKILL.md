---
name: build-visualizations
description: >-
  Creates matplotlib figures and web API payloads for adversarial ML results.
  Use when adding plots, fixing visualization bugs, or building notebook/webapp image output.
disable-model-invocation: true
---

# Build Visualizations

## Static (matplotlib)

1. Call `apply_style()` first
2. Denormalize via `data.transforms` before display
3. Use `plot_clean_adv_pair`, `plot_attack_comparison`, `plot_perturbation_figure`
4. Save with `save_figure(fig, path)`

## Web (Streamlit)

Use `visualization/api.py` — no matplotlib in hot path:

- `render_attack_panel(result, class_names, scale_factor, theme)`
- `metrics_to_dict(result)`
- `sweep_curve_to_base64(epsilons, success_rates)`

## Anti-patterns

- Do not plot raw normalized tensors
- Do not embed matplotlib in Streamlit callbacks
