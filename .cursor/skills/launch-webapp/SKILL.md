---
name: launch-webapp
description: >-
  Builds and runs the Streamlit webapp with live epsilon slider and theme switching.
  Use when launching the webapp, adding UI components, or fixing slider/theme behavior.
disable-model-invocation: true
---

# Launch Webapp

## Launch

```bash
python scripts/launch_webapp.py
# or
streamlit run src/adversarial_visualizer/webapp/app.py
```

## File map

| File | Role |
|------|------|
| webapp/app.py | Entry, caching, tabs |
| webapp/components.py | Sidebar, slider, image panels |
| webapp/theme.py | dark/neon/minimal CSS |
| visualization/api.py | base64 image payloads |

## Rules

1. `@st.cache_resource` for model loading
2. `@st.cache_data` for attack results keyed on (sample, ε, attack)
3. All images via `render_attack_panel` — never raw tensors in components
4. Call `apply_theme(theme)` on each rerun
5. Epsilon slider drives `pipeline.run_live_preview(x, y, epsilon)`

## Caching checklist

- [ ] Model cached once per session
- [ ] PGD uses spinner for slow runs
- [ ] Theme passed to `render_attack_panel(..., theme=theme)`

## Troubleshooting

- Port conflict: `--port 8502`
- Slow PGD: reduce PGD steps in sidebar
- Rerun loops: verify cache keys include epsilon
