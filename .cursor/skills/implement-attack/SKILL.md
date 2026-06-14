---
name: implement-attack
description: >-
  Adds or modifies adversarial attacks conforming to BaseAttack contract.
  Use when implementing new attacks (BIM, CW) or modifying FGSM/PGD in attacks/.
disable-model-invocation: true
---

# Implement Attack

## BaseAttack contract

1. Subclass `BaseAttack` in `src/adversarial_visualizer/attacks/`
2. Implement `generate(x, y) -> AttackResult`
3. Use `_clamp_perturbation`, `_project_to_valid_box`, `_build_result`
4. Register in `attacks/__init__.py` via `_ATTACK_MAP`
5. Add tests in `tests/test_attacks.py`

## File checklist

- [ ] `attacks/<name>.py`
- [ ] Update `AttackConfig` if new hyperparameters
- [ ] Factory registration
- [ ] ε-bound test: `perturbation_linf <= epsilon + 1e-5`

## Reference implementations

- FGSM: `attacks/fgsm.py`
- PGD: `attacks/pgd.py`
