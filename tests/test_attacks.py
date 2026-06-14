"""Attack tests."""

import torch

from adversarial_visualizer.attacks import FGSMAttack, PGDAttack, get_attack
from adversarial_visualizer.config.schema import AttackConfig
from adversarial_visualizer.core.metrics import perturbation_linf


def test_fgsm_perturbation_bounded(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    config = AttackConfig(attack_name="fgsm", epsilon=0.1)
    attack = FGSMAttack(tiny_cnn, config)
    result = attack.generate(x, y)
    assert perturbation_linf(result.perturbation) <= 0.1 + 1e-5


def test_pgd_perturbation_bounded(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    config = AttackConfig(attack_name="pgd", epsilon=0.1, num_steps=5, step_size=0.02)
    attack = PGDAttack(tiny_cnn, config)
    result = attack.generate(x, y)
    assert perturbation_linf(result.perturbation) <= 0.1 + 1e-5


def test_get_attack_factory(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    config = AttackConfig(attack_name="fgsm", epsilon=0.05)
    attack = get_attack("fgsm", tiny_cnn, config)
    result = attack(x, y)
    assert result.attack_name == "fgsm"


def test_fgsm_increases_loss(tiny_cnn, fake_batch):
    import torch.nn.functional as F

    x, y = fake_batch
    x, y = x[:1], y[:1]
    with torch.no_grad():
        clean_loss = F.cross_entropy(tiny_cnn(x), y).item()
    config = AttackConfig(attack_name="fgsm", epsilon=0.3)
    result = FGSMAttack(tiny_cnn, config).generate(x, y)
    with torch.no_grad():
        adv_loss = F.cross_entropy(tiny_cnn(result.adv_input), y).item()
    assert adv_loss >= clean_loss
