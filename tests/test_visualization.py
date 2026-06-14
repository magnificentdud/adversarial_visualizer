"""Visualization tests."""

from adversarial_visualizer.attacks import FGSMAttack
from adversarial_visualizer.config.defaults import CIFAR10_CLASS_NAMES
from adversarial_visualizer.config.schema import AttackConfig
from adversarial_visualizer.visualization.comparisons import plot_attack_comparison, plot_clean_adv_pair
from adversarial_visualizer.visualization.images import plot_image_grid
from adversarial_visualizer.visualization.perturbations import plot_perturbation_figure


def test_plot_clean_adv_pair(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    config = AttackConfig(attack_name="fgsm", epsilon=0.1)
    result = FGSMAttack(tiny_cnn, config).generate(x, y)
    fig = plot_clean_adv_pair(result, CIFAR10_CLASS_NAMES)
    assert len(fig.axes) == 3


def test_plot_image_grid(fake_batch):
    x, _ = fake_batch
    fig = plot_image_grid([x[i : i + 1] for i in range(2)], ncols=2)
    assert len(fig.axes) >= 2


def test_plot_attack_comparison(tiny_cnn, fake_batch):
    from adversarial_visualizer.attacks import PGDAttack

    x, y = fake_batch
    x, y = x[:1], y[:1]
    fgsm = FGSMAttack(tiny_cnn, AttackConfig(attack_name="fgsm", epsilon=0.1)).generate(x, y)
    pgd = PGDAttack(
        tiny_cnn, AttackConfig(attack_name="pgd", epsilon=0.1, num_steps=3, step_size=0.02)
    ).generate(x, y)
    fig = plot_attack_comparison(fgsm, pgd, CIFAR10_CLASS_NAMES)
    assert len(fig.axes) == 6


def test_plot_perturbation_figure(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    result = FGSMAttack(tiny_cnn, AttackConfig(attack_name="fgsm", epsilon=0.1)).generate(x, y)
    fig = plot_perturbation_figure(result.perturbation)
    assert len(fig.axes) >= 2
