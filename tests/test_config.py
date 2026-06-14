"""Config tests."""

import pytest

from adversarial_visualizer.config.schema import AttackConfig, ExperimentConfig, WebappConfig


def test_attack_config_valid():
    cfg = AttackConfig(attack_name="fgsm", epsilon=0.03)
    assert cfg.epsilon == 0.03


def test_attack_config_invalid_epsilon():
    with pytest.raises(ValueError):
        AttackConfig(attack_name="fgsm", epsilon=-0.1)


def test_experiment_config_requires_epsilons():
    with pytest.raises(ValueError):
        ExperimentConfig(model_name="resnet18", attack_name="fgsm", epsilons=[])


def test_webapp_config_defaults():
    cfg = WebappConfig()
    assert cfg.model_name == "resnet18"
    assert cfg.theme == "dark"
