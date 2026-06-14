"""Experiment tests."""

from adversarial_visualizer.config.schema import ExperimentConfig
from adversarial_visualizer.experiments.epsilon_sweep import run_epsilon_sweep
from adversarial_visualizer.experiments.results import SweepResult, save_sweep_result, load_sweep_result


def test_sweep_result_roundtrip(tmp_path):
    result = SweepResult(
        model_name="resnet18",
        attack_name="fgsm",
        epsilons=[0.0, 0.1],
        success_rates=[0.0, 0.5],
        avg_l2=[0.0, 0.01],
        avg_linf=[0.0, 0.1],
        clean_accuracy=0.5,
        num_samples=10,
        seed=42,
    )
    path = save_sweep_result(result, tmp_path / "sweep")
    loaded = load_sweep_result(path)
    assert loaded.epsilons == result.epsilons


def test_epsilon_sweep_monotonic_trend(tiny_cnn, fake_batch, monkeypatch):
    """Success rate should be non-decreasing as epsilon increases (sanity check)."""
    from adversarial_visualizer.models import loader as loader_mod

    x, y = fake_batch

    monkeypatch.setattr(loader_mod, "load_model", lambda *a, **k: tiny_cnn)
    monkeypatch.setattr(
        "adversarial_visualizer.core.pipeline.load_model",
        lambda *a, **k: tiny_cnn,
    )
    monkeypatch.setattr(
        "adversarial_visualizer.experiments.epsilon_sweep.evaluate_accuracy",
        lambda *a, **k: 0.5,
    )
    monkeypatch.setattr(
        "adversarial_visualizer.experiments.epsilon_sweep.load_cifar10",
        lambda **k: None,
    )
    monkeypatch.setattr(
        "adversarial_visualizer.experiments.epsilon_sweep.get_sample_batch",
        lambda *a, **k: (x, y),
    )

    config = ExperimentConfig(
        model_name="resnet18",
        attack_name="fgsm",
        epsilons=[0.0, 0.05, 0.2, 0.4],
        num_samples=4,
        batch_size=4,
        seed=42,
        device="cpu",
    )

    result = run_epsilon_sweep(config)
    for i in range(1, len(result.success_rates)):
        assert result.success_rates[i] >= result.success_rates[i - 1] - 1e-9
