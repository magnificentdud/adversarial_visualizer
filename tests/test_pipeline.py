"""Pipeline tests."""

from adversarial_visualizer.config.schema import AttackConfig
from adversarial_visualizer.core.pipeline import AdversarialPipeline


def test_pipeline_run_single(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    config = AttackConfig(attack_name="fgsm", epsilon=0.1)
    pipeline = AdversarialPipeline("resnet18", config, device="cpu", model=tiny_cnn)
    result = pipeline.run_single(x, y)
    assert result.epsilon == 0.1
    assert result.clean_input.shape == x.shape


def test_pipeline_run_batch(tiny_cnn, fake_batch):
    x, y = fake_batch
    config = AttackConfig(attack_name="fgsm", epsilon=0.05)
    pipeline = AdversarialPipeline("resnet18", config, device="cpu", model=tiny_cnn)
    results = pipeline.run_batch(x, y)
    assert len(results) == x.size(0)


def test_run_live_preview_updates_epsilon(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    config = AttackConfig(attack_name="fgsm", epsilon=0.01)
    pipeline = AdversarialPipeline("resnet18", config, device="cpu", model=tiny_cnn)
    r1 = pipeline.run_live_preview(x, y, 0.01)
    r2 = pipeline.run_live_preview(x, y, 0.2)
    assert r1.epsilon == 0.01
    assert r2.epsilon == 0.2
