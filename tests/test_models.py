"""Model tests."""

import torch

from adversarial_visualizer.models.loader import load_model, predict
from adversarial_visualizer.models.registry import MODEL_REGISTRY


def test_registry_keys():
    assert "resnet18" in MODEL_REGISTRY
    assert "vgg16" in MODEL_REGISTRY


def test_load_model_forward(fake_batch):
    x, _ = fake_batch
    model = load_model("resnet18", device="cpu")
    assert not model.training
    out = model(x)
    assert out.shape == (4, 10)


def test_predict(tiny_cnn, fake_batch):
    x, _ = fake_batch
    logits, pred = predict(tiny_cnn, x[:1])
    assert logits.shape[-1] == 10
    assert 0 <= pred < 10
