"""Visualization API tests."""

import base64

import numpy as np

from adversarial_visualizer.attacks import FGSMAttack
from adversarial_visualizer.config.schema import AttackConfig
from adversarial_visualizer.visualization.api import (
    array_to_base64,
    metrics_to_dict,
    pil_to_base64,
    render_attack_panel,
    tensor_to_image_array,
    tensor_to_pil,
)


def test_tensor_to_image_array(fake_batch):
    x, _ = fake_batch
    arr = tensor_to_image_array(x[:1])
    assert arr.shape == (32, 32, 3)
    assert arr.dtype == np.uint8


def test_base64_roundtrip(fake_batch):
    x, _ = fake_batch
    pil = tensor_to_pil(x[:1])
    b64 = pil_to_base64(pil)
    decoded = base64.b64decode(b64)
    assert len(decoded) > 0


def test_array_to_base64():
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    b64 = array_to_base64(arr)
    assert isinstance(b64, str)


def test_render_attack_panel_keys(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    result = FGSMAttack(tiny_cnn, AttackConfig(attack_name="fgsm", epsilon=0.1)).generate(x, y)
    payload = render_attack_panel(result, theme="neon")
    for key in ("clean_b64", "adv_b64", "pert_b64", "heatmap_b64"):
        assert key in payload
        assert len(payload[key]) > 0


def test_metrics_to_dict(tiny_cnn, fake_batch):
    x, y = fake_batch
    x, y = x[:1], y[:1]
    result = FGSMAttack(tiny_cnn, AttackConfig(attack_name="fgsm", epsilon=0.1)).generate(x, y)
    metrics = metrics_to_dict(result)
    assert "success" in metrics
    assert "linf" in metrics
