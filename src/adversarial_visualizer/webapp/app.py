"""Streamlit webapp entry point."""

from __future__ import annotations

import streamlit as st

from adversarial_visualizer.config.defaults import CIFAR10_CLASS_NAMES, WEBAPP_DEFAULT_EPSILON
from adversarial_visualizer.config.schema import AttackConfig, ExperimentConfig, WebappConfig
from adversarial_visualizer.core.device import get_device, set_seed
from adversarial_visualizer.core.pipeline import AdversarialPipeline
from adversarial_visualizer.data.datasets import get_single_sample, load_cifar10
from adversarial_visualizer.experiments.epsilon_sweep import run_epsilon_sweep
from adversarial_visualizer.models.loader import load_model
from adversarial_visualizer.visualization.api import render_attack_panel, sweep_curve_to_base64
from adversarial_visualizer.webapp.components import (
    render_comparison_panel,
    render_epsilon_slider,
    render_image_panel,
    render_metrics_cards,
    render_sidebar,
    render_sweep_chart,
)
from adversarial_visualizer.webapp.theme import apply_theme

st.set_page_config(
    page_title="Adversarial Attack Visualizer",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _cached_model(model_name: str, device_str: str):
    return load_model(model_name, device_str)


@st.cache_data
def _cached_sample(sample_index: int, device_str: str):
    loader = load_cifar10(batch_size=1, train=False, download=True)
    return get_single_sample(loader, sample_index, device_str)


@st.cache_data
def _cached_attack_result(
    model_name: str,
    attack_name: str,
    epsilon: float,
    sample_index: int,
    pgd_num_steps: int,
    device_str: str,
    seed: int = 42,
):
    set_seed(seed)
    x, y = _cached_sample(sample_index, device_str)
    config = AttackConfig(
        attack_name=attack_name,  # type: ignore[arg-type]
        epsilon=epsilon,
        num_steps=pgd_num_steps,
    )
    pipeline = AdversarialPipeline(
        model_name,
        config,
        device=device_str,
        model=_cached_model(model_name, device_str),
    )
    return pipeline.run_single(x, y)


def main() -> None:
    set_seed(42)
    device = get_device()
    device_str = str(device)

    if "epsilon" not in st.session_state:
        st.session_state.epsilon = WEBAPP_DEFAULT_EPSILON

    config = render_sidebar(WebappConfig(epsilon=st.session_state.epsilon))
    apply_theme(config.theme)
    st.session_state.theme = config.theme

    st.title("Adversarial Attack Visualizer")
    st.caption("Interactive FGSM / PGD exploration on CIFAR-10")

    tab_explorer, tab_compare, tab_sweep = st.tabs(
        ["Attack Explorer", "Compare Attacks", "Epsilon Sweep"]
    )

    with tab_explorer:
        epsilon = render_epsilon_slider(st.session_state.epsilon)
        st.session_state.epsilon = epsilon

        with st.spinner("Running attack..."):
            result = _cached_attack_result(
                config.model_name,
                config.attack_name,
                epsilon,
                config.sample_index,
                config.pgd_num_steps,
                device_str,
            )

        payload = render_attack_panel(
            result,
            CIFAR10_CLASS_NAMES,
            scale_factor=config.scale_factor,
            theme=config.theme,
        )
        render_image_panel(payload)
        from adversarial_visualizer.visualization.api import metrics_to_dict

        render_metrics_cards(metrics_to_dict(result))

    with tab_compare:
        eps = st.session_state.epsilon
        with st.spinner("Comparing FGSM vs PGD..."):
            fgsm_result = _cached_attack_result(
                config.model_name, "fgsm", eps, config.sample_index, config.pgd_num_steps, device_str
            )
            pgd_result = _cached_attack_result(
                config.model_name, "pgd", eps, config.sample_index, config.pgd_num_steps, device_str
            )
        fgsm_payload = render_attack_panel(fgsm_result, CIFAR10_CLASS_NAMES, config.scale_factor, config.theme)
        pgd_payload = render_attack_panel(pgd_result, CIFAR10_CLASS_NAMES, config.scale_factor, config.theme)
        render_comparison_panel(fgsm_payload, pgd_payload)

    with tab_sweep:
        st.write("Lightweight sweep (50 samples) for the selected attack.")
        if st.button("Run sweep"):
            with st.spinner("Running epsilon sweep..."):
                sweep_config = ExperimentConfig(
                    model_name=config.model_name,
                    attack_name=config.attack_name,
                    epsilons=[0.0, 0.01, 0.02, 0.03, 0.05, 0.1],
                    num_samples=50,
                    batch_size=16,
                    device=device_str,
                )
                sweep_result = run_epsilon_sweep(sweep_config)
            b64 = sweep_curve_to_base64(sweep_result.epsilons, sweep_result.success_rates)
            render_sweep_chart(b64)


if __name__ == "__main__":
    main()
