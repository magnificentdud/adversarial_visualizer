"""Reusable Streamlit UI components."""

from __future__ import annotations

import base64
import io

import streamlit as st
from PIL import Image

from adversarial_visualizer.config.defaults import (
    CIFAR10_CLASS_NAMES,
    SUPPORTED_ATTACKS,
    SUPPORTED_MODELS,
    SUPPORTED_THEMES,
    WEBAPP_EPSILON_MAX,
    WEBAPP_EPSILON_MIN,
    WEBAPP_EPSILON_STEP,
)
from adversarial_visualizer.config.schema import WebappConfig
from adversarial_visualizer.webapp.theme import apply_theme


def _b64_to_image(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def render_theme_selector(default: str = "dark") -> str:
    theme = st.selectbox("Theme", SUPPORTED_THEMES, index=list(SUPPORTED_THEMES).index(default))
    apply_theme(theme)
    return theme


def render_sidebar(defaults: WebappConfig | None = None) -> WebappConfig:
    defaults = defaults or WebappConfig()
    st.sidebar.header("Settings")
    theme = render_theme_selector(defaults.theme)
    model_name = st.sidebar.selectbox("Model", SUPPORTED_MODELS, index=list(SUPPORTED_MODELS).index(defaults.model_name))
    attack_name = st.sidebar.selectbox("Attack", SUPPORTED_ATTACKS, index=list(SUPPORTED_ATTACKS).index(defaults.attack_name))
    sample_index = st.sidebar.number_input("Sample index", min_value=0, max_value=9999, value=defaults.sample_index, step=1)
    pgd_num_steps = st.sidebar.slider("PGD steps", min_value=5, max_value=100, value=defaults.pgd_num_steps, step=5)
    scale_factor = st.sidebar.slider("Perturbation scale", min_value=1.0, max_value=30.0, value=defaults.scale_factor, step=1.0)
    return WebappConfig(
        model_name=model_name,
        attack_name=attack_name,  # type: ignore[arg-type]
        theme=theme,  # type: ignore[arg-type]
        sample_index=int(sample_index),
        pgd_num_steps=int(pgd_num_steps),
        scale_factor=float(scale_factor),
        epsilon=defaults.epsilon,
    )


def render_epsilon_slider(value: float) -> float:
    return st.slider(
        "Epsilon (live preview)",
        min_value=WEBAPP_EPSILON_MIN,
        max_value=WEBAPP_EPSILON_MAX,
        value=float(value),
        step=WEBAPP_EPSILON_STEP,
    )


def render_image_panel(payload: dict[str, str]) -> None:
    cols = st.columns(4)
    labels = ["Clean", "Perturbation", "Adversarial", "Heatmap"]
    keys = ["clean_b64", "pert_b64", "adv_b64", "heatmap_b64"]
    for col, label, key in zip(cols, labels, keys):
        with col:
            st.caption(label)
            if key == "clean_b64" and "clean_label" in payload:
                st.caption(f"Pred: {payload['clean_label']}")
            if key == "adv_b64" and "adv_label" in payload:
                st.caption(f"Pred: {payload['adv_label']}")
            st.image(_b64_to_image(payload[key]), use_container_width=True)


def render_metrics_cards(metrics: dict, class_names: tuple[str, ...] = CIFAR10_CLASS_NAMES) -> None:
    st.subheader("Metrics")
    cols = st.columns(4)
    clean_name = class_names[metrics["clean_pred"]] if metrics["clean_pred"] < len(class_names) else str(metrics["clean_pred"])
    adv_name = class_names[metrics["adv_pred"]] if metrics["adv_pred"] < len(class_names) else str(metrics["adv_pred"])
    cols[0].metric("Clean pred", clean_name)
    cols[1].metric("Adv pred", adv_name)
    status = "SUCCESS" if metrics["success"] else "FAILED"
    cols[2].metric("Attack", status)
    cols[3].metric("L∞ / L2", f"{metrics['linf']:.4f} / {metrics['l2']:.4f}")


def render_attack_selector(default: str = "fgsm") -> str:
    return st.radio("Attack type", SUPPORTED_ATTACKS, index=list(SUPPORTED_ATTACKS).index(default), horizontal=True)


def render_comparison_panel(fgsm_payload: dict[str, str], pgd_payload: dict[str, str]) -> None:
    st.subheader("FGSM vs PGD")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**FGSM Adversarial**")
        st.image(_b64_to_image(fgsm_payload["adv_b64"]), use_container_width=True)
    with col2:
        st.markdown("**PGD Adversarial**")
        st.image(_b64_to_image(pgd_payload["adv_b64"]), use_container_width=True)


def render_sweep_chart(base64_img: str) -> None:
    st.image(_b64_to_image(base64_img), use_container_width=True)
