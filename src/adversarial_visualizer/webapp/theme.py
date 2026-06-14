"""Streamlit theme tokens and CSS injection."""

from __future__ import annotations

THEME_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "background": "#0e1117",
        "accent": "#4da6ff",
        "accent_secondary": "#7ec8ff",
        "text": "#fafafa",
        "heatmap_cmap": "viridis",
    },
    "neon": {
        "background": "#0a0a0f",
        "accent": "#00ff9f",
        "accent_secondary": "#ff00aa",
        "text": "#e0e0ff",
        "heatmap_cmap": "magma",
    },
    "minimal": {
        "background": "#ffffff",
        "accent": "#333333",
        "accent_secondary": "#666666",
        "text": "#111111",
        "heatmap_cmap": "coolwarm",
    },
}


def get_theme(name: str) -> dict[str, str]:
    return THEME_TOKENS.get(name, THEME_TOKENS["dark"])


def get_heatmap_colormap(theme_name: str) -> str:
    return get_theme(theme_name)["heatmap_cmap"]


def build_theme_css(theme_name: str) -> str:
    tokens = get_theme(theme_name)
    return f"""
    <style>
    .stApp {{
        background-color: {tokens['background']};
        color: {tokens['text']};
    }}
    [data-testid="stSidebar"] {{
        background-color: {tokens['background']};
    }}
    .metric-success {{
        color: {tokens['accent']};
        font-weight: bold;
    }}
    .metric-fail {{
        color: {tokens['accent_secondary']};
    }}
    h1, h2, h3 {{
        color: {tokens['text']};
    }}
    </style>
    """


def apply_theme(theme_name: str) -> None:
    import streamlit as st

    st.markdown(build_theme_css(theme_name), unsafe_allow_html=True)
