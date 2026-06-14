"""Webapp theme tests."""

from adversarial_visualizer.config.defaults import SUPPORTED_THEMES
from adversarial_visualizer.webapp.theme import (
    THEME_TOKENS,
    build_theme_css,
    get_heatmap_colormap,
    get_theme,
)


def test_all_themes_exist():
    for theme in SUPPORTED_THEMES:
        assert theme in THEME_TOKENS


def test_get_heatmap_colormap():
    for theme in SUPPORTED_THEMES:
        cmap = get_heatmap_colormap(theme)
        assert isinstance(cmap, str)
        assert len(cmap) > 0


def test_build_theme_css_non_empty():
    for theme in SUPPORTED_THEMES:
        css = build_theme_css(theme)
        assert "<style>" in css
        assert get_theme(theme)["background"] in css


def test_get_theme_fallback():
    tokens = get_theme("unknown")
    assert tokens == THEME_TOKENS["dark"]
