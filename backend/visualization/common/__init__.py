"""
Common visualization utilities, theming, presets, and export handlers.
"""

from .presets import PRESETS, get_preset_figsize
from .theme import THEMES, apply_figure_theme, get_theme
from .labels import VARIABLE_METADATA, get_variable_info, format_header_banner, format_footer_banner
from .export import export_figure_to_buffer, export_figure_to_base64
from .frame import load_brand_assets, draw_outer_canvas, draw_inner_card, draw_header_banner, draw_footer_banner

__all__ = [
    "PRESETS",
    "get_preset_figsize",
    "THEMES",
    "apply_figure_theme",
    "get_theme",
    "VARIABLE_METADATA",
    "get_variable_info",
    "format_header_banner",
    "format_footer_banner",
    "export_figure_to_buffer",
    "export_figure_to_base64",
    "load_brand_assets",
    "draw_outer_canvas",
    "draw_inner_card",
    "draw_header_banner",
    "draw_footer_banner",
]
