"""
Common visualization utilities, theming, presets, and export handlers.
"""

from .presets import PRESETS, get_preset_figsize
from .theme import THEMES, apply_figure_theme, get_theme
from .labels import VARIABLE_METADATA, get_variable_info, format_header_banner, format_footer_banner
from .export import export_figure_to_buffer, export_figure_to_base64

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
]
