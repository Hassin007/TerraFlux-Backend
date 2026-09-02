"""
TerraFlux Visualization & Figure Builder Package.
"""

import matplotlib
matplotlib.use("Agg")

from .registry import FIGURE_CATALOG, BASELINE_OPTIONS, get_catalog, render_figure_by_type
from .common.presets import PRESETS, get_preset_figsize
from .common.theme import THEMES, apply_figure_theme, get_theme
from .common.labels import VARIABLE_METADATA, get_variable_info
from .common.export import export_figure_to_buffer, export_figure_to_base64

__all__ = [
    "FIGURE_CATALOG",
    "BASELINE_OPTIONS",
    "get_catalog",
    "render_figure_by_type",
    "PRESETS",
    "get_preset_figsize",
    "THEMES",
    "apply_figure_theme",
    "get_theme",
    "VARIABLE_METADATA",
    "get_variable_info",
    "export_figure_to_buffer",
    "export_figure_to_base64",
]
