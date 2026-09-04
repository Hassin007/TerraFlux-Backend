"""
Theme and styling definitions for high-quality scientific figures and maps.
Supports 'publication_light' (default clean journal style), 'dark_modern', and 'presentation_light'.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
from typing import Dict, Any

THEMES: Dict[str, Dict[str, Any]] = {
    "publication_light": {
        "bg_color": "#ffffff",
        "card_bg": "#fcfdfd",
        "card_fill": "#f0f7ff",       # soft icy-blue viewport frame
        "card_border": "#bfdbfe",     # subtle crisp rounded border
        "badge_bg": "#0b0f19",        # dark brand pill background
        "badge_text": "#ffffff",
        "text_color": "#0f172a",
        "subtitle_color": "#475569",
        "dim_color": "#64748b",
        "grid_color": "#e2e8f0",
        "border_color": "#cbd5e1",
        "accent_color": "#2563eb",
        "accent_blue": "#2563eb",
        "anomaly_pos": "#d73027",    # warm red
        "anomaly_neg": "#4575b4",    # cool blue
        "precip_bar": "#1d3557",     # deep navy slate
        "temp_line": "#e76f51",      # bright coral/orange
        "temp_line_accent": "#f4a261",
        "font_family": "DejaVu Sans, sans-serif",
    },
    "presentation_light": {
        "bg_color": "#f8fafc",
        "card_bg": "#ffffff",
        "card_fill": "#f0f7ff",
        "card_border": "#bfdbfe",
        "badge_bg": "#0b0f19",
        "badge_text": "#ffffff",
        "text_color": "#0f172a",
        "subtitle_color": "#334155",
        "dim_color": "#64748b",
        "grid_color": "#e2e8f0",
        "border_color": "#cbd5e1",
        "accent_color": "#1d4ed8",
        "accent_blue": "#2563eb",
        "anomaly_pos": "#dc2626",
        "anomaly_neg": "#2563eb",
        "precip_bar": "#0f172a",
        "temp_line": "#f97316",
        "temp_line_accent": "#fb923c",
        "font_family": "DejaVu Sans, sans-serif",
    },
    "dark_modern": {
        "bg_color": "#0b0f19",
        "card_bg": "#111827",
        "card_fill": "#111827",
        "card_border": "#1e293b",
        "badge_bg": "#020e24",
        "badge_text": "#f8fafc",
        "text_color": "#f8fafc",
        "subtitle_color": "#cbd5e1",
        "dim_color": "#94a3b8",
        "grid_color": "#1e293b",
        "border_color": "#334155",
        "accent_color": "#60a5fa",
        "accent_blue": "#38bdf8",
        "anomaly_pos": "#ef4444",
        "anomaly_neg": "#38bdf8",
        "precip_bar": "#38bdf8",
        "temp_line": "#fb923c",
        "temp_line_accent": "#fcd34d",
        "font_family": "DejaVu Sans, sans-serif",
    }
}


def apply_figure_theme(fig: plt.Figure, ax_list, theme_name: str = "publication_light", font_scale: float = 1.0):
    """
    Applies unified color, grid, font, and spine styling to a Matplotlib Figure and Axes.
    """
    theme = THEMES.get(theme_name, THEMES["publication_light"])
    
    fig.patch.set_facecolor(theme["bg_color"])
    
    if not isinstance(ax_list, (list, tuple)):
        axes = [ax_list]
    else:
        axes = ax_list

    for ax in axes:
        if ax is None:
            continue
        ax.set_facecolor(theme.get("card_bg", theme["bg_color"]))
        
        # Spines styling
        for spine in ["top", "right"]:
            if spine in ax.spines:
                ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            if spine in ax.spines:
                ax.spines[spine].set_color(theme["border_color"])
                ax.spines[spine].set_linewidth(0.8)
                
        # Grid styling
        ax.grid(True, linestyle="--", linewidth=0.5, color=theme["grid_color"], alpha=0.7, zorder=0)
        ax.set_axisbelow(True)
        
        # Ticks and labels
        ax.tick_params(colors=theme["dim_color"], labelsize=int(9 * font_scale), length=4, width=0.8)
        if hasattr(ax, "yaxis"):
            ax.yaxis.label.set_color(theme["text_color"])
            ax.yaxis.label.set_fontsize(int(10 * font_scale))
        if hasattr(ax, "xaxis"):
            ax.xaxis.label.set_color(theme["text_color"])
            ax.xaxis.label.set_fontsize(int(10 * font_scale))

    return theme


def get_theme(theme_name: str = "publication_light") -> Dict[str, Any]:
    return THEMES.get(theme_name, THEMES["publication_light"])
