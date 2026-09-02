"""
Precipitation visualization module with monthly / seasonal totals as clean bar charts
and climatic baseline reference lines.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

from ..common.theme import apply_figure_theme, get_theme
from ..common.labels import get_variable_info, format_header_banner, format_footer_banner
from ..common.presets import get_preset_figsize


def plot_precipitation_bars(
    df: pd.DataFrame,
    region_name: str = "Region",
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
    color_by_intensity: bool = True,
) -> plt.Figure:
    """
    Plots monthly or annual precipitation totals using high-readability bars.
    
    Expected df columns:
      - 'time' (datetime / str / int)
      - 'precipitation' (float mm)
      - optional 'normal' (climatological average)
    """
    figsize, dpi, font_scale = get_preset_figsize(preset)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    theme = apply_figure_theme(fig, ax, theme_name=theme_name, font_scale=font_scale)
    var_info = get_variable_info("precipitation_sum")

    df = df.copy()
    if df.empty or "precipitation" not in df.columns:
        ax.text(0.5, 0.5, "No precipitation data available", ha="center", va="center", color=theme["dim_color"])
        format_header_banner(fig, f"Precipitation Totals — {region_name}", "No records available for the selected range", theme, font_scale=font_scale)
        format_footer_banner(fig, theme=theme, font_scale=font_scale, show_projection=False)
        return fig

    if "time" in df.columns and len(df) > 0:
        if isinstance(df["time"].iloc[0], (int, np.integer)):
            x_labels = [str(x) for x in df["time"]]
            x_positions = np.arange(len(df))
        else:
            df["time"] = pd.to_datetime(df["time"])
            x_labels = [d.strftime("%b %Y") if len(df) <= 36 else d.strftime("%Y") for d in df["time"]]
            x_positions = np.arange(len(df))
    else:
        x_labels = [str(i) for i in df.index]
        x_positions = np.arange(len(df))

    precip_vals = df["precipitation"].values

    if len(precip_vals) == 0 or np.all(pd.isna(precip_vals)):
        ax.text(0.5, 0.5, "No precipitation data available", ha="center", va="center", color=theme["dim_color"])
        format_header_banner(fig, f"Precipitation Totals — {region_name}", "No records available for the selected range", theme, font_scale=font_scale)
        format_footer_banner(fig, theme=theme, font_scale=font_scale, show_projection=False)
        return fig

    # 1. Bar Color Intensity
    if color_by_intensity:
        # Gradient palette from light blue to deep navy
        norm = plt.Normalize(vmin=0, vmax=max(50.0, np.nanpercentile(precip_vals, 95)))
        cmap = plt.cm.Blues
        bar_colors = [cmap(max(0.35, norm(v))) for v in precip_vals]
    else:
        bar_colors = theme["precip_bar"]

    # 2. Render Bars
    bar_width = 0.8 if len(precip_vals) > 50 else 0.65
    bars = ax.bar(
        x_positions, precip_vals,
        width=bar_width,
        color=bar_colors,
        edgecolor=theme["border_color"],
        linewidth=0.4,
        label="Precipitation Total (mm)",
        zorder=2
    )

    # 3. Climatological Mean / Normal Line
    mean_val = np.nanmean(precip_vals)
    ax.axhline(
        mean_val,
        color=theme["accent_color"],
        linestyle="--",
        linewidth=1.6,
        label=f"Period Average ({mean_val:.1f} mm)",
        zorder=4
    )

    # 4. Ticks & Labels
    step = max(1, len(x_positions) // 12)
    ax.set_xticks(x_positions[::step])
    ax.set_xticklabels(x_labels[::step], rotation=35, ha="right", fontsize=int(9 * font_scale))
    ax.set_ylabel("Total Precipitation (mm)", fontsize=int(10 * font_scale))
    ax.set_ylim(bottom=0, top=max(10.0, np.nanmax(precip_vals) * 1.15))
    ax.legend(loc="upper right", frameon=True, facecolor=theme["bg_color"], edgecolor=theme["border_color"], fontsize=int(8.5 * font_scale))

    # 5. Header & Footer
    period_str = f"({start_year}–{end_year})" if start_year and end_year else ""
    title = f"Precipitation Totals — {region_name}"
    subtitle = f"Temporal precipitation aggregation and period normal {period_str}"
    format_header_banner(fig, title, subtitle, theme, font_scale=font_scale)
    format_footer_banner(fig, theme=theme, font_scale=font_scale, show_projection=False)

    fig.subplots_adjust(top=0.84, bottom=0.16, left=0.08, right=0.94)
    return fig
