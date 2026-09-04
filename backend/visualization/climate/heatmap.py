"""
Year × Month climate matrix heatmap visualization.
Simultaneously communicates seasonality, interannual variability, and multi-decadal trends.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from typing import Dict, Any, Optional

from ..common.theme import apply_figure_theme, get_theme
from ..common.labels import get_variable_info, format_header_banner, format_footer_banner
from ..common.presets import get_preset_figsize
from ..common.frame import draw_inner_card

MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def plot_year_month_heatmap(
    df: pd.DataFrame,
    variable: str = "temperature_2m_mean",
    region_name: str = "Region",
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    is_anomaly: bool = False,
    baseline_period: Optional[str] = None,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
) -> plt.Figure:
    """
    Plots a 2D matrix heatmap with Years on Y-axis and Months (Jan-Dec) on X-axis.
    
    Expected df columns: ['year', 'month', 'value']
    """
    figsize, dpi, font_scale = get_preset_figsize(preset)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    theme = apply_figure_theme(fig, ax, theme_name=theme_name, font_scale=font_scale)
    draw_inner_card(fig, rect=(0.05, 0.09, 0.90, 0.73), theme=theme)
    ax.set_facecolor(theme.get("card_fill", "#f0f7ff") if theme_name != "dark_modern" else theme.get("card_bg", "#111827"))
    var_info = get_variable_info(variable)

    df = df.copy()
    if not all(col in df.columns for col in ["year", "month", "value"]):
        ax.text(0.5, 0.5, "Invalid data structure for Year × Month heatmap", ha="center", va="center", color=theme["dim_color"])
        return fig

    # Pivot to Matrix (Year x Month)
    matrix = df.pivot(index="year", columns="month", values="value")
    matrix = matrix.sort_index(ascending=True)
    # Ensure all 12 months exist
    for m in range(1, 13):
        if m not in matrix.columns:
            matrix[m] = np.nan
    matrix = matrix[[m for m in range(1, 13) if m in matrix.columns]]
    matrix.columns = [MONTH_ABBR[int(m) - 1] for m in matrix.columns]

    if matrix.empty:
        ax.text(0.5, 0.5, "No matrix observations available", ha="center", va="center", color=theme["dim_color"])
        format_header_banner(fig, f"Year × Month {var_info['short_title']} Matrix — {region_name}", "No records available for the selected range", theme, font_scale=font_scale)
        format_footer_banner(fig, theme=theme, font_scale=font_scale, show_projection=False)
        return fig

    # Colormap selection
    if is_anomaly:
        cmap = "coolwarm"
        vmax = np.nanmax(np.abs(matrix.values)) if not np.all(np.isnan(matrix.values)) else 2.0
        vmin = -vmax
        center = 0.0
    else:
        cmap = var_info["cmap"]
        vmin = np.nanpercentile(matrix.values, 2) if not np.all(np.isnan(matrix.values)) else None
        vmax = np.nanpercentile(matrix.values, 98) if not np.all(np.isnan(matrix.values)) else None
        center = None

    # Render Heatmap using Seaborn
    cbar_kws = {
        "label": f"{var_info['title']} ({var_info['unit']})" if not is_anomaly else f"Anomaly ({var_info['unit']})",
        "shrink": 0.85,
        "pad": 0.03
    }
    
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=center,
        cbar_kws=cbar_kws,
        linewidths=0.2 if len(matrix) <= 30 else 0.0,
        linecolor=theme["bg_color"],
        annot=(len(matrix) <= 15),
        fmt=".1f",
        annot_kws={"size": int(8 * font_scale)},
    )

    # Style Colorbar
    cbar = ax.collections[0].colorbar
    if cbar:
        cbar.ax.tick_params(colors=theme["dim_color"], labelsize=int(8.5 * font_scale))
        cbar.ax.yaxis.label.set_color(theme["text_color"])
        cbar.ax.yaxis.label.set_fontsize(int(9.5 * font_scale))

    # X and Y labels
    ax.set_xlabel("Month", fontsize=int(10 * font_scale), color=theme["text_color"])
    ax.set_ylabel("Year", fontsize=int(10 * font_scale), color=theme["text_color"])
    ax.tick_params(axis="x", rotation=0, colors=theme["dim_color"], labelsize=int(9 * font_scale))
    
    # Show clean year intervals on y-axis
    y_years = matrix.index.values
    if len(y_years) > 20:
        step = max(1, len(y_years) // 10)
        ax.set_yticks(np.arange(0, len(y_years), step) + 0.5)
        ax.set_yticklabels(y_years[::step], rotation=0, color=theme["dim_color"], fontsize=int(8.5 * font_scale))
    else:
        ax.tick_params(axis="y", rotation=0, colors=theme["dim_color"], labelsize=int(8.5 * font_scale))

    # Header & Footer
    try:
        y_min, y_max = int(y_years[0]), int(y_years[-1])
        year_span_str = f"({y_min}–{y_max})"
    except Exception:
        year_span_str = f"({start_year}–{end_year})" if start_year and end_year else ""

    try:
        date_range_str = f"{y_min}-01-01 -> {y_max}-12-31"
    except Exception:
        date_range_str = f"{start_year}-01-01 -> {end_year}-12-31" if start_year and end_year else "Historical Observations"

    if is_anomaly:
        title = f"Year × Month {var_info['short_title']} Anomalies – {region_name}"
        subtitle = f"{date_range_str}  ·  Baseline {baseline_period or '1991–2020'}"
    else:
        title = f"Year × Month {var_info['short_title']} Matrix – {region_name}"
        subtitle = f"{date_range_str}  ·  Seasonal Cycle & Interannual Variability"

    format_header_banner(fig, title, subtitle, theme, font_scale=font_scale)
    format_footer_banner(
        fig,
        data_source="ERA5 Reanalysis",
        theme=theme,
        font_scale=font_scale,
        show_projection=False,
        temporal_meta="Temporal: Monthly Matrix",
    )

    fig.subplots_adjust(top=0.80, bottom=0.15, left=0.09, right=0.91)
    return fig
