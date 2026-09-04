"""
Seasonal Climatology (Climograph) visualization.
Displays the 12-month meteorological annual cycle with:
  - Monthly precipitation totals (mm) on Left Y-axis (bars)
  - Average monthly temperature (°C) on Right Y-axis (line with markers)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

from ..common.theme import apply_figure_theme, get_theme
from ..common.labels import format_header_banner, format_footer_banner
from ..common.presets import get_preset_figsize
from ..common.frame import draw_inner_card

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]


def plot_seasonal_climatology(
    df_climatology: pd.DataFrame,
    region_name: str = "Region",
    start_year: int = 1980,
    end_year: int = 2026,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
) -> plt.Figure:
    """
    Plots a dual-axis climograph (Monthly Precipitation Bars + Average Temperature Line).
    
    Expected df_climatology columns:
      - 'month' (1 to 12)
      - 'precipitation_sum' (mm monthly mean total)
      - 'temperature_2m_mean' (°C monthly mean)
    """
    figsize, dpi, font_scale = get_preset_figsize(preset)
    fig, ax_precip = plt.subplots(figsize=figsize, dpi=dpi)
    theme = apply_figure_theme(fig, ax_precip, theme_name=theme_name, font_scale=font_scale)
    draw_inner_card(fig, rect=(0.05, 0.09, 0.90, 0.73), theme=theme)
    ax_precip.set_facecolor(theme.get("card_fill", "#f0f7ff") if theme_name != "dark_modern" else theme.get("card_bg", "#111827"))

    df = df_climatology.copy().sort_values("month")
    months = df["month"].values
    precip_vals = df["precipitation_sum"].values if "precipitation_sum" in df.columns else np.zeros(len(months))
    temp_vals = df["temperature_2m_mean"].values if "temperature_2m_mean" in df.columns else np.zeros(len(months))

    x_indices = np.arange(len(months))
    month_labels = [MONTH_NAMES[int(m) - 1] for m in months]

    # 1. Left Y-Axis: Monthly Precipitation Bars
    bar_width = 0.45
    bars = ax_precip.bar(
        x_indices, precip_vals,
        width=bar_width,
        color=theme["precip_bar"],
        alpha=0.88,
        label="Monthly Precipitation (mm)",
        zorder=2
    )
    ax_precip.set_ylabel("Monthly Precipitation (mm)", fontsize=int(10.5 * font_scale), color=theme["text_color"], labelpad=8)
    ax_precip.set_ylim(bottom=0, top=max(10.0, np.nanmax(precip_vals) * 1.25))

    # 2. Right Y-Axis: Average Monthly Temperature Line
    ax_temp = ax_precip.twinx()
    ax_temp.spines["top"].set_visible(False)
    ax_temp.spines["left"].set_visible(False)
    ax_temp.spines["right"].set_color(theme["border_color"])
    ax_temp.grid(False) # avoid overlapping gridlines

    line = ax_temp.plot(
        x_indices, temp_vals,
        color=theme["temp_line"],
        linewidth=2.8,
        marker="o",
        markersize=6.5,
        markerfacecolor=theme["temp_line"],
        markeredgecolor="#ffffff",
        markeredgewidth=1.2,
        label="Average Monthly Temperature (°C)",
        zorder=5
    )
    ax_temp.set_ylabel("Average Monthly Temperature (°C)", fontsize=int(10.5 * font_scale), color=theme["text_color"], labelpad=8)
    ax_temp.tick_params(colors=theme["dim_color"], labelsize=int(9 * font_scale), length=4)
    
    # Adjust temperature limits for visual balance
    temp_min, temp_max = np.nanmin(temp_vals), np.nanmax(temp_vals)
    t_pad = max(3.0, (temp_max - temp_min) * 0.25)
    ax_temp.set_ylim(temp_min - t_pad, temp_max + t_pad)

    # 3. X-Axis Month Names
    ax_precip.set_xticks(x_indices)
    ax_precip.set_xticklabels(month_labels, rotation=30, ha="right", fontsize=int(9.5 * font_scale))
    ax_precip.set_xlim(-0.6, len(months) - 0.4)

    # 4. Unified Legend
    handles1, labels1 = ax_precip.get_legend_handles_labels()
    handles2, labels2 = ax_temp.get_legend_handles_labels()
    ax_precip.legend(
        handles1 + handles2, labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=True,
        facecolor=theme.get("bg_color", "#ffffff"),
        edgecolor=theme.get("border_color", "#cbd5e1"),
        fontsize=int(9.5 * font_scale)
    )

    # 5. Header & Footer
    title = f"Seasonal Climatology (Climograph) – {region_name}"
    subtitle = f"{start_year}-01-01 -> {end_year}-12-31  ·  Monthly Cycle Climatology"
    format_header_banner(fig, title, subtitle, theme, font_scale=font_scale)
    format_footer_banner(
        fig,
        data_source="ERA5 Reanalysis",
        theme=theme,
        font_scale=font_scale,
        show_projection=False,
        temporal_meta="Temporal: Monthly Climatology",
    )

    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.09, right=0.91)
    return fig
