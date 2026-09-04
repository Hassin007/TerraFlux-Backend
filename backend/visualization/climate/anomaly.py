"""
Copernicus / Our World in Data-style climate anomaly visualization.
Displays annual / monthly deviations relative to a 30-year climatological baseline (e.g. 1991–2020).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

from ..common.theme import apply_figure_theme, get_theme
from ..common.labels import get_variable_info, format_header_banner, format_footer_banner
from ..common.presets import get_preset_figsize
from ..common.frame import draw_inner_card


def plot_climate_anomaly(
    df: pd.DataFrame,
    variable: str = "temperature_2m_mean",
    region_name: str = "Region",
    baseline_period: str = "1991-2020",
    baseline_mean: Optional[float] = None,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
    chart_style: str = "bars_and_line",  # 'bars_and_line', 'line_only', 'bars_only'
) -> plt.Figure:
    """
    Plots a Copernicus/OWID-style research climate anomaly figure.
    
    Expected df columns:
      - 'year' (int/float)
      - 'anomaly' (float)
      - optional 'upper_bound', 'lower_bound'
      - optional 'smoothed' (5-year / 10-year mean)
    """
    figsize, dpi, font_scale = get_preset_figsize(preset)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    theme = apply_figure_theme(fig, ax, theme_name=theme_name, font_scale=font_scale)
    draw_inner_card(fig, rect=(0.05, 0.09, 0.90, 0.73), theme=theme)
    ax.set_facecolor(theme.get("card_fill", "#f0f7ff") if theme_name != "dark_modern" else theme.get("card_bg", "#111827"))
    var_info = get_variable_info(variable)

    df = df.copy().sort_values("year")
    years = df["year"].values
    anomalies = df["anomaly"].values

    if len(years) == 0:
        ax.text(0.5, 0.5, "No anomaly data available", ha="center", va="center", color=theme["dim_color"])
        return fig

    # 1. Zero Baseline Line
    ax.axhline(0, color=theme["dim_color"], linewidth=1.2, linestyle="-", alpha=0.8, zorder=2)

    # 2. Uncertainty / Bound Envelope if present
    if "upper_bound" in df.columns and "lower_bound" in df.columns:
        ax.plot(years, df["upper_bound"], color="#94a3b8", alpha=0.55, linewidth=0.8, linestyle="--", label="Upper bound")
        ax.plot(years, df["lower_bound"], color="#94a3b8", alpha=0.55, linewidth=0.8, linestyle="--", label="Lower bound")
        ax.fill_between(years, df["lower_bound"], df["upper_bound"], color="#cbd5e1", alpha=0.2, zorder=1)

    # 3. Anomaly Bars
    pos_mask = anomalies >= 0
    neg_mask = anomalies < 0

    if chart_style in ["bars_and_line", "bars_only"]:
        width = 0.75 if len(years) < 40 else 0.85
        ax.bar(
            years[pos_mask], anomalies[pos_mask],
            color=theme["anomaly_pos"],
            width=width,
            alpha=0.65,
            edgecolor=theme["anomaly_pos"],
            linewidth=0.5,
            zorder=3,
            label="Positive Anomaly (Warming)"
        )
        ax.bar(
            years[neg_mask], anomalies[neg_mask],
            color=theme["anomaly_neg"],
            width=width,
            alpha=0.65,
            edgecolor=theme["anomaly_neg"],
            linewidth=0.5,
            zorder=3,
            label="Negative Anomaly (Cooling)"
        )

    # 4. Smoothed / Running Average Curve (OWID / Copernicus Style)
    if "smoothed" in df.columns and df["smoothed"].notna().any():
        smoothed_vals = df["smoothed"].values
    else:
        # Compute 5-year centered rolling mean
        smoothed_vals = pd.Series(anomalies).rolling(window=min(5, max(3, len(anomalies)//5)), center=True, min_periods=1).mean().values

    line_label = "Running Average" if chart_style == "bars_and_line" else "Average"
    ax.plot(
        years, smoothed_vals,
        color=theme["anomaly_pos"] if smoothed_vals[-1] >= 0 else theme["anomaly_neg"],
        linewidth=2.4,
        zorder=5,
        label=line_label
    )

    # End point annotation
    last_year = years[-1]
    last_val = smoothed_vals[-1]
    sign = "+" if last_val >= 0 else ""
    ax.annotate(
        f"{sign}{last_val:.2f} {var_info['unit']}",
        xy=(last_year, last_val),
        xytext=(last_year + 0.8, last_val),
        fontsize=int(9 * font_scale),
        fontweight="bold",
        color=theme["anomaly_pos"] if last_val >= 0 else theme["anomaly_neg"],
        va="center"
    )

    # Styling Axes
    ax.set_ylabel(f"Anomaly relative to {baseline_period} ({var_info['unit']})", fontsize=int(10 * font_scale))
    ax.set_xlabel("Year", fontsize=int(10 * font_scale))
    ax.legend(loc="upper left", frameon=True, facecolor=theme["bg_color"], edgecolor=theme["border_color"], fontsize=int(8.5 * font_scale))

    # Format Header & Footer
    start_y = int(years[0])
    end_y = int(years[-1])
    base_info_str = f"compared to the {baseline_period} baseline mean ({baseline_mean:.1f} {var_info['unit']})" if baseline_mean is not None else f"compared to the {baseline_period} baseline mean"
    
    title = f"Annual {var_info['short_title']} Anomalies – {region_name}"
    subtitle = f"{start_y}-01-01 -> {end_y}-12-31  ·  Baseline {baseline_period}"
    format_header_banner(fig, title, subtitle, theme, font_scale=font_scale)
    format_footer_banner(
        fig,
        data_source="ERA5 Reanalysis",
        theme=theme,
        font_scale=font_scale,
        show_projection=False,
        temporal_meta="Temporal: Annual Deviations",
    )

    fig.subplots_adjust(top=0.80, bottom=0.15, left=0.09, right=0.91)
    return fig
