"""
Climate distribution and extremes visualization module.
Generates histograms, Kernel Density Estimates (KDE), percentile markers (P10, P50, P90, P95),
and summary statistics of extremes.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, Optional

from ..common.theme import apply_figure_theme, get_theme
from ..common.labels import get_variable_info, format_header_banner, format_footer_banner
from ..common.presets import get_preset_figsize
from ..common.frame import draw_inner_card


def plot_climate_distribution(
    values: np.ndarray,
    variable: str = "temperature_2m_mean",
    region_name: str = "Region",
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
    bins: int = 35,
) -> plt.Figure:
    """
    Plots a research-grade distribution histogram + KDE + percentile lines.
    """
    figsize, dpi, font_scale = get_preset_figsize(preset)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    theme = apply_figure_theme(fig, ax, theme_name=theme_name, font_scale=font_scale)
    draw_inner_card(fig, rect=(0.05, 0.09, 0.90, 0.73), theme=theme)
    ax.set_facecolor(theme.get("card_fill", "#f0f7ff") if theme_name != "dark_modern" else theme.get("card_bg", "#111827"))
    var_info = get_variable_info(variable)

    clean_vals = values[~np.isnan(values)]
    if len(clean_vals) < 5:
        ax.text(0.5, 0.5, "Insufficient observations for distribution analysis", ha="center", va="center", color=theme["dim_color"])
        return fig

    # 1. Statistical Calculations
    mean_val = float(np.mean(clean_vals))
    median_val = float(np.median(clean_vals))
    p10 = float(np.percentile(clean_vals, 10))
    p90 = float(np.percentile(clean_vals, 90))
    p95 = float(np.percentile(clean_vals, 95))
    min_val = float(np.min(clean_vals))
    max_val = float(np.max(clean_vals))
    std_val = float(np.std(clean_vals))

    # 2. Histogram
    n, bin_edges, patches = ax.hist(
        clean_vals,
        bins=bins,
        density=True,
        color=theme["accent_color"],
        alpha=0.45,
        edgecolor=theme["bg_color"],
        linewidth=0.8,
        label="Observation Frequency",
        zorder=2
    )

    # 3. Kernel Density Estimate (KDE)
    try:
        kde = stats.gaussian_kde(clean_vals)
        x_eval = np.linspace(min_val - 0.1 * std_val, max_val + 0.1 * std_val, 250)
        ax.plot(
            x_eval, kde(x_eval),
            color=theme["accent_color"],
            linewidth=2.2,
            label="Empirical Density (KDE)",
            zorder=3
        )
    except Exception:
        pass

    # 4. Percentile & Central Tendency Marker Lines
    y_max = ax.get_ylim()[1]
    
    # Median
    ax.axvline(median_val, color=theme["text_color"], linestyle="-", linewidth=1.8, label=f"Median (P50): {median_val:.1f} {var_info['unit']}", zorder=4)
    # Mean
    ax.axvline(mean_val, color=theme["dim_color"], linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.1f} {var_info['unit']}", zorder=4)
    # 90th & 95th Percentile (Extremes)
    ax.axvline(p90, color="#f59e0b", linestyle=":", linewidth=1.6, label=f"90th Percentile: {p90:.1f} {var_info['unit']}", zorder=4)
    ax.axvline(p95, color=theme["anomaly_pos"], linestyle="-.", linewidth=1.8, label=f"95th Percentile (Extreme): {p95:.1f} {var_info['unit']}", zorder=4)

    # 5. Summary Stats Box in Top Right
    stats_text = (
        f"Sample Count: {len(clean_vals):,}\n"
        f"Mean ± Std: {mean_val:.1f} ± {std_val:.1f} {var_info['unit']}\n"
        f"10th – 90th %ile: [{p10:.1f}, {p90:.1f}] {var_info['unit']}\n"
        f"Extremes (Min / Max): {min_val:.1f} / {max_val:.1f} {var_info['unit']}"
    )
    ax.text(
        0.97, 0.94,
        stats_text,
        transform=ax.transAxes,
        fontsize=int(8.5 * font_scale),
        color=theme["text_color"],
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=theme["bg_color"], edgecolor=theme["border_color"], alpha=0.92)
    )

    # 6. Axes Styling
    ax.set_xlabel(f"{var_info['title']} ({var_info['unit']})", fontsize=int(10 * font_scale))
    ax.set_ylabel("Probability Density", fontsize=int(10 * font_scale))
    ax.legend(loc="upper left", frameon=True, facecolor=theme["bg_color"], edgecolor=theme["border_color"], fontsize=int(8 * font_scale))

    date_range_str = f"{start_year}-01-01 -> {end_year}-12-31" if start_year and end_year else "Historical Observations"
    title = f"{var_info['short_title']} Distribution & Extremes – {region_name}"
    subtitle = f"{date_range_str}  ·  Probability Density & Thresholds"
    format_header_banner(fig, title, subtitle, theme, font_scale=font_scale)
    format_footer_banner(
        fig,
        data_source="ERA5 Reanalysis",
        theme=theme,
        font_scale=font_scale,
        show_projection=False,
        temporal_meta="Temporal: Probability Density Function",
    )

    fig.subplots_adjust(top=0.80, bottom=0.15, left=0.09, right=0.91)
    return fig
