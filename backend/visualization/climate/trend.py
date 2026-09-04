"""
Time-series climate trend visualization with multi-decadal observations,
rolling moving average, and linear regression trend slope.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

from ..common.theme import apply_figure_theme, get_theme
from ..common.labels import get_variable_info, format_header_banner, format_footer_banner
from ..common.presets import get_preset_figsize
from ..common.frame import draw_inner_card
from backend.tools.trend_math import compute_ols_trend
from backend.models.agent import InsufficientDataForTrendError


def plot_climate_trend(
    df: pd.DataFrame,
    variable: str = "temperature_2m_mean",
    region_name: str = "Region",
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
    window_size: int = 12,
) -> plt.Figure:
    """
    Plots a research-grade climate time series trend figure.
    
    Expected df columns: ['time' (or datetime index), 'value']
    """
    figsize, dpi, font_scale = get_preset_figsize(preset)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    theme = apply_figure_theme(fig, ax, theme_name=theme_name, font_scale=font_scale)
    draw_inner_card(fig, rect=(0.05, 0.09, 0.90, 0.73), theme=theme)
    ax.set_facecolor(theme.get("card_fill", "#f0f7ff") if theme_name != "dark_modern" else theme.get("card_bg", "#111827"))
    var_info = get_variable_info(variable)
    
    # Process dataframe
    df = df.copy()
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time")
        x_dates = df["time"].values
        y_vals = df["value"].values
    else:
        x_dates = np.array(df.index)
        y_vals = df["value"].values

    if len(y_vals) == 0 or np.all(np.isnan(y_vals)):
        ax.text(0.5, 0.5, "No climate data available for selected range", ha="center", va="center", color=theme["dim_color"])
        return fig

    # 1. Raw Observations
    ax.plot(
        x_dates, y_vals,
        color=theme["dim_color"],
        alpha=0.45,
        linewidth=1.0,
        label="Monthly / Daily Observations",
        zorder=2
    )

    # 2. Rolling Moving Average
    if len(y_vals) >= window_size:
        rolling_series = pd.Series(y_vals).rolling(window=window_size, center=True).mean()
        rolling_std = pd.Series(y_vals).rolling(window=window_size, center=True).std()
        
        ax.plot(
            x_dates, rolling_series.values,
            color=theme["accent_color"],
            linewidth=2.2,
            label=f"{window_size}-Period Rolling Mean",
            zorder=3
        )
        ax.fill_between(
            x_dates,
            (rolling_series - rolling_std).values,
            (rolling_series + rolling_std).values,
            color=theme["accent_color"],
            alpha=0.12,
            label="±1σ Variability Envelope",
            zorder=1
        )

    # 3. Linear Trendline
    try:
        x_numeric = np.arange(len(y_vals))
        ols = compute_ols_trend(y_vals=y_vals, x_numeric=x_numeric, min_valid_points=2)
        slope = ols["slope"]
        intercept = ols["intercept"]
        trend_y = slope * x_numeric + intercept
        total_change = ols["total_change"]
        change_sign = "+" if total_change >= 0 else ""
        
        ax.plot(
            x_dates, trend_y,
            color=theme["anomaly_pos"] if total_change >= 0 else theme["anomaly_neg"],
            linestyle="--",
            linewidth=1.8,
            label=f"Linear Trend ({change_sign}{total_change:.2f} {var_info['unit']} overall)",
            zorder=4
        )
    except InsufficientDataForTrendError:
        pass

    # Axis Labels & Limits
    ax.set_ylabel(f"{var_info['title']} ({var_info['unit']})", fontsize=int(10 * font_scale))
    ax.legend(loc="upper left", frameon=True, facecolor=theme["bg_color"], edgecolor=theme["border_color"], fontsize=int(8.5 * font_scale))
    
    # Header & Footer
    start_str = str(start_year) if start_year else (pd.to_datetime(x_dates[0]).strftime('%Y') if len(x_dates) else "")
    end_str = str(end_year) if end_year else (pd.to_datetime(x_dates[-1]).strftime('%Y') if len(x_dates) else "")
    period_str = f"({start_str}–{end_str})" if start_str and end_str else ""
    
    title = f"{var_info['title']} Trend – {region_name}"
    date_range_str = f"{start_str}-01-01 -> {end_str}-12-31" if start_str and end_str else "Historical Observations"
    subtitle = f"{date_range_str}  ·  Rolling Mean & Trajectory"
    format_header_banner(fig, title, subtitle, theme, font_scale=font_scale)
    format_footer_banner(
        fig,
        data_source="ERA5 Reanalysis",
        theme=theme,
        font_scale=font_scale,
        show_projection=False,
        temporal_meta="Temporal: Monthly Aggregation",
    )
    
    fig.subplots_adjust(top=0.80, bottom=0.15, left=0.09, right=0.91)
    return fig
