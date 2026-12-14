"""
Central Figure Registry for TerraFlux Visualization Engine.
Maps figure_type to rendering handlers, metadata descriptions, compatible parameters, and export format restrictions.
"""

from typing import Dict, Any, Callable, Optional, Tuple
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from backend.models.map_scale import MapColorScale
from backend.tools.map_surface import MapSurface, PreparedMapGeometry

from .common.presets import PRESETS
from .common.labels import VARIABLE_METADATA, get_variable_info
from .data import (
    fetch_historical_climate_series,
    build_climate_dataframe,
    compute_annual_anomalies,
    compute_climatology_climograph,
    compute_year_month_matrix,
    load_climate_baseline,
)

from .climate.trend import plot_climate_trend
from .climate.anomaly import plot_climate_anomaly
from .climate.climatology import plot_seasonal_climatology
from .climate.precipitation import plot_precipitation_bars
from .climate.distribution import plot_climate_distribution
from .climate.heatmap import plot_year_month_heatmap

from .spatial.spatial_map import plot_spatial_climate_map
from .spatial.temperature_map import plot_temperature_map
from .spatial.precipitation_map import plot_precipitation_map
from .spatial.anomaly_map import plot_anomaly_map


# ── Figure Type Catalog Metadata ───────────────────────────────────────────────

FIGURE_CATALOG: Dict[str, Dict[str, Any]] = {
    "trend": {
        "id": "trend",
        "name": "Time-Series Climate Trend",
        "category": "chart",
        "description": "Multi-decadal historical trajectories with moving averages, variability envelope, and linear trendline.",
        "supported_formats": ["png", "pdf"],
        "default_preset": "presentation_16_9",
        "default_variable": "temperature_2m_mean",
        "supports_baseline": False,
    },
    "anomaly": {
        "id": "anomaly",
        "name": "Climate Anomaly (Copernicus Style)",
        "category": "chart",
        "description": "Research-grade annual deviations relative to a 30-year baseline (e.g. 1991–2020) with warming/cooling bars and running average.",
        "supported_formats": ["png", "pdf"],
        "default_preset": "presentation_16_9",
        "default_variable": "temperature_2m_mean",
        "supports_baseline": True,
    },
    "climatology": {
        "id": "climatology",
        "name": "Seasonal Climatology (Climograph)",
        "category": "chart",
        "description": "Dual-axis meteorological climograph: monthly precipitation totals (bars) + average monthly temperature (line).",
        "supported_formats": ["png", "pdf"],
        "default_preset": "presentation_16_9",
        "default_variable": "temperature_2m_mean",
        "supports_baseline": False,
    },
    "precipitation": {
        "id": "precipitation",
        "name": "Precipitation Totals",
        "category": "chart",
        "description": "Precipitation totals with intensity-graded bars and historical normal reference line.",
        "supported_formats": ["png", "pdf"],
        "default_preset": "presentation_16_9",
        "default_variable": "precipitation_sum",
        "supports_baseline": False,
    },
    "distribution": {
        "id": "distribution",
        "name": "Distribution & Extremes",
        "category": "chart",
        "description": "Probability density histogram, KDE curve, median/mean, and 10th/90th/95th extreme percentile thresholds.",
        "supported_formats": ["png", "pdf"],
        "default_preset": "presentation_16_9",
        "default_variable": "temperature_2m_mean",
        "supports_baseline": False,
    },
    "heatmap": {
        "id": "heatmap",
        "name": "Year × Month Matrix Heatmap",
        "category": "chart",
        "description": "2D Year × Month matrix simultaneously highlighting seasonality, interannual variability, and decadal changes.",
        "supported_formats": ["png", "pdf"],
        "default_preset": "presentation_16_9",
        "default_variable": "temperature_2m_mean",
        "supports_baseline": True,
    },
    "spatial_map": {
        "id": "spatial_map",
        "name": "Publication Spatial Map",
        "category": "map",
        "description": "Cartographic figure with clipped region boundary, dynamic variable colormap/scale, ADM1 provincial lines for countries, and metadata footer.",
        "supported_formats": ["png", "svg", "pdf"],
        "default_preset": "presentation_16_9",
        "default_variable": "temperature_2m_mean",
        "supports_baseline": False,
    },
}

BASELINE_OPTIONS = [
    {"id": "1991-2020", "label": "1991–2020 (Current WMO Standard)"},
    {"id": "1981-2010", "label": "1981–2010 (Previous WMO Standard)"},
    {"id": "1961-1990", "label": "1961–1990 (Pre-Rapid Warming)"},
]


def get_catalog() -> Dict[str, Any]:
    """Returns the visualization catalog for frontend consumption."""
    return {
        "figure_types": list(FIGURE_CATALOG.values()),
        "presets": [
            {"id": k, "name": v["name"], "aspect_ratio": v["aspect_ratio"], "dpi": v["dpi"], "description": v["description"]}
            for k, v in PRESETS.items()
        ],
        "baseline_options": BASELINE_OPTIONS,
        "variables": [
            {"id": k, "title": v["title"], "short_title": v["short_title"], "unit": v["unit"]}
            for k, v in VARIABLE_METADATA.items()
        ],
    }


def render_figure_by_type(
    figure_type: str,
    region_name: str,
    latitude: float,
    longitude: float,
    variable: str = "temperature_2m_mean",
    start_year: int = 1980,
    end_year: int = 2026,
    baseline_period: str = "1991-2020",
    preset: str = "presentation_16_9",
    theme: str = "publication_light",
    boundary_geojson: Optional[Dict[str, Any]] = None,
    climate_grid: Optional[list] = None,
    admin_level: int = 0,
    time_label: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    map_color_scale: MapColorScale | None = None,
    map_surface: MapSurface | None = None,
    aggregation_mode: str = "mean",
    prepared_map_geometry: PreparedMapGeometry | None = None,
) -> plt.Figure:
    """
    High-level orchestrator that fetches data, computes analytics, and renders the requested figure.
    """
    fig_type = figure_type.lower().strip()
    try:
        from tools.openmeteo_client import clamp_historical_date
    except ImportError:
        from backend.tools.openmeteo_client import clamp_historical_date

    start_date, end_date = clamp_historical_date(f"{start_year}-01-01", f"{end_year}-12-31")

    # ── SPATIAL MAP TYPES ──────────────────────────────────────────────────────
    if fig_type in ["spatial_map", "temperature_map", "precipitation_map", "anomaly_map"]:
        t_label = time_label or f"{start_year}–{end_year} Historical Period"
        if not boundary_geojson:
            # Fallback point bounding box
            boundary_geojson = {
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [longitude - 1.0, latitude - 1.0],
                            [longitude + 1.0, latitude - 1.0],
                            [longitude + 1.0, latitude + 1.0],
                            [longitude - 1.0, latitude + 1.0],
                            [longitude - 1.0, latitude - 1.0],
                        ]]
                    }
                }]
            }
        return plot_spatial_climate_map(
            boundary_geojson=boundary_geojson,
            climate_grid=climate_grid,
            variable=variable,
            region_name=region_name,
            time_label=t_label,
            admin_level=admin_level,
            preset=preset,
            theme_name=theme,
            show_adm1_lines=True,
            vmin=vmin,
            vmax=vmax,
            map_color_scale=map_color_scale,
            map_surface=map_surface,
            aggregation_mode=aggregation_mode,
            prepared_map_geometry=prepared_map_geometry,
        )

    # ── CLIMATE TIME-SERIES & STATISTICAL CHART TYPES ─────────────────────────
    # Variable Isolation: Request only the exact variable(s) required by this chart
    if fig_type == "climatology":
        needed_vars = list(dict.fromkeys(["temperature_2m_mean", "precipitation_sum", variable]))
    else:
        needed_vars = [variable]

    # Fetch historical daily time series via FlatBuffers
    raw_data = fetch_historical_climate_series(
        latitude=latitude,
        longitude=longitude,
        start_date=start_date,
        end_date=end_date,
        variables=needed_vars,
    )
    df_daily = build_climate_dataframe(raw_data.get("daily", {}))
    baseline_df = None
    if fig_type == "anomaly" or (fig_type == "heatmap" and baseline_period):
        baseline_df = load_climate_baseline(df_daily, variable, baseline_period, latitude, longitude)

    if fig_type == "trend":
        # Monthly mean aggregation
        if not df_daily.empty and variable in df_daily.columns:
            agg_func = "sum" if "precipitation" in variable or "radiation" in variable else "mean"
            df_monthly = df_daily.groupby(pd.Grouper(key="time", freq="MS"))[variable].agg(agg_func).reset_index()
            df_monthly.rename(columns={variable: "value"}, inplace=True)
        else:
            df_monthly = pd.DataFrame(columns=["time", "value"])

        return plot_climate_trend(
            df=df_monthly,
            variable=variable,
            region_name=region_name,
            start_year=start_year,
            end_year=end_year,
            preset=preset,
            theme_name=theme,
            window_size=12,
        )

    elif fig_type == "anomaly":
        annual_df, base_mean = compute_annual_anomalies(
            df=df_daily,
            variable=variable,
            baseline_str=baseline_period,
            baseline_df=baseline_df,
        )
        return plot_climate_anomaly(
            df=annual_df,
            variable=variable,
            region_name=region_name,
            baseline_period=baseline_period,
            baseline_mean=base_mean,
            preset=preset,
            theme_name=theme,
        )

    elif fig_type == "climatology":
        clim_df = compute_climatology_climograph(df_daily)
        return plot_seasonal_climatology(
            df_climatology=clim_df,
            region_name=region_name,
            start_year=start_year,
            end_year=end_year,
            preset=preset,
            theme_name=theme,
        )

    elif fig_type == "precipitation":
        if not df_daily.empty and "precipitation_sum" in df_daily.columns:
            df_precip = df_daily.groupby(pd.Grouper(key="time", freq="MS"))["precipitation_sum"].sum().reset_index()
            df_precip.rename(columns={"precipitation_sum": "precipitation"}, inplace=True)
        else:
            df_precip = pd.DataFrame(columns=["time", "precipitation"])

        return plot_precipitation_bars(
            df=df_precip,
            region_name=region_name,
            start_year=start_year,
            end_year=end_year,
            preset=preset,
            theme_name=theme,
        )

    elif fig_type == "distribution":
        vals = df_daily[variable].dropna().values if (not df_daily.empty and variable in df_daily.columns) else np.array([])
        return plot_climate_distribution(
            values=vals,
            variable=variable,
            region_name=region_name,
            start_year=start_year,
            end_year=end_year,
            preset=preset,
            theme_name=theme,
        )

    elif fig_type == "heatmap":
        is_anom = (baseline_period is not None and baseline_period != "")
        matrix_df = compute_year_month_matrix(
            df=df_daily,
            variable=variable,
            is_anomaly=is_anom,
            baseline_str=baseline_period,
            baseline_df=baseline_df,
        )
        return plot_year_month_heatmap(
            df=matrix_df,
            variable=variable,
            region_name=region_name,
            start_year=start_year,
            end_year=end_year,
            is_anomaly=is_anom,
            baseline_period=baseline_period,
            preset=preset,
            theme_name=theme,
        )

    else:
        # Fallback to trend
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, f"Unknown figure type '{figure_type}'", ha="center", va="center")
        return fig
