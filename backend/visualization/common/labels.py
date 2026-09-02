"""
Variable labels, unit definitions, colormaps, and metadata formatters.
"""

from typing import Dict, Any, Tuple
from datetime import datetime
import matplotlib.colors as mcolors

# Custom TerraFlux 1:1 Colormaps synchronized with GEE and Frontend palettes
_HEX_TEMPERATURE = [
    "#312e81", "#3b82f6", "#06b6d4", "#10b981", "#84cc16",
    "#eab308", "#f97316", "#ef4444", "#b91c1c", "#6b0000",
]
_HEX_PRECIPITATION = [
    "#f7fbff", "#c6dbef", "#6baed6", "#3182bd", "#08519c",
    "#238b45", "#e6550d", "#a50f15", "#542788", "#3f007d",
]
_HEX_WIND = [
    "#f0fdfa", "#a7f3d0", "#38bdf8", "#3b82f6", "#facc15",
    "#fb923c", "#f97316", "#ef4444", "#a855f7", "#581c87",
]
_HEX_HUMIDITY = [
    "#d97706", "#f59e0b", "#fde047", "#a3e635", "#34d399",
    "#22d3ee", "#38bdf8", "#2563eb", "#1e40af",
]
_HEX_SOIL_MOISTURE = [
    "#fef3c7", "#fde68a", "#f59e0b", "#d97706", "#b45309",
    "#92400e", "#78350f", "#451a03",
]
_HEX_SNOW = [
    "#f8fafc", "#e2e8f0", "#bae6fd", "#7dd3fc", "#38bdf8",
    "#0284c7", "#1d4ed8", "#1e3a8a",
]
_HEX_SOLAR = [
    "#fef9c3", "#fef08a", "#fde047", "#facc15", "#fb923c",
    "#f97316", "#ef4444", "#b91c1c", "#7f1d1d",
]

CMAP_TEMPERATURE = mcolors.LinearSegmentedColormap.from_list("terraflux_temperature", _HEX_TEMPERATURE)
CMAP_PRECIPITATION = mcolors.LinearSegmentedColormap.from_list("terraflux_precipitation", _HEX_PRECIPITATION)
CMAP_WIND = mcolors.LinearSegmentedColormap.from_list("terraflux_wind", _HEX_WIND)
CMAP_HUMIDITY = mcolors.LinearSegmentedColormap.from_list("terraflux_humidity", _HEX_HUMIDITY)
CMAP_SOIL_MOISTURE = mcolors.LinearSegmentedColormap.from_list("terraflux_soil_moisture", _HEX_SOIL_MOISTURE)
CMAP_SNOW = mcolors.LinearSegmentedColormap.from_list("terraflux_snow", _HEX_SNOW)
CMAP_SOLAR = mcolors.LinearSegmentedColormap.from_list("terraflux_solar", _HEX_SOLAR)

VARIABLE_METADATA: Dict[str, Dict[str, Any]] = {
    "temperature_2m_mean": {
        "title": "2-m Mean Air Temperature",
        "short_title": "Mean Temperature",
        "unit": "°C",
        "unit_long": "Degrees Celsius (°C)",
        "cmap": CMAP_TEMPERATURE,
        "diverging": False,
        "default_range": (-10.0, 45.0),
        "agg_type": "mean",
    },
    "temperature_2m_max": {
        "title": "2-m Maximum Air Temperature",
        "short_title": "Maximum Temperature",
        "unit": "°C",
        "unit_long": "Degrees Celsius (°C)",
        "cmap": CMAP_TEMPERATURE,
        "diverging": False,
        "default_range": (0.0, 48.0),
        "agg_type": "mean",
    },
    "temperature_2m_min": {
        "title": "2-m Minimum Air Temperature",
        "short_title": "Minimum Temperature",
        "unit": "°C",
        "unit_long": "Degrees Celsius (°C)",
        "cmap": CMAP_TEMPERATURE,
        "diverging": False,
        "default_range": (-15.0, 35.0),
        "agg_type": "mean",
    },
    "precipitation_sum": {
        "title": "Precipitation Total",
        "short_title": "Precipitation",
        "unit": "mm",
        "unit_long": "Millimeters (mm)",
        "cmap": CMAP_PRECIPITATION,
        "diverging": False,
        "default_range": (0.0, 500.0),
        "agg_type": "sum",
    },
    "wind_speed_10m_max": {
        "title": "10-m Maximum Wind Speed",
        "short_title": "Wind Speed",
        "unit": "km/h",
        "unit_long": "Kilometers per hour (km/h)",
        "cmap": CMAP_WIND,
        "diverging": False,
        "default_range": (0.0, 60.0),
        "agg_type": "mean",
    },
    "relative_humidity_2m_mean": {
        "title": "2-m Relative Humidity",
        "short_title": "Relative Humidity",
        "unit": "%",
        "unit_long": "Percent (%)",
        "cmap": CMAP_HUMIDITY,
        "diverging": False,
        "default_range": (0.0, 100.0),
        "agg_type": "mean",
    },
    "shortwave_radiation_sum": {
        "title": "Solar Radiation Flux",
        "short_title": "Solar Radiation",
        "unit": "MJ/m²",
        "unit_long": "Megajoules per square meter (MJ/m²)",
        "cmap": CMAP_SOLAR,
        "diverging": False,
        "default_range": (0.0, 30.0),
        "agg_type": "sum",
    },
    "soil_moisture_0_to_7cm_mean": {
        "title": "Volumetric Soil Moisture (0–7 cm)",
        "short_title": "Soil Moisture",
        "unit": "m³/m³",
        "unit_long": "Cubic meters per cubic meter (m³/m³)",
        "cmap": CMAP_SOIL_MOISTURE,
        "diverging": False,
        "default_range": (0.0, 0.45),
        "agg_type": "mean",
    },
    "snow_depth_max": {
        "title": "Maximum Snow Depth",
        "short_title": "Snow Depth",
        "unit": "m",
        "unit_long": "Meters (m)",
        "cmap": CMAP_SNOW,
        "diverging": False,
        "default_range": (0.0, 1.5),
        "agg_type": "mean",
    },
    "et0_fao_evapotranspiration": {
        "title": "FAO Reference Evapotranspiration (ET0)",
        "short_title": "Evapotranspiration",
        "unit": "mm",
        "unit_long": "Millimeters (mm)",
        "cmap": CMAP_SOIL_MOISTURE,
        "diverging": False,
        "default_range": (0.0, 15.0),
        "agg_type": "sum",
    },
}


def get_variable_info(var_key: str) -> Dict[str, Any]:
    """Return variable metadata with fallback."""
    if var_key in VARIABLE_METADATA:
        return VARIABLE_METADATA[var_key]
    
    clean_title = var_key.replace("_", " ").title()
    return {
        "title": clean_title,
        "short_title": clean_title,
        "unit": "units",
        "unit_long": "Units",
        "cmap": "turbo",
        "diverging": False,
        "default_range": (0.0, 100.0),
        "agg_type": "mean",
    }


def format_header_banner(fig, title: str, subtitle: str, theme: Dict[str, Any], font_scale: float = 1.0):
    """
    Renders top title and subtitle banner with subtle TerraFlux brand signature.
    """
    theme = theme or {}
    accent_color = theme.get("accent_color", "#176B63")
    
    # Subtle brand header signature
    fig.text(
        0.05, 0.965,
        "TERRAFLUX  ·  PLANETARY INTELLIGENCE",
        fontsize=max(7, int(7.5 * font_scale)),
        fontweight="bold",
        color=accent_color,
        ha="left",
        va="top"
    )
    
    # Main Figure Title
    fig.text(
        0.05, 0.925,
        title,
        fontsize=max(10, int(13.5 * font_scale)),
        fontweight="bold",
        color=theme.get("text_color", "#1e293b"),
        ha="left",
        va="top"
    )
    
    # Subtitle with date and region context
    if subtitle:
        fig.text(
            0.05, 0.865,
            subtitle,
            fontsize=max(8, int(9.5 * font_scale)),
            fontweight="normal",
            color=theme.get("subtitle_color", "#64748b"),
            ha="left",
            va="top"
        )


def format_footer_banner(
    fig,
    data_source: str = "ERA5 Reanalysis (ECMWF)",
    projection: str = "WGS84 (EPSG:4326)",
    theme: Dict[str, Any] = None,
    font_scale: float = 1.0,
    show_projection: bool = True
):
    """
    Renders the metadata footer banner with subtle TerraFlux provenance signature.
    """
    today_str = datetime.now().strftime("%Y-%m-%d")
    theme = theme or {}
    dim_color = theme.get("dim_color", "#64748b")
    
    left_meta = f"Data Source: {data_source}  ·  High Precision Gridded Sampling"
    if show_projection:
        right_meta = f"Projection: {projection}   |   Generated by TerraFlux ({today_str})"
    else:
        right_meta = f"Generated by TerraFlux Climate Engine ({today_str})"
        
    fig.text(
        0.05, 0.025,
        left_meta,
        fontsize=max(6, int(7.5 * font_scale)),
        color=dim_color,
        ha="left",
        va="bottom"
    )
    fig.text(
        0.95, 0.025,
        right_meta,
        fontsize=max(6, int(7.5 * font_scale)),
        color=dim_color,
        ha="right",
        va="bottom"
    )
