"""
Interactive Map Rendering Tool for the TerraFlux Agent.

Dispatches interactive WebGIS MapLibre rendering commands with full parameter
validation (location, variable, aggregation mode reducer, date range, rainfall scaling),
boundary polygon resolution, centroid calculation, and bounding box computation.
"""

import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from backend.models.agent import RegionNotFoundError, RegionResolution
from backend.models.intent import ClimateVariable
from backend.tools.agent_tools.resolve_region import resolve_region
from backend.tools.boundary_tool import get_centroid, _extract_coords

logger = logging.getLogger("agent.render_interactive_map")

# Supported Aggregation Modes
ALLOWED_AGGREGATION_MODES = {"mean", "max", "min"}

# Supported Rainfall Scale Modes
ALLOWED_RAINFALL_SCALE_MODES = {"standard", "auto", "custom"}


def _compute_bbox(geojson: dict) -> Optional[List[float]]:
    """Computes [min_lon, min_lat, max_lon, max_lat] from a GeoJSON feature collection."""
    coords: List[List[float]] = []
    for f in geojson.get("features", []):
        _extract_coords(f.get("geometry", {}), coords)
    if not coords:
        return None

    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return [float(min(lons)), float(min(lats)), float(max(lons)), float(max(lats))]


def _extract_osm_meta(geojson: dict) -> Dict[str, Any]:
    """Extracts osm_id and osm_type if present in GeoJSON feature properties."""
    meta: Dict[str, Any] = {"osm_id": None, "osm_type": None}
    features = geojson.get("features", [])
    if features:
        props = features[0].get("properties", {}) or {}
        meta["osm_id"] = props.get("osm_id") or props.get("id")
        meta["osm_type"] = props.get("osm_type") or props.get("type")
    return meta


def render_interactive_map(
    region_name: str,
    variable: str,
    aggregation_mode: str,
    start_date: str,
    end_date: str,
    rainfall_scale_mode: str = "standard",
    rainfall_custom_min: float = 0.0,
    rainfall_custom_max: float = 800.0,
    country_code: str = "WLD",
    admin_level: int = 1,
) -> Dict[str, Any]:
    """
    Renders and switches the interactive WebGIS 3D map viewport to a target region
    with selected climate variable, statistical reducer, and date range.

    Args:
        region_name: The geographic location or administrative region (e.g. "Karachi", "Sindh", "France").
        variable: The climate variable to display (e.g. "temperature_2m_mean", "precipitation_sum", "wind_speed_10m_max").
        aggregation_mode: Statistical reducer ('mean', 'max', or 'min').
            - 'mean': Temporal average (default).
            - 'max': Peak extreme values (e.g. heatwaves, max wind).
            - 'min': Lowest extreme values (e.g. freezes, cold snaps).
        start_date: Start date formatted as YYYY-MM-DD (e.g. "2021-01-01").
        end_date: End date formatted as YYYY-MM-DD (e.g. "2025-12-31").
        rainfall_scale_mode: Scaling mode for rainfall ('standard', 'auto', 'custom').
        rainfall_custom_min: Custom minimum scale value in mm if rainfall_scale_mode is 'custom'.
        rainfall_custom_max: Custom maximum scale value in mm if rainfall_scale_mode is 'custom'.
        country_code: 3-letter ISO country code if known (default "WLD").
        admin_level: Administrative boundary level (0: Country, 1: State/Province, 2: District, 3: Local).

    Returns:
        Structured client action payload consumed by the frontend WebGIS map engine.
    """
    logger.info(
        f"render_interactive_map called: region='{region_name}', var='{variable}', "
        f"reducer='{aggregation_mode}', dates='{start_date}' to '{end_date}'"
    )

    # 1. Variable Validation
    valid_variables = {v.value for v in ClimateVariable}
    if variable not in valid_variables:
        return {
            "status": "error",
            "error_type": "invalid_variable",
            "message": f"'{variable}' is not a supported climate variable.",
            "supported_variables": sorted(list(valid_variables)),
        }

    # 2. Aggregation Mode Validation
    if aggregation_mode not in ALLOWED_AGGREGATION_MODES:
        aggregation_mode = "mean"

    # 3. Date Range Validation (YYYY-MM-DD)
    date_regex = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    if not date_regex.match(start_date) or not date_regex.match(end_date):
        return {
            "status": "error",
            "error_type": "invalid_date_format",
            "message": "Dates must be formatted as YYYY-MM-DD (e.g. '2024-01-01').",
        }

    try:
        dt_start = datetime.strptime(start_date, "%Y-%m-%d")
        dt_end = datetime.strptime(end_date, "%Y-%m-%d")
        if dt_start > dt_end:
            # Auto-swap inverted dates
            start_date, end_date = end_date, start_date
    except Exception as e:
        return {
            "status": "error",
            "error_type": "invalid_date_range",
            "message": f"Invalid date range values: {e}",
        }

    # 4. Rainfall Scale Validation
    if rainfall_scale_mode not in ALLOWED_RAINFALL_SCALE_MODES:
        rainfall_scale_mode = "standard"

    # 5. Boundary & Coordinate Resolution
    try:
        region_res: RegionResolution = resolve_region(
            region_name=region_name,
            country_code=country_code,
            admin_level=admin_level,
        )
    except RegionNotFoundError:
        logger.warning(f"render_interactive_map: RegionNotFoundError for '{region_name}'")
        return {
            "status": "error",
            "error_type": "region_not_found",
            "region_name": region_name,
            "message": f"Could not find geographic boundaries for '{region_name}'.",
        }
    except Exception as e:
        logger.error(f"render_interactive_map: Error resolving region '{region_name}': {e}")
        return {
            "status": "error",
            "error_type": "resolution_error",
            "region_name": region_name,
            "message": f"Error resolving boundary for '{region_name}': {e}",
        }

    # 6. Extract Centroid & Bbox
    lat, lon = get_centroid(region_res.geojson)
    bbox = _compute_bbox(region_res.geojson)
    osm_meta = _extract_osm_meta(region_res.geojson)

    # 7. Construct Structured Client Action Payload
    return {
        "status": "ok",
        "action": "render_interactive_map",
        "region_name": region_res.region_name,
        "country_code": region_res.country_code or country_code,
        "admin_level": region_res.admin_level,
        "variable": variable,
        "aggregation_mode": aggregation_mode,
        "start_date": start_date,
        "end_date": end_date,
        "rainfall_scale_mode": rainfall_scale_mode,
        "rainfall_custom_min": float(rainfall_custom_min),
        "rainfall_custom_max": float(rainfall_custom_max),
        "bbox": bbox,
        "lat": float(lat),
        "lon": float(lon),
        "osm_id": osm_meta.get("osm_id"),
        "osm_type": osm_meta.get("osm_type"),
        "display_name": region_res.region_name,
    }
