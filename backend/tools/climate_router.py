"""
backend/tools/climate_router.py

Central Intelligent Climate Router for TerraFlux.
Dispatches climate requests automatically between Google Earth Engine (GEE) and Open-Meteo
based on date range, variable compatibility, and engine health.

Routing Rules:
  1. Time span >= 15 years AND GEE initialized AND all variables in GEE Common Set:
     --> Route to Google Earth Engine (fast server-side reduction, zero rate limits).
  2. Time span >= 15 years AND variable NOT in GEE Common Set:
     --> Raise ValueError with clear user guidance (unsupported multi-decadal variable).
  3. Time span < 15 years:
     --> Route to Open-Meteo Historical Archive API (FlatBuffers / cached).
  4. Automatic Fallback:
     --> If GEE encounters an unexpected network/runtime exception, transparently fall back
         to Open-Meteo for resilient continuity.
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
import pandas as pd

try:
    from config import settings
except ImportError:
    from backend.config import settings

try:
    from tools.openmeteo_client import get_openmeteo_client, clamp_historical_date, VARIABLE_UNITS
except ImportError:
    from backend.tools.openmeteo_client import get_openmeteo_client, clamp_historical_date, VARIABLE_UNITS

try:
    from tools.gee_climate import get_gee_client, GEE_SUPPORTED_VARIABLES
except ImportError:
    from backend.tools.gee_climate import get_gee_client, GEE_SUPPORTED_VARIABLES

logger = logging.getLogger("tools.climate_router")

ROUTING_THRESHOLD_YEARS = getattr(settings, "GEE_ROUTING_THRESHOLD_YEARS", 15)

# Standard whitelist of variables that support multi-decadal GEE processing
COMMON_GEE_VARIABLES = {
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "relative_humidity_2m_mean",
    "snow_depth_max",
    "soil_moisture_0_to_7cm_mean",
}


def compute_years_span(start_date: str, end_date: str) -> float:
    """Calculates the time span in years between two YYYY-MM-DD dates."""
    try:
        d1 = pd.to_datetime(start_date)
        d2 = pd.to_datetime(end_date)
        days = abs((d2 - d1).days) + 1
        return days / 365.25
    except Exception:
        return 1.0


def get_routing_decision(
    start_date: str,
    end_date: str,
    variables: List[str]
) -> Dict[str, Any]:
    """
    Evaluates query parameters to determine the target engine.
    GEE is the primary engine for the 8 common climate variables.
    Open-Meteo serves as the backup (clamped to 15 years max if GEE is offline).
    """
    start_date, end_date = clamp_historical_date(start_date, end_date)
    years_span = compute_years_span(start_date, end_date)
    vars_list = list(variables or ["temperature_2m_mean"])

    gee_client = get_gee_client()
    unsupported_vars = [v for v in vars_list if v not in COMMON_GEE_VARIABLES]

    if gee_client.is_available() and not unsupported_vars:
        return {
            "engine": "gee",
            "years_span": round(years_span, 1),
            "reason": f"Primary Earth Engine route selected ({years_span:.1f} yrs)."
        }

    if unsupported_vars and years_span >= ROUTING_THRESHOLD_YEARS:
        return {
            "engine": "unsupported",
            "years_span": round(years_span, 1),
            "unsupported_variables": unsupported_vars,
            "reason": (
                f"Variable(s) {unsupported_vars} support a maximum time range of 15 years on Open-Meteo. "
                f"For multi-decadal analysis (>= 15 years), please select from the 8 primary GEE variables: "
                f"Temperature (Mean/Max/Min), Precipitation, Wind Speed, Relative Humidity, Snow Depth, or Soil Moisture."
            ),
        }

    if years_span >= ROUTING_THRESHOLD_YEARS:
        return {
            "engine": "openmeteo",
            "years_span": round(years_span, 1),
            "clamped_years": 15.0,
            "reason": f"GEE engine is offline. Falling back to Open-Meteo (showing most recent 15 years)."
        }

    return {
        "engine": "openmeteo",
        "years_span": round(years_span, 1),
        "reason": f"Standard query ({years_span:.1f} yrs) routed to Open-Meteo backup."
    }


def route_historical_series(
    latitude: float,
    longitude: float,
    variables: Optional[List[str]] = None,
    start_date: str = "1980-01-01",
    end_date: str = "2026-12-31",
) -> Dict[str, Any]:
    """
    Intelligently routes a daily historical series request to GEE (primary) or Open-Meteo (backup).
    """
    if variables is None:
        variables = ["temperature_2m_mean"]

    start_date, end_date = clamp_historical_date(start_date, end_date)
    years_span = compute_years_span(start_date, end_date)

    gee_client = get_gee_client()
    unsupported = [v for v in variables if v not in COMMON_GEE_VARIABLES]

    # 1. Primary GEE Route
    if gee_client.is_available() and not unsupported:
        try:
            logger.info(
                f"[climate_router] Primary GEE dispatch for ({latitude:.4f}, {longitude:.4f}) [{start_date} to {end_date}]."
            )
            result = gee_client.fetch_timeseries(
                latitude=latitude,
                longitude=longitude,
                variables=variables,
                start_date=start_date,
                end_date=end_date,
            )
            if result and result.get("daily", {}).get("time"):
                return result
        except Exception as e:
            logger.warning(f"[climate_router] GEE fetch_timeseries failed, falling back to Open-Meteo: {e}")

    # 2. Open-Meteo Backup Route with 15-year clamping if needed
    effective_start_date = start_date
    fallback_notice = None

    if years_span > 15.0:
        try:
            end_dt = pd.to_datetime(end_date)
            clamped_start_dt = max(pd.to_datetime(start_date), end_dt - pd.DateOffset(years=15))
            effective_start_date = clamped_start_dt.strftime("%Y-%m-%d")
            fallback_notice = "Google Earth Engine is currently unavailable. Displaying the most recent 15 years of historical data from Open-Meteo."
        except Exception:
            effective_start_date = start_date

    logger.info(
        f"[climate_router] Open-Meteo backup dispatch for ({latitude:.4f}, {longitude:.4f}) [{effective_start_date} to {end_date}]."
    )
    res = get_openmeteo_client().fetch_historical_series(
        latitude=latitude,
        longitude=longitude,
        variables=variables,
        start_date=effective_start_date,
        end_date=end_date,
    )
    if fallback_notice and isinstance(res, dict):
        res["notice"] = fallback_notice
    return res


def _normalize_gee_spatial_response(gee_result: Dict[str, Any], variables: List[str]) -> Dict[str, Any]:
    """
    Normalizes GEE flat spatial grid response to also include Open-Meteo nested
    structures ('aggregated' and 'point_results') for 100% backward compatibility
    with all downstream consumers (agent tools, map renderers, API routes).
    """
    primary_var = gee_result.get("variable") or (variables[0] if variables else "temperature_2m_mean")
    stats = gee_result.get("stats", {})
    unit_str = VARIABLE_UNITS.get(primary_var, "°C")

    # Build aggregated dictionary expected by get_climate_stats and other tools
    existing_agg = gee_result.get("aggregated", {})
    aggregated = dict(existing_agg)

    for var in variables:
        if var not in aggregated:
            u_str = VARIABLE_UNITS.get(var, "°C")
            if var == primary_var:
                aggregated[var] = {
                    "mean": stats.get("mean"),
                    "min": stats.get("min"),
                    "max": stats.get("max"),
                    "std": stats.get("std"),
                    "unit": u_str,
                }
            else:
                aggregated[var] = {
                    "mean": stats.get("mean"),
                    "min": stats.get("min"),
                    "max": stats.get("max"),
                    "std": stats.get("std"),
                    "unit": u_str,
                }

    # Build point_results format expected by Open-Meteo consumers
    point_results = []
    for pt in gee_result.get("points", []):
        pt_values = pt.get("values")
        if not pt_values:
            pt_values = {primary_var: pt.get("value")}
        point_results.append({
            "lat": pt.get("lat"),
            "lon": pt.get("lon"),
            "elevation": pt.get("elevation_m", 0),
            "location": {
                "name": pt.get("place_name", ""),
                "display_name": pt.get("place_name", ""),
            },
            "values": pt_values,
        })

    # Combine all fields into unified response adhering to both contracts
    normalized = dict(gee_result)
    normalized["aggregated"] = aggregated
    normalized["point_results"] = point_results
    return normalized


def route_spatial_grid(
    boundary_geojson: dict,
    variables: List[str],
    start_date: str,
    end_date: str,
    grid_size: int = 8,
    region_id: str = "unknown",
    aggregation_mode: str = "mean",
) -> Dict[str, Any]:
    """
    Intelligently routes a spatial grid / regional boundary sampling query to GEE (primary) or Open-Meteo (backup).
    If GEE is unavailable and query > 15 years, clamps to 15 years on Open-Meteo with an informative notice.
    """
    if not variables:
        variables = ["temperature_2m_mean"]

    start_date, end_date = clamp_historical_date(start_date, end_date)
    years_span = compute_years_span(start_date, end_date)
    primary_var = variables[0]

    gee_client = get_gee_client()

    # 1. Primary Route: GEE
    if gee_client.is_available() and primary_var in COMMON_GEE_VARIABLES:
        try:
            logger.info(
                f"[climate_router] Primary GEE spatial grid query for '{region_id}' ({primary_var}, {start_date} to {end_date}, mode: {aggregation_mode})."
            )
            result = gee_client.fetch_spatial_grid_stats(
                boundary_geojson=boundary_geojson,
                variables=variables,
                start_date=start_date,
                end_date=end_date,
                grid_size=grid_size,
                region_id=region_id,
                aggregation_mode=aggregation_mode,
            )
            if result and result.get("status") == "ok":
                return _normalize_gee_spatial_response(result, variables)
        except Exception as e:
            logger.warning(f"[climate_router] GEE fetch_spatial_grid_stats failed, falling back to Open-Meteo: {e}")

    # 2. Backup Route: Open-Meteo with 15-year clamping if needed
    try:
        from tools.climate_tool import sample_climate_grid
    except ImportError:
        from backend.tools.climate_tool import sample_climate_grid

    effective_start_date = start_date
    fallback_notice = None

    if years_span > 15.0:
        try:
            end_dt = pd.to_datetime(end_date)
            clamped_start_dt = max(pd.to_datetime(start_date), end_dt - pd.DateOffset(years=15))
            effective_start_date = clamped_start_dt.strftime("%Y-%m-%d")
            fallback_notice = "Google Earth Engine is currently unavailable. Displaying the most recent 15 years of historical data from Open-Meteo."
        except Exception:
            effective_start_date = start_date

    res = sample_climate_grid(
        boundary_geojson=boundary_geojson,
        variables=variables,
        start_date=effective_start_date,
        end_date=end_date,
        grid_size=grid_size,
        region_id=region_id,
        aggregation_mode=aggregation_mode,
    )
    if fallback_notice and isinstance(res, dict):
        existing_notice = res.get("notice")
        res["notice"] = f"{fallback_notice} {existing_notice}" if existing_notice else fallback_notice
    return res
