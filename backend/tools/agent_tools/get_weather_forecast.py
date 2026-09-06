"""
Weather Forecast & Prediction Tool for TerraFlux Agent.
Fetches high-resolution current weather, 7-day daily outlook, and 24-hour hourly predictions
from Open-Meteo for any resolved geographic region.
"""

import logging
from typing import Any, Dict, Optional

from backend.models.agent import RegionNotFoundError, RegionResolution
from backend.tools.agent_tools.resolve_region import resolve_region
from backend.tools.boundary_tool import get_centroid
from backend.tools.openmeteo_client import get_openmeteo_client

logger = logging.getLogger("agent.get_weather_forecast")


def get_weather_forecast(
    region_name: str,
    forecast_days: int = 7,
    country_code: str = "WLD",
    admin_level: int = 1,
) -> Dict[str, Any]:
    """
    Retrieves high-resolution live weather and 7-day forward-looking weather forecast
    (daily temperatures, precipitation chances, wind, humidity, UV index, and extreme alerts)
    for a specified region using the Open-Meteo Forecast model ensemble.

    Args:
        region_name: Name of the target location (e.g. "Karachi", "Paris", "Gilgit").
        forecast_days: Number of forecast days to project (1 to 14 days, default 7).
        country_code: 3-letter ISO country code if known (default "WLD").
        admin_level: Admin level for boundary resolution (default 1).

    Returns:
        Structured dictionary containing action="weather_forecast", current weather,
        7-day daily projection list, hourly timeline, and extreme weather alerts.
    """
    logger.info(f"get_weather_forecast invoked for region='{region_name}', days={forecast_days}")

    days = min(14, max(1, int(forecast_days)))

    # Step 1: Resolve region boundary and centroid coordinates
    try:
        region_res: RegionResolution = resolve_region(
            region_name=region_name,
            country_code=country_code,
            admin_level=admin_level,
        )
    except RegionNotFoundError:
        logger.warning(f"get_weather_forecast: RegionNotFoundError for '{region_name}'")
        return {
            "status": "error",
            "error_type": "region_not_found",
            "region_name": region_name,
            "message": f"Could not find geographic location for '{region_name}'.",
        }
    except Exception as e:
        logger.error(f"get_weather_forecast: Boundary resolution failed for '{region_name}': {e}")
        return {
            "status": "error",
            "error_type": "resolution_error",
            "region_name": region_name,
            "message": f"Error resolving coordinates for '{region_name}': {e}",
        }

    lat, lon = get_centroid(region_res.geojson)

    # Step 2: Fetch forecast from Open-Meteo
    client = get_openmeteo_client()
    try:
        forecast_data = client.fetch_weather_forecast(
            latitude=float(lat),
            longitude=float(lon),
            forecast_days=days,
        )
    except Exception as e:
        logger.error(f"get_weather_forecast: API fetch failed for ({lat}, {lon}): {e}")
        return {
            "status": "error",
            "error_type": "forecast_fetch_error",
            "region_name": region_res.region_name,
            "message": f"Weather forecast service temporarily unavailable: {e}",
        }

    if not forecast_data or not forecast_data.get("daily"):
        return {
            "status": "error",
            "error_type": "empty_forecast_data",
            "region_name": region_res.region_name,
            "message": "No forecast data returned for this location.",
        }

    cur = forecast_data.get("current", {})
    daily_items = forecast_data.get("daily", [])
    alerts = forecast_data.get("alerts", [])

    # Step 3: Build concise natural language summary for model context
    today_daily = daily_items[0] if daily_items else {}
    summary_lines = [
        f"Location: {region_res.region_name} ({lat:.2f}°N, {lon:.2f}°E)",
        f"Current: {cur.get('temperature_2m')}°C ({cur.get('weather_label')}), Feels like {cur.get('apparent_temperature')}°C, Humidity: {cur.get('relative_humidity_2m')}%, Wind: {cur.get('wind_speed_10m')} km/h",
        f"Today's Range: High {today_daily.get('temperature_2m_max')}°C / Low {today_daily.get('temperature_2m_min')}°C, Rain Chance: {today_daily.get('precipitation_probability_max')}% ({today_daily.get('precipitation_sum')} mm)",
    ]
    if alerts:
        summary_lines.append(f"Active Alerts: {', '.join(a['title'] + ' (' + a['description'] + ')' for a in alerts)}")

    return {
        "status": "ok",
        "action": "weather_forecast",
        "region_name": region_res.region_name,
        "country_code": region_res.country_code,
        "admin_level": region_res.admin_level,
        "lat": float(lat),
        "lon": float(lon),
        "elevation": forecast_data.get("elevation", 0),
        "timezone": forecast_data.get("timezone", "UTC"),
        "forecast_days": days,
        "current": cur,
        "daily": daily_items,
        "hourly": forecast_data.get("hourly", []),
        "alerts": alerts,
        "summary": " | ".join(summary_lines),
    }
