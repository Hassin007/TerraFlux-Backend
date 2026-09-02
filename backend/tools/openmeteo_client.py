"""
High-performance Open-Meteo client utilizing Google FlatBuffers binary protocol,
SQLite persistent disk caching, and automatic exponential backoff retry.
Provides zero-copy deserialization to NumPy arrays and Pandas DataFrames.
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import openmeteo_requests
import requests_cache
from retry_requests import retry

from datetime import datetime, timezone, timedelta

try:
    from config import settings
except ImportError:
    from backend.config import settings

logger = logging.getLogger(__name__)

CACHE_DIR = Path(getattr(settings, "CACHE_DIR", "data/cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DB_PATH = str(CACHE_DIR / "openmeteo_flatbuffers_cache")

def clamp_historical_date(start_date: str, end_date: str) -> Tuple[str, str]:
    """
    Clamps requested date strings to the valid ERA5 Open-Meteo Historical Archive range [1940-01-01, today - 2 days].
    Prevents HTTP 400 Bad Request errors when end_dates extend into future or exceed archive bounds.
    """
    max_archive_date = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d")
    min_archive_date = "1940-01-01"

    s = start_date if start_date else "1980-01-01"
    e = end_date if end_date else max_archive_date

    # Clamp end date to latest available archive date
    if e > max_archive_date:
        e = max_archive_date
    if e < min_archive_date:
        e = min_archive_date

    # Clamp start date
    if s > e:
        s = e
    if s < min_archive_date:
        s = min_archive_date

    return s, e

# Standard unit lookup for ERA5/Open-Meteo variables
VARIABLE_UNITS: Dict[str, str] = {
    "temperature_2m_mean": "°C",
    "temperature_2m_max": "°C",
    "temperature_2m_min": "°C",
    "apparent_temperature_mean": "°C",
    "precipitation_sum": "mm",
    "rain_sum": "mm",
    "snowfall_sum": "cm",
    "snow_depth_max": "m",
    "wind_speed_10m_max": "km/h",
    "wind_gusts_10m_max": "km/h",
    "wind_direction_10m_dominant": "°",
    "shortwave_radiation_sum": "MJ/m²",
    "et0_fao_evapotranspiration": "mm",
    "relative_humidity_2m_mean": "%",
    "relative_humidity_2m_max": "%",
    "relative_humidity_2m_min": "%",
    "pressure_msl_mean": "hPa",
    "surface_pressure_mean": "hPa",
    "cloud_cover_mean": "%",
    "soil_moisture_0_to_7cm_mean": "m³/m³",
    "soil_temperature_0_to_7cm_mean": "°C",
}

CUMULATIVE_SUM_VARIABLES = {
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
}


class OpenMeteoFlatBuffersClient:
    """Singleton Open-Meteo client configured with FlatBuffers, CachedSession, and retry."""

    _instance: Optional["OpenMeteoFlatBuffersClient"] = None

    def __init__(self):
        # 30-day cache expiration; past historical data is effectively immutable
        self.cache_session = requests_cache.CachedSession(
            CACHE_DB_PATH,
            expire_after=86400 * 30,
            allowable_codes=[200],
        )
        self.cache_session.headers.update({
            "User-Agent": "TerraFlux/2.0 (Climate Research Platform)"
        })
        self.retry_session = retry(
            self.cache_session,
            retries=5,
            backoff_factor=1.2,
            status_to_retry=(429, 500, 502, 503, 504),
        )
        self.client = openmeteo_requests.Client(session=self.retry_session)
        self.archive_url = "https://archive-api.open-meteo.com/v1/archive"

    @classmethod
    def get_instance(cls) -> "OpenMeteoFlatBuffersClient":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def fetch_historical_series(
        self,
        latitude: float,
        longitude: float,
        variables: List[str],
        start_date: str = "1980-01-01",
        end_date: str = "2026-12-31",
    ) -> Dict[str, Any]:
        """
        Fetches historical daily climate data for a single coordinate using FlatBuffers.
        Returns a dictionary compatible with TerraFlux figure builders.
        """
        if not variables:
            variables = ["temperature_2m_mean"]

        start_date, end_date = clamp_historical_date(start_date, end_date)

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "daily": variables,
            "timezone": "auto",
        }

        try:
            responses = self.client.weather_api(self.archive_url, params=params)
            if not responses:
                return {"daily": {}, "units": {}}

            res = responses[0]
            daily = res.Daily()

            # Construct ISO date string series from FlatBuffers metadata
            time_start = daily.Time()
            time_end = daily.TimeEnd()
            interval = daily.Interval()
            dates = pd.date_range(
                start=pd.to_datetime(time_start, unit="s", utc=True),
                end=pd.to_datetime(time_end, unit="s", utc=True),
                freq=pd.Timedelta(seconds=interval),
                inclusive="left",
            )

            daily_dict: Dict[str, List[Any]] = {
                "time": dates.strftime("%Y-%m-%d").tolist()
            }

            units_dict: Dict[str, str] = {"time": "iso8601"}

            for i, var_name in enumerate(variables):
                var_obj = daily.Variables(i)
                arr = var_obj.ValuesAsNumpy()
                # Zero-copy float conversion with NaN handling
                daily_dict[var_name] = [
                    None if np.isnan(v) else round(float(v), 3) for v in arr
                ]
                units_dict[var_name] = VARIABLE_UNITS.get(var_name, "")

            return {
                "latitude": latitude,
                "longitude": longitude,
                "elevation": res.Elevation(),
                "start_date": start_date,
                "end_date": end_date,
                "daily": daily_dict,
                "units": units_dict,
            }

        except Exception as e:
            logger.error(f"[openmeteo_client] FlatBuffers fetch error for ({latitude}, {longitude}): {e}")
            return {"daily": {}, "units": {}}

    def fetch_spatial_grid(
        self,
        points: List[Tuple[float, float]],
        variables: List[str],
        start_date: str,
        end_date: str,
        chunk_size: int = 8,
        aggregation_mode: str = "mean",
    ) -> List[Dict[str, Any]]:
        """
        Fetches climate data for multiple spatial grid points in safe, FlatBuffers-serialized chunks.
        Performs on-demand targeted reduction (mean, max, min) for state variables.
        """
        if not points:
            return []
        if not variables:
            variables = ["temperature_2m_mean"]

        start_date, end_date = clamp_historical_date(start_date, end_date)

        # Calculate time span to optimize chunk size
        try:
            d1 = pd.to_datetime(start_date)
            d2 = pd.to_datetime(end_date)
            days_span = abs((d2 - d1).days) + 1
        except Exception:
            days_span = 30

        if days_span > 1000:
            effective_chunk_size = min(chunk_size, 4)
            pacer_delay = 0.4
        elif days_span > 365:
            effective_chunk_size = min(chunk_size, 6)
            pacer_delay = 0.3
        else:
            effective_chunk_size = chunk_size
            pacer_delay = 0.1

        all_results: List[Dict[str, Any]] = []

        for i in range(0, len(points), effective_chunk_size):
            chunk = points[i : i + effective_chunk_size]
            lats = [pt[0] for pt in chunk]
            lons = [pt[1] for pt in chunk]

            params = {
                "latitude": lats,
                "longitude": lons,
                "start_date": start_date,
                "end_date": end_date,
                "daily": variables,
                "timezone": "auto",
            }

            try:
                responses = self.client.weather_api(self.archive_url, params=params)
                for j, res in enumerate(responses):
                    req_lat, req_lon = chunk[j] if j < len(chunk) else (res.Latitude(), res.Longitude())
                    daily = res.Daily()
                    
                    point_values: Dict[str, Any] = {}
                    for v_idx, var_name in enumerate(variables):
                        var_obj = daily.Variables(v_idx)
                        if var_obj is None:
                            point_values[var_name] = None
                            continue
                        arr = var_obj.ValuesAsNumpy()
                        valid_vals = arr[~np.isnan(arr)]
                        if len(valid_vals) == 0:
                            point_values[var_name] = None
                        elif var_name in CUMULATIVE_SUM_VARIABLES:
                            point_values[var_name] = round(float(np.sum(valid_vals)), 3)
                        elif aggregation_mode == "max":
                            point_values[var_name] = round(float(np.max(valid_vals)), 3)
                        elif aggregation_mode == "min":
                            point_values[var_name] = round(float(np.min(valid_vals)), 3)
                        else:
                            point_values[var_name] = round(float(np.mean(valid_vals)), 3)

                    all_results.append({
                        "lat": req_lat,
                        "lon": req_lon,
                        "elevation": res.Elevation(),
                        "values": point_values,
                    })

            except Exception as e:
                logger.warning(f"[openmeteo_client] FlatBuffers batch chunk {i//effective_chunk_size + 1} warning: {e}")

            if i + effective_chunk_size < len(points):
                time.sleep(pacer_delay)  # Polite pacer between chunk calls

        return all_results


# Module-level convenience functions
_client = None

def get_openmeteo_client() -> OpenMeteoFlatBuffersClient:
    global _client
    if _client is None:
        _client = OpenMeteoFlatBuffersClient.get_instance()
    return _client
