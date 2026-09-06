from pydantic import BaseModel
from typing import Optional, List, Dict
from enum import Enum
import re


class AdminLevel(int, Enum):
    CONTINENT = -1
    COUNTRY   = 0
    PROVINCE  = 1
    DISTRICT  = 2
    CITY      = 3


class TimeMode(str, Enum):
    SINGLE = "single"    # exact date → show exact values
    PERIOD = "period"    # date range → show mean/min/max/std


class Region(BaseModel):
    name: str
    admin_level: AdminLevel
    country_code: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    bbox: Optional[List[float]] = None   # [min_lon, min_lat, max_lon, max_lat]


class TimeRange(BaseModel):
    start_date: str                      # YYYY-MM-DD
    end_date: str                        # YYYY-MM-DD
    mode: TimeMode
    boundary_year: Optional[int] = None  # which year's boundaries to use


class ClimateVariable(str, Enum):
    TEMPERATURE_MAX    = "temperature_2m_max"
    TEMPERATURE_MIN    = "temperature_2m_min"
    TEMPERATURE_MEAN   = "temperature_2m_mean"
    PRECIPITATION      = "precipitation_sum"
    WIND_SPEED         = "wind_speed_10m_max"
    WIND_GUSTS         = "wind_gusts_10m_max"
    WIND_DIRECTION     = "wind_direction_10m_dominant"
    HUMIDITY           = "relative_humidity_2m_mean"
    PRESSURE           = "pressure_msl_mean"
    CLOUD_COVER        = "cloud_cover_mean"
    SOLAR_RADIATION    = "shortwave_radiation_sum"
    SNOW_DEPTH         = "snow_depth_max"
    SNOWFALL           = "snowfall_sum"
    SOIL_MOISTURE      = "soil_moisture_0_to_7cm_mean"
    EVAPOTRANSPIRATION = "et0_fao_evapotranspiration"


class ParsedIntent(BaseModel):
    region: Region
    time_range: TimeRange
    variables: List[ClimateVariable]
    raw_query: str


# ── Exhaustive Climate Variable Alias Dictionary ──────────────────────────────
CLIMATE_VARIABLE_ALIASES: Dict[str, str] = {
    # Precipitation / Rainfall
    "precipitation_sum": "precipitation_sum",
    "precipitation": "precipitation_sum",
    "rainfall": "precipitation_sum",
    "rain": "precipitation_sum",
    "precip": "precipitation_sum",
    "total rain": "precipitation_sum",
    "total rainfall": "precipitation_sum",
    "total precipitation": "precipitation_sum",
    "monsoon rain": "precipitation_sum",
    "monsoon rainfall": "precipitation_sum",
    "pr": "precipitation_sum",
    "rain_sum": "precipitation_sum",

    # Mean Temperature
    "temperature_2m_mean": "temperature_2m_mean",
    "temperature": "temperature_2m_mean",
    "temp": "temperature_2m_mean",
    "air temperature": "temperature_2m_mean",
    "air temp": "temperature_2m_mean",
    "mean temperature": "temperature_2m_mean",
    "mean temp": "temperature_2m_mean",
    "avg temperature": "temperature_2m_mean",
    "avg temp": "temperature_2m_mean",
    "average temperature": "temperature_2m_mean",
    "average temp": "temperature_2m_mean",
    "t2m": "temperature_2m_mean",
    "t2m_mean": "temperature_2m_mean",
    "temperature_mean": "temperature_2m_mean",

    # Max Temperature
    "temperature_2m_max": "temperature_2m_max",
    "max temperature": "temperature_2m_max",
    "max temp": "temperature_2m_max",
    "maximum temperature": "temperature_2m_max",
    "maximum temp": "temperature_2m_max",
    "peak temperature": "temperature_2m_max",
    "peak heat": "temperature_2m_max",
    "heatwave": "temperature_2m_max",
    "hottest": "temperature_2m_max",
    "tmax": "temperature_2m_max",
    "t2m_max": "temperature_2m_max",
    "temperature_max": "temperature_2m_max",

    # Min Temperature
    "temperature_2m_min": "temperature_2m_min",
    "min temperature": "temperature_2m_min",
    "min temp": "temperature_2m_min",
    "minimum temperature": "temperature_2m_min",
    "minimum temp": "temperature_2m_min",
    "coldest": "temperature_2m_min",
    "cold snap": "temperature_2m_min",
    "freeze": "temperature_2m_min",
    "tmin": "temperature_2m_min",
    "t2m_min": "temperature_2m_min",
    "temperature_min": "temperature_2m_min",

    # Wind Speed & Gusts
    "wind_speed_10m_max": "wind_speed_10m_max",
    "wind": "wind_speed_10m_max",
    "wind speed": "wind_speed_10m_max",
    "windspeed": "wind_speed_10m_max",
    "surface wind": "wind_speed_10m_max",
    "breeze": "wind_speed_10m_max",
    "max wind": "wind_speed_10m_max",
    "wind_speed": "wind_speed_10m_max",

    "wind_gusts_10m_max": "wind_gusts_10m_max",
    "wind gusts": "wind_gusts_10m_max",
    "wind gust": "wind_gusts_10m_max",
    "gusts": "wind_gusts_10m_max",
    "peak gusts": "wind_gusts_10m_max",
    "wind_gusts": "wind_gusts_10m_max",

    "wind_direction_10m_dominant": "wind_direction_10m_dominant",
    "wind direction": "wind_direction_10m_dominant",
    "wind dir": "wind_direction_10m_dominant",
    "dominant wind direction": "wind_direction_10m_dominant",

    # Humidity
    "relative_humidity_2m_mean": "relative_humidity_2m_mean",
    "humidity": "relative_humidity_2m_mean",
    "relative humidity": "relative_humidity_2m_mean",
    "rh": "relative_humidity_2m_mean",
    "relative_humidity": "relative_humidity_2m_mean",
    "dampness": "relative_humidity_2m_mean",
    "air moisture": "relative_humidity_2m_mean",

    # Soil Moisture
    "soil_moisture_0_to_7cm_mean": "soil_moisture_0_to_7cm_mean",
    "soil moisture": "soil_moisture_0_to_7cm_mean",
    "soil_moisture": "soil_moisture_0_to_7cm_mean",
    "soil": "soil_moisture_0_to_7cm_mean",
    "topsoil moisture": "soil_moisture_0_to_7cm_mean",
    "topsoil": "soil_moisture_0_to_7cm_mean",
    "ground moisture": "soil_moisture_0_to_7cm_mean",
    "soil dampness": "soil_moisture_0_to_7cm_mean",
    "soil wetness": "soil_moisture_0_to_7cm_mean",
    "soil_moisture_0_to_7cm": "soil_moisture_0_to_7cm_mean",

    # Solar Radiation
    "shortwave_radiation_sum": "shortwave_radiation_sum",
    "solar": "shortwave_radiation_sum",
    "solar radiation": "shortwave_radiation_sum",
    "solar_radiation": "shortwave_radiation_sum",
    "sunlight": "shortwave_radiation_sum",
    "sun power": "shortwave_radiation_sum",
    "solar energy": "shortwave_radiation_sum",
    "radiation": "shortwave_radiation_sum",
    "insolation": "shortwave_radiation_sum",
    "surface_solar_radiation": "shortwave_radiation_sum",
    "shortwave": "shortwave_radiation_sum",
    "shortwave radiation": "shortwave_radiation_sum",

    # Snow
    "snow_depth_max": "snow_depth_max",
    "snow depth": "snow_depth_max",
    "snow_depth": "snow_depth_max",
    "snow pack": "snow_depth_max",
    "snowpack": "snow_depth_max",
    "snow level": "snow_depth_max",
    "snow": "snow_depth_max",

    "snowfall_sum": "snowfall_sum",
    "snowfall": "snowfall_sum",
    "snow amount": "snowfall_sum",
    "snow accumulation": "snowfall_sum",
    "snow total": "snowfall_sum",

    # Evapotranspiration
    "et0_fao_evapotranspiration": "et0_fao_evapotranspiration",
    "evapotranspiration": "et0_fao_evapotranspiration",
    "et0": "et0_fao_evapotranspiration",
    "et": "et0_fao_evapotranspiration",
    "potential evaporation": "et0_fao_evapotranspiration",
    "evaporation": "et0_fao_evapotranspiration",

    # Cloud Cover & Pressure
    "cloud_cover_mean": "cloud_cover_mean",
    "cloud cover": "cloud_cover_mean",
    "cloud_cover": "cloud_cover_mean",
    "clouds": "cloud_cover_mean",
    "cloudiness": "cloud_cover_mean",
    "overcast": "cloud_cover_mean",

    "pressure_msl_mean": "pressure_msl_mean",
    "pressure": "pressure_msl_mean",
    "surface pressure": "pressure_msl_mean",
    "msl": "pressure_msl_mean",
    "air pressure": "pressure_msl_mean",
    "atmospheric pressure": "pressure_msl_mean",
}


def canonicalize_climate_variable(name: Optional[str]) -> Optional[str]:
    """
    Normalizes a user-supplied climate variable name, abbreviation, or alias
    into the canonical ClimateVariable enum string value.

    Returns the canonical string if matched, or None if completely unrecognized.
    """
    if not name:
        return None

    cleaned = name.strip().lower()
    if not cleaned:
        return None

    # 1. Exact match in alias lookup
    if cleaned in CLIMATE_VARIABLE_ALIASES:
        return CLIMATE_VARIABLE_ALIASES[cleaned]

    # 2. Match with underscores converted to spaces or vice versa
    space_version = cleaned.replace("_", " ")
    if space_version in CLIMATE_VARIABLE_ALIASES:
        return CLIMATE_VARIABLE_ALIASES[space_version]

    underscore_version = re.sub(r"[\s\-]+", "_", cleaned)
    if underscore_version in CLIMATE_VARIABLE_ALIASES:
        return CLIMATE_VARIABLE_ALIASES[underscore_version]

    # 3. Check directly against ClimateVariable enum values
    valid_values = {v.value for v in ClimateVariable}
    if cleaned in valid_values:
        return cleaned

    return None