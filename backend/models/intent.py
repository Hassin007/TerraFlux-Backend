from pydantic import BaseModel
from typing import Optional, List
from enum import Enum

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
    SOIL_MOISTURE      = "soil_moisture_0_to_7cm_mean"  # fixed
    EVAPOTRANSPIRATION = "et0_fao_evapotranspiration"

class ParsedIntent(BaseModel):
    region: Region
    time_range: TimeRange
    variables: List[ClimateVariable]
    raw_query: str