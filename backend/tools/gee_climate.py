"""
backend/tools/gee_climate.py

Google Earth Engine (GEE) Climate Engine for TerraFlux.
Provides high-performance, rate-limit-free access to ECMWF/ERA5_LAND/DAILY_AGGR
at native 0.1° (~9km) resolution for multi-decadal historical climate analysis.

Features:
  - Robust singleton client with persistent disk caching.
  - Full-polygon raster zonal reduction statistics (mean, min, max, std, p10, p90).
  - Fast point and boundary-polygon daily time series extraction (1950 - present).
  - High-precision sampling points generation with offline reverse-geocoded place names.
  - Normalized meteorological units matching Open-Meteo & TerraFlux schemas (°C, mm, km/h, m, %, m³/m³).
  - Dynamic Map tile generation for MapLibre / Folium raster layers.
"""

from __future__ import annotations

import json
import os
import time
import math
import logging
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Any, List, Optional, Tuple

from datetime import date, datetime, timedelta
from shapely.geometry import shape, mapping
import numpy as np
import pandas as pd
import diskcache

try:
    import ee
    _EE_IMPORT_OK = True
except ImportError:
    ee = None
    _EE_IMPORT_OK = False

try:
    from config import settings
except ImportError:
    from backend.config import settings

try:
    from tools.openmeteo_client import clamp_historical_date, VARIABLE_UNITS
except ImportError:
    from backend.tools.openmeteo_client import clamp_historical_date, VARIABLE_UNITS

try:
    from tools.climate_tool import (
        _extract_polygon,
        _generate_smart_grid_points,
        reverse_geocode_points_batch,
    )
except ImportError:
    from backend.tools.climate_tool import (
        _extract_polygon,
        _generate_smart_grid_points,
        reverse_geocode_points_batch,
    )

try:
    from tools.timeline_cache import (
        timeline_cache,
        DateInterval,
        compute_missing_intervals,
        slice_daily_records,
        merge_daily_records,
    )
except ImportError:
    from backend.tools.timeline_cache import (
        timeline_cache,
        DateInterval,
        compute_missing_intervals,
        slice_daily_records,
        merge_daily_records,
    )

logger = logging.getLogger("tools.gee_climate")

# Dataset & Cache constants
ERA5_DAILY_COLLECTION = getattr(settings, "GEE_ERA5_DAILY_COLLECTION", "ECMWF/ERA5_LAND/DAILY_AGGR")
ERA5_MONTHLY_COLLECTION = getattr(settings, "GEE_ERA5_MONTHLY_COLLECTION", "ECMWF/ERA5_LAND/MONTHLY_AGGR")
DATASET = getattr(settings, "GEE_ERA5_COLLECTION", ERA5_DAILY_COLLECTION)
GEE_CACHE_DIR = Path(getattr(settings, "GEE_CACHE_DIR", settings.CACHE_DIR / "gee"))
GEE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_cache = diskcache.Cache(str(GEE_CACHE_DIR))


# Exact 1:1 color palettes synchronized with frontend SCIENTIFIC_COLORMAPS
_PALETTE_TEMPERATURE = [
    "312e81", "3b82f6", "06b6d4", "10b981", "84cc16",
    "eab308", "f97316", "ef4444", "b91c1c", "6b0000",
]

_PALETTE_PRECIPITATION = [
    "f7fbff", "c6dbef", "6baed6", "3182bd", "08519c",
    "238b45", "e6550d", "a50f15", "542788", "3f007d",
]

_PALETTE_WIND = [
    "f0fdfa", "a7f3d0", "38bdf8", "3b82f6", "facc15",
    "fb923c", "f97316", "ef4444", "a855f7", "581c87",
]

_PALETTE_HUMIDITY = [
    "d97706", "f59e0b", "fde047", "a3e635", "34d399",
    "22d3ee", "38bdf8", "2563eb", "1e40af",
]

_PALETTE_SOIL_MOISTURE = [
    "fef3c7", "fde68a", "f59e0b", "d97706", "b45309",
    "92400e", "78350f", "451a03",
]

_PALETTE_SNOW = [
    "f8fafc", "e2e8f0", "bae6fd", "7dd3fc", "38bdf8",
    "0284c7", "1d4ed8", "1e3a8a",
]

_PALETTE_SOLAR = [
    "fef9c3", "fef08a", "fde047", "facc15", "fb923c",
    "f97316", "ef4444", "b91c1c", "7f1d1d",
]


# ---------------------------------------------------------------------------
# 1. Auth / Initialization
# ---------------------------------------------------------------------------

_is_initialized = False

def init_earth_engine() -> bool:
    """
    Initializes Google Earth Engine with service account credentials if configured,
    or falls back to application default credentials.
    """
    global _is_initialized
    if not _EE_IMPORT_OK:
        logger.warning("[gee_climate] earthengine-api is not installed. Skipping GEE init.")
        return False

    if _is_initialized:
        return True

    key_path = getattr(settings, "GEE_SERVICE_ACCOUNT_KEY_PATH", "") or os.getenv("GEE_SERVICE_ACCOUNT_KEY_PATH", "")
    key_json = getattr(settings, "GEE_SERVICE_ACCOUNT_KEY_JSON", "") or os.getenv("GEE_SERVICE_ACCOUNT_KEY_JSON", "")
    email = getattr(settings, "GEE_SERVICE_ACCOUNT_EMAIL", "") or os.getenv("GEE_SERVICE_ACCOUNT_EMAIL", "")
    project = getattr(settings, "GEE_PROJECT_ID", "") or os.getenv("GEE_PROJECT_ID", "")

    if key_path and not os.path.isabs(key_path):
        base_dir = getattr(settings, "BASE_DIR", ".")
        key_path = str((Path(base_dir) / key_path).resolve())

    # 1. Try raw JSON credentials string if provided
    if key_json and email:
        try:
            credentials = ee.ServiceAccountCredentials(email, key_data=key_json)
            try:
                if project:
                    ee.Initialize(credentials, project=project)
                else:
                    ee.Initialize(credentials)
            except Exception:
                ee.Initialize(credentials)
            _is_initialized = True
            logger.info(f"[gee_climate] Google Earth Engine initialized with service account raw JSON credentials for '{email}'.")
            return True
        except Exception as e:
            logger.warning(f"[gee_climate] Raw JSON service account GEE initialization failed: {e}")

    # 2. Try file path credentials if file exists
    if key_path and email and os.path.exists(key_path):
        try:
            credentials = ee.ServiceAccountCredentials(email, key_path)
            # Try initializing with project first, then fallback to without project
            try:
                if project:
                    ee.Initialize(credentials, project=project)
                else:
                    ee.Initialize(credentials)
            except Exception:
                ee.Initialize(credentials)
            _is_initialized = True
            logger.info(f"[gee_climate] Google Earth Engine initialized with service account '{email}'.")
            return True
        except Exception as e:
            logger.warning(f"[gee_climate] Service account GEE initialization failed: {e}")

    # Fallback to default auth if credentials file is omitted
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        _is_initialized = True
        logger.info("[gee_climate] Google Earth Engine initialized with default credentials.")
        return True
    except Exception as e:
        logger.warning(f"[gee_climate] GEE initialization skipped/failed: {e}")
        return False


# ---------------------------------------------------------------------------
# 2. Variable Configuration & Band Transformers
# ---------------------------------------------------------------------------

@dataclass
class VariableSpec:
    label: str
    bands: list[str]                       # source band(s) needed in ERA5-Land
    aggregator: str                        # "mean" | "sum"
    transform: Callable[[ee.Image], ee.Image]  # bands -> single display band in target units
    unit: str
    vis_min: float
    vis_max: float
    palette: list[str]


def _kelvin_to_celsius(img: ee.Image) -> ee.Image:
    return img.select(0).subtract(273.15).rename("value")


def _meters_to_mm(img: ee.Image) -> ee.Image:
    return img.select(0).multiply(1000).rename("value")


def _wind_speed_kmh(img: ee.Image) -> ee.Image:
    """Converts u/v wind component hypotenuse from m/s to km/h (* 3.6)."""
    u = img.select(0)
    v = img.select(1)
    return u.hypot(v).multiply(3.6).rename("value")


def _relative_humidity(img: ee.Image) -> ee.Image:
    """Magnus-Tetens approximation from 2m temp + 2m dewpoint (both Kelvin)."""
    t = img.select(0).subtract(273.15)
    td = img.select(1).subtract(273.15)
    es_t = t.expression("exp(17.625 * t / (243.04 + t))", {"t": t})
    es_td = td.expression("exp(17.625 * td / (243.04 + td))", {"td": td})
    rh = es_td.divide(es_t).multiply(100).clamp(0, 100).rename("value")
    return rh


def _identity_display(img: ee.Image) -> ee.Image:
    return img.select(0).rename("value")


VARIABLES: Dict[str, VariableSpec] = {
    "temperature_2m_mean": VariableSpec(
        "Mean Temperature", ["temperature_2m"], "mean",
        _kelvin_to_celsius, "°C", -10, 45, _PALETTE_TEMPERATURE,
    ),
    "temperature_2m_max": VariableSpec(
        "Max Temperature", ["temperature_2m_max"], "mean",
        _kelvin_to_celsius, "°C", 0, 48, _PALETTE_TEMPERATURE,
    ),
    "temperature_2m_min": VariableSpec(
        "Min Temperature", ["temperature_2m_min"], "mean",
        _kelvin_to_celsius, "°C", -15, 35, _PALETTE_TEMPERATURE,
    ),
    "precipitation_sum": VariableSpec(
        "Precipitation", ["total_precipitation_sum"], "sum",
        _meters_to_mm, "mm", 0, 500, _PALETTE_PRECIPITATION,
    ),
    "wind_speed_10m_max": VariableSpec(
        "Wind Speed", ["u_component_of_wind_10m_max", "v_component_of_wind_10m_max"], "mean",
        _wind_speed_kmh, "km/h", 0, 60, _PALETTE_WIND,
    ),
    "relative_humidity_2m_mean": VariableSpec(
        "Relative Humidity", ["temperature_2m", "dewpoint_temperature_2m"], "mean",
        _relative_humidity, "%", 0, 100, _PALETTE_HUMIDITY,
    ),
    "snow_depth_max": VariableSpec(
        "Snow Depth", ["snow_depth_max"], "mean",
        _identity_display, "m", 0, 1.5, _PALETTE_SNOW,
    ),
    "soil_moisture_0_to_7cm_mean": VariableSpec(
        "Soil Moisture (0-7cm)", ["volumetric_soil_water_layer_1"], "mean",
        _identity_display, "m³/m³", 0, 0.45, _PALETTE_SOIL_MOISTURE,
    ),
}

GEE_SUPPORTED_VARIABLES = set(VARIABLES.keys())


# ---------------------------------------------------------------------------
# 3. GEE Image & Tile Helpers
# ---------------------------------------------------------------------------

def build_climate_image(
    geometry: Optional[ee.Geometry],
    variable: str,
    start_date: str,
    end_date: str,
    aggregation_mode: str = "mean",
    bbox_only: bool = False,
    collection_override: Optional[str] = None,
) -> ee.Image:
    """Build a clipped raster composite over the requested inclusive dates."""
    spec = VARIABLES.get(variable, VARIABLES["temperature_2m_mean"])
    start = date.fromisoformat(start_date)
    end_exclusive = date.fromisoformat(end_date) + timedelta(days=1)
    # Whole-month totals compose exactly. Daily observations preserve partial
    # months, daily extremes, and the correct weighting for means.
    use_monthly_totals = (
        spec.aggregator == "sum" and start.day == end_exclusive.day == 1
        and (end_exclusive - start).days >= 180
    )
    dataset_name = collection_override or (ERA5_MONTHLY_COLLECTION if use_monthly_totals else ERA5_DAILY_COLLECTION)
    collection = (
        ee.ImageCollection(dataset_name)
        .filterDate(start_date, end_exclusive.isoformat())
        .select(spec.bands)
    )
    if geometry is not None:
        collection = collection.filterBounds(geometry)
    if spec.aggregator == "sum":
        composite = collection.sum()
    elif aggregation_mode == "max":
        composite = collection.max()
    elif aggregation_mode == "min":
        composite = collection.min()
    else:
        composite = collection.mean()
    display_img = spec.transform(composite)
    if geometry is not None:
        if bbox_only:
            try:
                clip_geom = geometry.bounds(maxError=1000)
            except Exception:
                clip_geom = geometry.bounds()
            return display_img.clip(clip_geom)
        return display_img.clip(geometry)
    return display_img


def vis_params(
    variable: str,
    custom_min: Optional[float] = None,
    custom_max: Optional[float] = None,
) -> dict:
    spec = VARIABLES.get(variable, VARIABLES["temperature_2m_mean"])
    vmin = float(custom_min) if custom_min is not None else spec.vis_min
    vmax = float(custom_max) if custom_max is not None else spec.vis_max
    return {"min": vmin, "max": vmax, "palette": spec.palette}


def get_tile_url(image: ee.Image, visualization: dict) -> str:
    """Extracts dynamic XYZ tile URL template from Earth Engine Image."""
    map_id_dict = image.getMapId(visualization)
    return map_id_dict["tile_fetcher"].url_format


def build_boundary_climate_image(boundary, variable, start_date, end_date, aggregation_mode):
    return build_climate_image(
        geometry_from_geojson(boundary), variable, start_date, end_date,
        aggregation_mode=aggregation_mode, bbox_only=False,
    )


def fetch_map_surface(boundary, bounds, variable, start_date, end_date, aggregation_mode):
    """Request a bounded numeric image of the same clipped composite used by map tiles."""
    import hashlib
    import json
    import numpy as np
    from backend.tools.map_surface import MapSurface

    west, south, east, north = bounds
    dx, dy = east - west, north - south
    if not (dx > 0 and dy > 0) or variable not in GEE_SUPPORTED_VARIABLES:
        raise ValueError("Unsupported Earth Engine map bounds or variable.")

    width, height = (max(32, round(640 * span / max(dx, dy))) for span in (dx, dy))
    identity = hashlib.sha256(json.dumps(
        [boundary, bounds, variable, start_date, end_date, aggregation_mode, width, height],
        sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
    cache_key = f"gee_map_surface_v1:{identity}"
    cached = _cache.get(cache_key)
    if cached is not None:
        return MapSurface(cached, bounds, "gee_tiles")
    if not get_gee_client().is_available():
        raise RuntimeError("Earth Engine is unavailable.")

    image = build_boundary_climate_image(boundary, variable, start_date, end_date, aggregation_mode).rename("value")
    expression = image.addBands(image.mask().rename("valid")).unmask(0, sameFootprint=False)
    pixels = ee.data.computePixels({
        "expression": expression,
        "fileFormat": "NUMPY_NDARRAY",
        "bandIds": ["value", "valid"],
        "grid": {
            "crsCode": "EPSG:4326",
            "dimensions": {"width": width, "height": height},
            "affineTransform": {
                "scaleX": dx / width, "scaleY": -dy / height,
                "translateX": west, "translateY": north, "shearX": 0, "shearY": 0,
            },
        },
    })
    values = np.ma.masked_invalid(np.ma.masked_array(pixels["value"], mask=pixels["valid"] <= 0))
    if not values.count():
        raise ValueError("Earth Engine returned no valid pixels for this map.")
    _cache.set(cache_key, values, expire=5400)
    return MapSurface(values, bounds, "gee_tiles")


def get_region_stats(image: ee.Image, geometry: ee.Geometry) -> dict:
    """Computes exact zonal reduction statistics over a polygon geometry."""
    reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.minMax(), sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
    )
    stats = image.reduceRegion(
        reducer=reducer,
        geometry=geometry,
        scale=25000,       # Fast regional scale with bestEffort for large boundaries
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo()

    return {
        "mean": stats.get("value_mean"),
        "min": stats.get("value_min"),
        "max": stats.get("value_max"),
        "std_dev": stats.get("value_stdDev"),
        "pixel_count": stats.get("value_count"),
    }


def geometry_from_geojson(geojson_dict: dict, simplify_tolerance: float = 0.005) -> ee.Geometry:
    """
    Converts a Shapely/GeoJSON geometry dictionary to a robust, locally-simplified ee.Geometry.
    Local Shapely CPU simplification (tolerance ~0.005 deg ~= 500m) reduces multi-megabyte payloads
    by >98% before network transmission to Earth Engine, avoiding deferred server-side simplify overhead.
    """
    if not geojson_dict:
        raise ValueError("GeoJSON is empty")
    
    if geojson_dict.get("type") == "FeatureCollection":
        features = geojson_dict.get("features", [])
        if not features:
            raise ValueError("FeatureCollection has no features")
        raw_geom = features[0]["geometry"]
    elif geojson_dict.get("type") == "Feature":
        raw_geom = geojson_dict["geometry"]
    else:
        raw_geom = geojson_dict

    try:
        shp = shape(raw_geom)
        if simplify_tolerance > 0:
            shp = shp.simplify(simplify_tolerance, preserve_topology=True)
        simplified_dict = mapping(shp)
        return ee.Geometry(simplified_dict)
    except Exception as e:
        logger.warning(f"[gee_climate] Local Shapely simplification fallback: {e}")
        return ee.Geometry(raw_geom)


def _transform_daily_bands(
    variables: List[str],
    band_raw_arrays: Dict[str, List[Optional[float]]],
    dates: List[str],
) -> Tuple[Dict[str, List[Any]], Dict[str, str]]:
    daily_dict: Dict[str, List[Any]] = {"time": dates}
    units_dict: Dict[str, str] = {"time": "iso8601"}

    for var in variables:
        units_dict[var] = VARIABLE_UNITS.get(var, "°C")

        if var in ("temperature_2m_mean", "temperature_2m_max", "temperature_2m_min"):
            band_name = "temperature_2m" if var == "temperature_2m_mean" else var
            raw_k = band_raw_arrays.get(band_name, [])
            daily_dict[var] = [
                round(v - 273.15, 3) if v is not None else None for v in raw_k
            ]

        elif var == "precipitation_sum":
            raw_m = band_raw_arrays.get("total_precipitation_sum", [])
            daily_dict[var] = [
                round(v * 1000.0, 3) if v is not None else None for v in raw_m
            ]

        elif var == "wind_speed_10m_max":
            u_vals = band_raw_arrays.get("u_component_of_wind_10m_max", band_raw_arrays.get("u_component_of_wind_10m", []))
            v_vals = band_raw_arrays.get("v_component_of_wind_10m_max", band_raw_arrays.get("v_component_of_wind_10m", []))
            speed_kmh = []
            for u, v in zip(u_vals, v_vals):
                if u is not None and v is not None:
                    spd = math.sqrt(u * u + v * v) * 3.6
                    speed_kmh.append(round(spd, 3))
                else:
                    speed_kmh.append(None)
            daily_dict[var] = speed_kmh
            units_dict[var] = "km/h"

        elif var == "relative_humidity_2m_mean":
            t_k = band_raw_arrays.get("temperature_2m", [])
            td_k = band_raw_arrays.get("dewpoint_temperature_2m", [])
            rh_vals = []
            for t, td in zip(t_k, td_k):
                if t is not None and td is not None:
                    tc = t - 273.15
                    tdc = td - 273.15
                    es_t = math.exp(17.625 * tc / (243.04 + tc))
                    es_td = math.exp(17.625 * tdc / (243.04 + tdc))
                    rh = max(0.0, min(100.0, (es_td / es_t) * 100.0))
                    rh_vals.append(round(rh, 2))
                else:
                    rh_vals.append(None)
            daily_dict[var] = rh_vals
            units_dict[var] = "%"

        elif var == "snow_depth_max":
            raw_s = band_raw_arrays.get("snow_depth_max", [])
            daily_dict[var] = [
                round(v, 3) if v is not None else None for v in raw_s
            ]
            units_dict[var] = "m"

        elif var == "soil_moisture_0_to_7cm_mean":
            raw_sm = band_raw_arrays.get("volumetric_soil_water_layer_1", [])
            daily_dict[var] = [
                round(v, 4) if v is not None else None for v in raw_sm
            ]
            units_dict[var] = "m³/m³"

        else:
            spec = VARIABLES.get(var)
            b_name = spec.bands[0] if spec else var
            raw_v = band_raw_arrays.get(b_name, [])
            daily_dict[var] = [round(v, 3) if v is not None else None for v in raw_v]

    return daily_dict, units_dict


# ---------------------------------------------------------------------------
# 4. GEE Climate Client Singleton
# ---------------------------------------------------------------------------

class GEEClimateClient:
    """High-performance Google Earth Engine client with disk caching & schema parity."""

    _instance: Optional["GEEClimateClient"] = None

    def __init__(self):
        self._available = init_earth_engine()

    @classmethod
    def get_instance(cls) -> "GEEClimateClient":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def is_available(self) -> bool:
        """Returns True if Earth Engine API is authenticated and ready."""
        if not self._available:
            self._available = init_earth_engine()
        return self._available

    def _fetch_point_timeseries_chunk(
        self,
        latitude: float,
        longitude: float,
        variable: str,
        start_date: str,
        end_date: str,
    ) -> Dict[str, Any]:
        """Internal helper to fetch a specific date range delta for a single variable from GEE."""
        point = ee.Geometry.Point([longitude, latitude])
        spec = VARIABLES.get(variable, VARIABLES.get("temperature_2m_mean"))
        bands = spec.bands if spec else ["temperature_2m"]

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        chunks = []
        curr = start_dt
        while curr <= end_dt:
            next_end = min(curr + pd.DateOffset(years=8) - pd.Timedelta(days=1), end_dt)
            chunks.append((curr.strftime("%Y-%m-%d"), next_end.strftime("%Y-%m-%d")))
            curr = next_end + pd.Timedelta(days=1)

        def _fetch_chunk(chunk_range: Tuple[str, str]) -> Tuple[str, List[str], Dict[str, List[Optional[float]]]]:
            chunk_s, chunk_e = chunk_range
            c_dates: List[str] = []
            c_bands: Dict[str, List[Optional[float]]] = {b: [] for b in bands}
            end_inclusive = (pd.to_datetime(chunk_e) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            try:
                collection = ee.ImageCollection(DATASET).filterDate(chunk_s, end_inclusive)
                raw_chunk = collection.select(bands).getRegion(point, 11132).getInfo()
                if raw_chunk and len(raw_chunk) >= 2:
                    header = raw_chunk[0]
                    rows = raw_chunk[1:]
                    col_idx = {name: idx for idx, name in enumerate(header)}
                    time_idx = col_idx.get("time")

                    for r in rows:
                        t_ms = r[time_idx]
                        if t_ms is None:
                            continue
                        d_str = pd.to_datetime(t_ms, unit="ms", utc=True).strftime("%Y-%m-%d")
                        c_dates.append(d_str)
                        for b in bands:
                            b_val = r[col_idx[b]] if b in col_idx else None
                            c_bands[b].append(float(b_val) if b_val is not None else None)
            except Exception as e:
                logger.error(f"[gee_climate] getRegion chunk error ({chunk_s} to {chunk_e}): {e}")
                raise
            return chunk_s, c_dates, c_bands

        max_workers = min(4, len(chunks)) if len(chunks) > 0 else 1
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            chunk_results = list(executor.map(_fetch_chunk, chunks))

        chunk_results.sort(key=lambda x: x[0])
        dates: List[str] = []
        band_raw_arrays: Dict[str, List[Optional[float]]] = {b: [] for b in bands}
        for _, c_dates, c_bands in chunk_results:
            dates.extend(c_dates)
            for b in bands:
                band_raw_arrays[b].extend(c_bands[b])

        if not dates:
            return {"time": []}

        daily_dict, _ = _transform_daily_bands([variable], band_raw_arrays, dates)
        return daily_dict

    def fetch_timeseries(
        self,
        latitude: float,
        longitude: float,
        variables: List[str],
        start_date: str = "1980-01-01",
        end_date: str = "2026-12-31",
    ) -> Dict[str, Any]:
        """
        Extracts daily time-series records for a coordinate point using SmartTimelineCache.
        Automatically slices overlapping intervals (<1ms) and requests only missing deltas from GEE.
        Outputs exact schema parity with OpenMeteoFlatBuffersClient.fetch_historical_series().
        """
        if not self.is_available():
            raise RuntimeError("Google Earth Engine is not initialized or unavailable.")

        if not variables:
            variables = ["temperature_2m_mean"]

        start_date, end_date = clamp_historical_date(start_date, end_date)
        entity_id = f"gee_pt_{latitude:.4f}_{longitude:.4f}"

        combined_daily: Dict[str, Any] = {}
        units_dict: Dict[str, str] = {"time": "iso8601"}

        for var in variables:
            units_dict[var] = VARIABLE_UNITS.get(var, "°C")
            tl = timeline_cache.get_timeline(
                entity_id=entity_id,
                variable=var,
                start_date=start_date,
                end_date=end_date,
                fetch_missing_fn=lambda v, s, e: self._fetch_point_timeseries_chunk(latitude, longitude, v, s, e),
            )
            if tl and tl.get("time"):
                combined_daily["time"] = tl["time"]
                if var in tl:
                    combined_daily[var] = tl[var]

        return {
            "latitude": latitude,
            "longitude": longitude,
            "elevation": 0.0,
            "start_date": start_date,
            "end_date": end_date,
            "daily": combined_daily,
            "units": units_dict,
        }

    def _fetch_polygon_timeseries_chunk(
        self,
        ee_geom: ee.Geometry,
        variable: str,
        start_date: str,
        end_date: str,
    ) -> Dict[str, Any]:
        """Internal helper to fetch a specific date range delta for a polygon from GEE reduceRegion."""
        spec = VARIABLES.get(variable, VARIABLES.get("temperature_2m_mean"))
        bands = spec.bands if spec else ["temperature_2m"]

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        chunks = []
        curr = start_dt
        while curr <= end_dt:
            next_end = min(curr + pd.DateOffset(years=8) - pd.Timedelta(days=1), end_dt)
            chunks.append((curr.strftime("%Y-%m-%d"), next_end.strftime("%Y-%m-%d")))
            curr = next_end + pd.Timedelta(days=1)

        def _fetch_chunk(chunk_range: Tuple[str, str]) -> Tuple[str, List[str], Dict[str, List[Optional[float]]]]:
            chunk_s, chunk_e = chunk_range
            c_dates: List[str] = []
            c_bands: Dict[str, List[Optional[float]]] = {b: [] for b in bands}
            end_inclusive = (pd.to_datetime(chunk_e) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            try:
                collection = ee.ImageCollection(DATASET).filterDate(chunk_s, end_inclusive).select(bands)

                def _reduce_daily(img):
                    stats = img.reduceRegion(
                        reducer=ee.Reducer.mean(),
                        geometry=ee_geom,
                        scale=25000,
                        maxPixels=1e9,
                        bestEffort=True,
                    )
                    return ee.Feature(None, stats).set("system:time_start", img.get("system:time_start"))

                fc = collection.map(_reduce_daily).getInfo()
                features = fc.get("features", [])
                for f in features:
                    props = f.get("properties", {})
                    t_ms = props.get("system:time_start")
                    if t_ms is None:
                        continue
                    d_str = pd.to_datetime(t_ms, unit="ms", utc=True).strftime("%Y-%m-%d")
                    c_dates.append(d_str)
                    for b in bands:
                        b_val = props.get(b)
                        c_bands[b].append(float(b_val) if b_val is not None else None)
            except Exception as e:
                logger.error(f"[gee_climate] Polygon reduceRegion chunk error ({chunk_s} to {chunk_e}): {e}")
                raise
            return chunk_s, c_dates, c_bands

        max_workers = min(4, len(chunks)) if len(chunks) > 0 else 1
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            chunk_results = list(executor.map(_fetch_chunk, chunks))

        chunk_results.sort(key=lambda x: x[0])
        dates: List[str] = []
        band_raw_arrays: Dict[str, List[Optional[float]]] = {b: [] for b in bands}
        for _, c_dates, c_bands in chunk_results:
            dates.extend(c_dates)
            for b in bands:
                band_raw_arrays[b].extend(c_bands[b])

        if not dates:
            return {"time": []}

        daily_dict, _ = _transform_daily_bands([variable], band_raw_arrays, dates)
        return daily_dict

    def fetch_polygon_timeseries(
        self,
        boundary_geojson: dict,
        variables: List[str],
        start_date: str = "1980-01-01",
        end_date: str = "2026-12-31",
    ) -> Dict[str, Any]:
        """
        Extracts daily spatial-mean time-series records across a boundary polygon using SmartTimelineCache.
        Automatically slices overlapping intervals and requests only missing deltas from GEE.
        Outputs exact schema parity with fetch_timeseries / OpenMeteoFlatBuffersClient.
        """
        if not self.is_available():
            raise RuntimeError("Google Earth Engine is not initialized or unavailable.")

        if not variables:
            variables = ["temperature_2m_mean"]

        start_date, end_date = clamp_historical_date(start_date, end_date)

        poly_str = json.dumps(boundary_geojson, sort_keys=True)
        geom_hash = hashlib.md5(poly_str.encode()).hexdigest()[:12]
        entity_id = f"gee_poly_{geom_hash}"

        ee_geom = geometry_from_geojson(boundary_geojson)
        polygon = _extract_polygon(boundary_geojson)
        centroid = polygon.centroid
        latitude = round(float(centroid.y), 4)
        longitude = round(float(centroid.x), 4)

        combined_daily: Dict[str, Any] = {}
        units_dict: Dict[str, str] = {"time": "iso8601"}

        for var in variables:
            units_dict[var] = VARIABLE_UNITS.get(var, "°C")
            tl = timeline_cache.get_timeline(
                entity_id=entity_id,
                variable=var,
                start_date=start_date,
                end_date=end_date,
                fetch_missing_fn=lambda v, s, e: self._fetch_polygon_timeseries_chunk(ee_geom, v, s, e),
            )
            if tl and tl.get("time"):
                combined_daily["time"] = tl["time"]
                if var in tl:
                    combined_daily[var] = tl[var]

        return {
            "latitude": latitude,
            "longitude": longitude,
            "elevation": 0.0,
            "start_date": start_date,
            "end_date": end_date,
            "daily": combined_daily,
            "units": units_dict,
        }

    def fetch_spatial_grid_stats(
        self,
        boundary_geojson: dict,
        variables: List[str],
        start_date: str = "1980-01-01",
        end_date: str = "2026-12-31",
        grid_size: int = 8,
        region_id: str = "unknown",
        aggregation_mode: str = "mean",
    ) -> Dict[str, Any]:
        """
        Extracts high-resolution spatial grid stats, zonal summaries, and representative interior
        station points from GEE with a single-pass unified evaluation graph.
        """
        if not self.is_available():
            raise RuntimeError("Google Earth Engine is not initialized or unavailable.")

        if not variables:
            variables = ["temperature_2m_mean"]

        primary_var = variables[0]
        start_date, end_date = clamp_historical_date(start_date, end_date)

        poly_str = json.dumps(boundary_geojson, sort_keys=True)
        geom_hash = hashlib.md5(poly_str.encode()).hexdigest()[:12]
        variables_key = "_".join(variables)
        cache_key = f"gee_spatial_v3_{geom_hash}_{start_date}_{end_date}_{variables_key}_{grid_size}_{aggregation_mode}"
        cached = _cache.get(cache_key)
        if cached:
            return cached

        # Extract polygon and compute representative interior candidate points
        polygon = _extract_polygon(boundary_geojson)
        candidate_points = _generate_smart_grid_points(polygon, max_points=14, min_points=5)

        ee_geom = geometry_from_geojson(boundary_geojson)

        # Build clipped composite multi-band image for fast zonal evaluation
        image_bands = [
            build_climate_image(ee_geom, var, start_date, end_date, aggregation_mode=aggregation_mode).rename(var)
            for var in variables
        ]
        raw_img = ee.Image.cat(image_bands)

        # Single-Pass Unified Evaluation Graph on GEE:
        reducer = (
            ee.Reducer.mean()
            .combine(ee.Reducer.minMax(), sharedInputs=True)
            .combine(ee.Reducer.stdDev(), sharedInputs=True)
            .combine(ee.Reducer.count(), sharedInputs=True)
        )

        features = [
            ee.Feature(ee.Geometry.Point([lon, lat]), {"lat": lat, "lon": lon, "id_num": idx})
            for idx, (lat, lon) in enumerate(candidate_points)
        ]
        point_collection = ee.FeatureCollection(features)

        zonal_task = raw_img.reduceRegion(
            reducer=reducer,
            geometry=ee_geom,
            scale=25000,
            maxPixels=1e9,
            bestEffort=True,
        )
        points_task = raw_img.reduceRegions(
            collection=point_collection,
            reducer=ee.Reducer.first(),
            scale=25000,
        )

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                fut_zonal = executor.submit(lambda: zonal_task.getInfo())
                fut_points = executor.submit(lambda: points_task.getInfo())
                raw_zonal = fut_zonal.result() or {}
                sampled_fc = fut_points.result() or {"features": []}
        except Exception as e:
            logger.warning(f"[gee_climate] Parallel GEE reduction error: {e}")
            raw_zonal = {}
            sampled_fc = {"features": []}

        # Offline batch reverse geocoding
        all_coords = [(pt[0], pt[1]) for pt in candidate_points]
        geocoded_locs = reverse_geocode_points_batch(all_coords)

        # Build aggregated dictionary across all requested variables
        aggregated_dict: Dict[str, Any] = {}
        for var in variables:
            unit_v = VARIABLE_UNITS.get(var, VARIABLES.get(var, VariableSpec("", [], "", lambda x: x, "°C", 0, 0, [])).unit)
            summary = {"unit": unit_v}
            for stat, suffix in (("mean", "mean"), ("min", "min"), ("max", "max"), ("std", "stdDev")):
                value = raw_zonal.get(f"{var}_{suffix}")
                summary[stat] = round(float(value), 3) if value is not None and math.isfinite(value) else None
            aggregated_dict[var] = summary

        primary_unit = VARIABLE_UNITS.get(primary_var, "°C")
        primary_zonal = aggregated_dict.get(primary_var, {})

        sampled_features = sampled_fc.get("features", [])
        feat_by_id = {}
        for feat in sampled_features:
            if isinstance(feat, dict):
                props = feat.get("properties", {}) or {}
                id_num = props.get("id_num")
                if id_num is not None:
                    feat_by_id[id_num] = props

        points = []
        primary_values_list = []

        for idx, (lat, lon) in enumerate(candidate_points):
            pt_props = feat_by_id.get(idx, {})
            point_values: Dict[str, Optional[float]] = {}
            for var in variables:
                val = pt_props.get(var)
                if val is None and len(variables) == 1:
                    val = pt_props.get("first", pt_props.get("value"))
                point_values[var] = float(val) if val is not None and math.isfinite(val) else None

            primary_val = point_values.get(primary_var)
            if primary_val is None:
                continue
            primary_values_list.append(primary_val)

            loc = geocoded_locs[idx] if idx < len(geocoded_locs) else {}
            place_name = loc.get("display_name") or loc.get("name") or f"Station #{idx+1}"

            points.append({
                "id": f"pt_{idx}_{lat:.4f}_{lon:.4f}",
                "lat": lat,
                "lon": lon,
                "elevation_m": 0,
                "place_name": place_name,
                "value": primary_val,
                "values": point_values,
                "unit": primary_unit,
            })

        if not primary_values_list:
            return {"status": "error", "message": "No usable Earth Engine samples for this selection."}

        stats = {}
        for stat, reducer in (("mean", np.mean), ("min", np.min), ("max", np.max), ("std", np.std)):
            value = primary_zonal.get(stat)
            stats[stat] = value if value is not None else round(float(reducer(primary_values_list)), 3)
        primary_zonal.update(stats)
        stats["p10"] = round(float(np.percentile(primary_values_list, 10)), 2)
        stats["p90"] = round(float(np.percentile(primary_values_list, 90)), 2)

        response_data: Dict[str, Any] = {
            "status": "ok",
            "region_name": region_id,
            "variable": primary_var,
            "variables": variables,
            "start_date": start_date,
            "end_date": end_date,
            "grid_size": grid_size,
            "points_sampled": len(points),
            "points": points,
            "aggregated": aggregated_dict,
            "stats": stats,
            "notice": None,
        }

        # Cache indefinitely
        _cache.set(cache_key, response_data, expire=None)
        logger.info(f"[gee_climate] Spatial grid stats complete for '{region_id}' ({primary_var}): {len(points)} points, mean={stats['mean']} {primary_unit}")
        return response_data


# Global module accessor
_client_instance: Optional[GEEClimateClient] = None

def get_gee_client() -> GEEClimateClient:
    global _client_instance
    if _client_instance is None:
        _client_instance = GEEClimateClient.get_instance()
    return _client_instance
