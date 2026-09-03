import requests
import json
import time
import math
from pathlib import Path
from typing import List
from concurrent.futures import ThreadPoolExecutor
import numpy as np
try:
    from config import settings
except ImportError:
    from backend.config import settings

try:
    from tools.openmeteo_client import clamp_historical_date
except ImportError:
    from backend.tools.openmeteo_client import clamp_historical_date

try:
    from tools.timeline_cache import timeline_cache
except ImportError:
    from backend.tools.timeline_cache import timeline_cache


ALL_VARIABLES = [
    # core daily variables
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    # additional daily variables
    "relative_humidity_2m_mean",
    "pressure_msl_mean",           # fixed: was pressure_msl
    "cloud_cover_mean",
    "snow_depth_max",
    "soil_moisture_0_to_7cm_mean", # fixed: was soil_moisture_0_to_1cm
]


def _fetch_openmeteo_chunk(
    latitude: float,
    longitude: float,
    variable: str,
    start_date: str,
    end_date: str,
    cell_sel: str,
    model_name: str,
) -> dict:
    """Internal helper to fetch a specific date range delta from Open-Meteo API."""
    params = [
        ("latitude", latitude),
        ("longitude", longitude),
        ("start_date", start_date),
        ("end_date", end_date),
        ("timezone", "auto"),
        ("cell_selection", cell_sel),
        ("models", model_name),
        ("daily", variable),
    ]
    for attempt in range(3):
        try:
            resp = requests.get(settings.OPEN_METEO_BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data.get("daily", {})
        except Exception as e:
            if attempt < 2:
                time.sleep(2)
    return {}


def fetch_climate(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    variables: List[str] = None,
    cell_selection: str | None = None,
    model: str | None = None,
) -> dict:
    """
    Fetch daily historical climate data using SmartTimelineCache.
    Automatically slices overlapping intervals (<1ms) and requests only missing deltas from Open-Meteo.
    """
    if variables is None:
        variables = ALL_VARIABLES

    start_date, end_date = clamp_historical_date(start_date, end_date)
    cell_sel = cell_selection or getattr(settings, "OPEN_METEO_CELL_SELECTION", "land")
    model_name = model or getattr(settings, "OPEN_METEO_MODEL", "era5_land")
    entity_id = f"om_{latitude:.4f}_{longitude:.4f}_{cell_sel}_{model_name}"

    combined_daily: dict = {}
    units: dict = {"time": "iso8601"}

    for var in variables:
        tl = timeline_cache.get_timeline(
            entity_id=entity_id,
            variable=var,
            start_date=start_date,
            end_date=end_date,
            fetch_missing_fn=lambda v, s, e: _fetch_openmeteo_chunk(latitude, longitude, v, s, e, cell_sel, model_name),
        )
        if tl and tl.get("time"):
            combined_daily["time"] = tl["time"]
            if var in tl:
                combined_daily[var] = tl[var]

    return {
        "daily": combined_daily,
        "units": units,
        "summary": _compute_summary(combined_daily, units),
    }


def fetch_climate_grid(
    bbox: List[float],
    start_date: str,
    end_date: str,
    variables: List[str] = None,
    grid_points: int = 9,
) -> List[dict]:
    """
    Fetch climate data for a grid of points inside a bounding box.
    Used to build spatial layers (choropleth) across a region.

    Args:
        bbox        : [min_lon, min_lat, max_lon, max_lat]
        grid_points : number of sample points (9 = 3x3 grid, 25 = 5x5)

    Returns:
        List of dicts, each with 'lat', 'lon', and climate data
    """
    min_lon, min_lat, max_lon, max_lat = bbox

    # Build grid of evenly spaced points inside bbox
    import numpy as np
    side = int(grid_points ** 0.5)
    lats = np.linspace(min_lat, max_lat, side)
    lons = np.linspace(min_lon, max_lon, side)

    results = []
    for lat in lats:
        for lon in lons:
            data = fetch_climate(lat, lon, start_date, end_date, variables)
            if data:
                results.append({"lat": lat, "lon": lon, **data})
            time.sleep(0.1)  # be polite to the API

    return results


def _compute_summary(daily: dict, units: dict) -> dict:
    """
    Compute mean, min, max, std for each numeric variable.
    Useful when the user queries a period rather than a single date.
    """
    summary = {}
    for var, values in daily.items():
        if var == "time" or not values:
            continue
        nums = [v for v in values if v is not None]
        if not nums:
            continue
        import statistics
        summary[var] = {
            "mean": round(statistics.mean(nums), 2),
            "min":  round(min(nums), 2),
            "max":  round(max(nums), 2),
            "std":  round(statistics.stdev(nums), 2) if len(nums) > 1 else 0.0,
            "unit": units.get(var, ""),
        }
    return summary


def sample_climate_grid(
    boundary_geojson: dict,
    variables: list[str],
    start_date: str,
    end_date: str,
    grid_size: int = settings.CLIMATE_GRID_SIZE_DEFAULT,
    region_id: str = "unknown",
    cell_selection: str | None = None,
    model: str | None = None,
    aggregation_mode: str = "mean",
    isolate_variables: bool = False,
) -> dict:
    """
    Samples climate data at a regular grid of points clipped to the
    actual boundary polygon (not just its bounding box).
    Uses multi-variable batching so all core meteorological metrics
    are fetched and cached together (unless isolate_variables=True).
    Computes targeted on-demand reduction (mean, max, min) for state variables.
    """
    # Import here to avoid circular imports
    try:
        from tools.openmeteo_client import VARIABLE_UNITS as OM_UNITS
    except ImportError:
        from backend.tools.openmeteo_client import VARIABLE_UNITS as OM_UNITS

    import math
    import hashlib
    import logging
    from shapely.geometry import shape, Point
    from shapely.ops import unary_union
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np

    logger = logging.getLogger(__name__)

    # Apply grid size limits
    grid_size = min(max(grid_size, 1), settings.CLIMATE_GRID_SIZE_MAX)
    start_date, end_date = clamp_historical_date(start_date, end_date)
    cell_sel = cell_selection or getattr(settings, "OPEN_METEO_CELL_SELECTION", "land")
    model_name = model or getattr(settings, "OPEN_METEO_MODEL", "era5_land")

    requested_vars = list(variables or [])
    try:
        from datetime import datetime
        d1 = datetime.strptime(start_date, "%Y-%m-%d")
        d2 = datetime.strptime(end_date, "%Y-%m-%d")
        days_span = abs((d2 - d1).days) + 1
    except Exception:
        days_span = 30

    if isolate_variables and requested_vars:
        batch_vars = requested_vars
    elif requested_vars and days_span > 365:
        batch_vars = requested_vars
    else:
        batch_vars = list(dict.fromkeys([
            "temperature_2m_mean",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "snowfall_sum",
            "snow_depth_max",
            "wind_speed_10m_max",
            "wind_gusts_10m_max",
            "wind_direction_10m_dominant",
            "shortwave_radiation_sum",
            "et0_fao_evapotranspiration",
            "relative_humidity_2m_mean",
            "pressure_msl_mean",
            "cloud_cover_mean",
            "soil_moisture_0_to_7cm_mean",
        ] + requested_vars))


    # ── Cache check ────────────────────────────────────────────────────────────────
    cache_key = _climate_cache_key(region_id, start_date, end_date, grid_size, cell_selection=cell_sel, model=model_name, aggregation_mode=aggregation_mode)
    cached = _load_climate_cache(cache_key)
    if cached:
        cached_agg = cached.get("aggregated", {})
        # Check if all requested variables exist in cached aggregated data
        if all(var in cached_agg for var in requested_vars):
            logger.info(f"Smart multi-variable climate cache hit for '{region_id}' (variables: {requested_vars}, mode: {aggregation_mode})")
            return cached

    # ── Extract polygon ────────────────────────────────────────────────────────────
    try:
        polygon = _extract_polygon(boundary_geojson)
    except Exception as e:
        return {
            "status": "error",
            "message": f"Could not extract polygon from boundary GeoJSON: {e}",
            "region_id": region_id,
        }

    # ── Generate and clip grid ─────────────────────────────────────────────────────
    bbox = _compute_bbox(polygon)
    candidates = _generate_grid_points(bbox, grid_size, polygon=polygon)
    valid_points = _filter_points_inside_polygon(candidates, polygon)

    total_candidates = len(candidates)
    notice = None

    logger.info(
        f"Grid for '{region_id}': {total_candidates} candidates → "
        f"{len(valid_points)} inside polygon "
        f"({100 * len(valid_points) // total_candidates}% retained)"
    )

    # ── Centroid fallback if polygon clips too aggressively ────────────────────
    if len(valid_points) < settings.CLIMATE_GRID_MIN_VALID_POINTS:
        centroid = polygon.centroid
        valid_points = [(round(centroid.y, 6), round(centroid.x, 6))]
        notice = (
            f"Grid of {grid_size}×{grid_size} yielded only "
            f"{len(valid_points)} valid point(s) inside the polygon. "
            f"Fell back to centroid sampling."
        )
        logger.warning(notice)
        status = "fallback_centroid"
    else:
        status = "success"

    # ── Fetch climate data for all valid points using FlatBuffers (with fallback) ─
    per_point_summaries = []
    try:
        try:
            from tools.openmeteo_client import get_openmeteo_client
        except ImportError:
            from backend.tools.openmeteo_client import get_openmeteo_client
        client = get_openmeteo_client()
        per_point_summaries = client.fetch_spatial_grid(
            points=valid_points,
            variables=batch_vars,
            start_date=start_date,
            end_date=end_date,
            aggregation_mode=aggregation_mode,
        )
    except Exception as e:
        logger.warning(f"FlatBuffers spatial grid error, falling back: {e}")
        per_point_summaries = []

    # Fallback to standard HTTP JSON batching if FlatBuffers returned no points
    if not per_point_summaries:
        raw_responses = _fetch_batch_climate(valid_points, batch_vars, start_date, end_date, cell_selection=cell_sel, model=model_name)
        point_results_raw = []
        for i, raw_res in enumerate(raw_responses):
            if not raw_res or not isinstance(raw_res, dict):
                continue
            if i < len(valid_points):
                lat, lon = valid_points[i]
            else:
                lat = raw_res.get("latitude")
                lon = raw_res.get("longitude")

            if lat is None or lon is None:
                continue

            point_values = {}
            daily = raw_res.get("daily", {})
            for var in batch_vars:
                vals = [v for v in daily.get(var, []) if v is not None]
                if not vals:
                    point_values[var] = None
                elif var in CUMULATIVE_SUM_VARIABLES:
                    point_values[var] = round(sum(vals), 3)
                elif aggregation_mode == "max":
                    point_values[var] = round(float(np.max(vals)), 3)
                elif aggregation_mode == "min":
                    point_values[var] = round(float(np.min(vals)), 3)
                else:
                    point_values[var] = round(sum(vals) / len(vals), 3)

            point_results_raw.append(raw_res)
            elevation = raw_res.get("elevation")
            per_point_summaries.append({
                "lat": lat,
                "lon": lon,
                "elevation": elevation,
                "location": {},
                "values": point_values,
            })

    if not per_point_summaries:
        return {
            "status": "error",
            "message": "All Open-Meteo point fetches failed. Check API availability.",
            "region_id": region_id,
        }

    # Batch offline reverse geocode all points in <1ms
    all_coords = [(p["lat"], p["lon"]) for p in per_point_summaries]
    geocoded_locs = reverse_geocode_points_batch(all_coords)
    for p, loc in zip(per_point_summaries, geocoded_locs):
        p["location"] = loc

    # ── Aggregate across all points for all batch variables ─────────────────────
    aggregated = {}
    for var in batch_vars:
        vals = [p["values"].get(var) for p in per_point_summaries if p.get("values", {}).get(var) is not None]
        if not vals:
            aggregated[var] = {"mean": None, "min": None, "max": None, "std": None, "unit": OM_UNITS.get(var, "")}
        else:
            mean_val = float(np.mean(vals))
            min_val = float(np.min(vals))
            max_val = float(np.max(vals))
            std_val = float(np.std(vals))
            aggregated[var] = {
                "mean": round(mean_val, 3),
                "min": round(min_val, 3),
                "max": round(max_val, 3),
                "std": round(std_val, 3),
                "unit": OM_UNITS.get(var, ""),
            }

    result = {
        "status": status,
        "region_id": region_id,
        "start_date": start_date,
        "end_date": end_date,
        "variables": batch_vars,
        "aggregation_mode": aggregation_mode,
        "grid_size_requested": grid_size,
        "points_sampled": len(per_point_summaries),
        "points_total_candidates": total_candidates,
        "aggregated": aggregated,
        "point_results": per_point_summaries,
        "notice": notice,
    }

    _save_climate_cache(cache_key, result)
    logger.info(f"Climate grid complete for '{region_id}': {len(per_point_summaries)} points sampled, {len(batch_vars)} variables cached.")
    return result


# ── Grid Sampling Clipped to Boundary Polygon (Part 1 of 3) ───────────────────

import math
import hashlib
import logging
from shapely.geometry import shape, Point
from shapely.ops import unary_union

# Load settings from the config settings object already imported
OPEN_METEO_ARCHIVE_URL = settings.OPEN_METEO_BASE_URL
CLIMATE_GRID_SIZE_DEFAULT = settings.CLIMATE_GRID_SIZE_DEFAULT
CLIMATE_GRID_SIZE_MAX = settings.CLIMATE_GRID_SIZE_MAX
CLIMATE_GRID_MIN_VALID_POINTS = settings.CLIMATE_GRID_MIN_VALID_POINTS
CACHE_TTL_DAYS_CLIMATE = settings.CACHE_TTL_DAYS_CLIMATE
CACHE_DIR = settings.CACHE_DIR

logger = logging.getLogger(__name__)

# ── Cache helpers (match existing pattern in climate_tool.py) ─────────────────

def _climate_cache_key(
    region_id: str,
    start_date: str,
    end_date: str,
    grid_size: int,
    cell_selection: str = "land",
    model: str = "era5_land",
    aggregation_mode: str = "mean",
) -> str:
    """Deterministic cache key indexed by region, time range, grid density, model, and aggregation mode."""
    raw = f"v7|{region_id}|{start_date}|{end_date}|{grid_size}|{cell_selection}|{model}|{aggregation_mode}"
    return "climate_grid_" + hashlib.md5(raw.encode()).hexdigest()[:12]


def _load_climate_cache(key: str) -> dict | None:
    p = Path(CACHE_DIR) / f"{key}.json"
    if not p.exists():
        return None
    if time.time() - p.stat().st_mtime > CACHE_TTL_DAYS_CLIMATE * 86400:
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save_climate_cache(key: str, data: dict):
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    p = Path(CACHE_DIR) / f"{key}.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f)


import reverse_geocoder as _rg

_RG_GEOCODER = None

def _get_geocoder():
    global _RG_GEOCODER
    if _RG_GEOCODER is None:
        try:
            _RG_GEOCODER = _rg.RGeocoder(mode=2)
        except Exception as e:
            logger.warning(f"Failed to initialize offline reverse geocoder: {e}")
    return _RG_GEOCODER

def reverse_geocode_points_batch(coords: list[tuple[float, float]]) -> list[dict]:
    """
    Offline reverse-geocodes a list of (lat, lon) coordinates in a single ultra-fast (<1ms) pass.
    Uses local GeoNames database — zero HTTP calls, zero rate limits.
    """
    if not coords:
        return []

    geocoder = _get_geocoder()
    if geocoder is None:
        return [{
            "name": f"{lat:.2f}°, {lon:.2f}°",
            "city": "",
            "state": "",
            "country": "",
            "display_name": f"{lat:.2f}°, {lon:.2f}°"
        } for lat, lon in coords]

    try:
        results = geocoder.query(coords)
        location_list = []
        for r, (lat, lon) in zip(results, coords):
            city = r.get("name", "")
            state = r.get("admin1", "")
            country = r.get("cc", "")

            name_parts = [p for p in [city, state] if p]
            short_name = ", ".join(name_parts) if name_parts else (country or f"{lat:.2f}°, {lon:.2f}°")
            display_name = f"{city}, {state}, {country}".strip(", ")

            location_list.append({
                "name": short_name,
                "city": city,
                "state": state,
                "country": country,
                "display_name": display_name or short_name,
            })
        return location_list
    except Exception as e:
        logger.warning(f"Batch reverse geocode error: {e}")
        return [{
            "name": f"{lat:.2f}°, {lon:.2f}°",
            "city": "",
            "state": "",
            "country": "",
            "display_name": f"{lat:.2f}°, {lon:.2f}°"
        } for lat, lon in coords]

def reverse_geocode_point(lat: float, lon: float) -> dict:
    """Offline reverse-geocodes a single (lat, lon) coordinate."""
    res = reverse_geocode_points_batch([(lat, lon)])
    return res[0] if res else {
        "name": f"{lat:.2f}°, {lon:.2f}°",
        "city": "",
        "state": "",
        "country": "",
        "display_name": f"{lat:.2f}°, {lon:.2f}°"
    }


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _extract_polygon(boundary_geojson: dict):
    """
    Extract a single Shapely polygon/multipolygon from a GeoJSON dict.
    Handles both FeatureCollection and bare Geometry formats.
    Merges multiple features into one shape via unary_union.
    """
    if not boundary_geojson:
        raise ValueError("boundary_geojson is empty or None")

    geom_type = boundary_geojson.get("type", "")

    if geom_type == "FeatureCollection":
        features = boundary_geojson.get("features", [])
        if not features:
            raise ValueError("FeatureCollection has no features")
        shapes = [shape(f["geometry"]) for f in features if f.get("geometry")]
        return unary_union(shapes)

    elif geom_type == "Feature":
        return shape(boundary_geojson["geometry"])

    else:
        # Bare geometry (Polygon, MultiPolygon, etc.)
        return shape(boundary_geojson)


def _compute_bbox(polygon) -> tuple[float, float, float, float]:
    """Returns (min_lon, min_lat, max_lon, max_lat)."""
    return polygon.bounds   # shapely: (minx, miny, maxx, maxy)


def _generate_smart_grid_points(polygon, max_points: int = 14, min_points: int = 5) -> list[tuple[float, float]]:
    """
    Generates an optimal, boundary-clipped grid of points (5-14 points max)
    that provides high spatial coverage without exceeding API rate quotas.
    """
    min_lon, min_lat, max_lon, max_lat = polygon.bounds
    best_valid = []

    for grid_dim in range(4, 15):
        lats = np.linspace(min_lat, max_lat, grid_dim)
        lons = np.linspace(min_lon, max_lon, grid_dim)
        candidates = [(round(float(la), 6), round(float(lo), 6)) for la in lats for lo in lons]
        valid = [pt for pt in candidates if polygon.contains(Point(pt[1], pt[0]))]

        if len(valid) >= max_points:
            idx = np.round(np.linspace(0, len(valid) - 1, max_points)).astype(int)
            return [valid[i] for i in idx]
        elif len(valid) >= min_points:
            best_valid = valid

    if best_valid:
        return best_valid

    # Fallback to centroid if polygon is too thin
    centroid = polygon.centroid
    return [(round(float(centroid.y), 6), round(float(centroid.x), 6))]


def _generate_grid_points(bbox: tuple, grid_size: int, polygon=None) -> list[tuple[float, float]]:
    """
    Generates a regular, evenly distributed grid of (lat, lon) points covering the bounding box.
    Limits candidate points to prevent excessive API query volumes for complex multi-polygons.
    """
    if polygon is not None:
        return _generate_smart_grid_points(polygon, max_points=14, min_points=5)

    min_lon, min_lat, max_lon, max_lat = bbox

    # Avoid division by zero for degenerate boxes (single point)
    if grid_size == 1:
        centroid_lat = (min_lat + max_lat) / 2
        centroid_lon = (min_lon + max_lon) / 2
        return [(round(centroid_lat, 6), round(centroid_lon, 6))]

    lat_steps = np.linspace(min_lat, max_lat, grid_size)
    lon_steps = np.linspace(min_lon, max_lon, grid_size)

    return [
        (round(float(lat), 6), round(float(lon), 6))
        for lat in lat_steps
        for lon in lon_steps
    ]


def _filter_points_inside_polygon(
    points: list[tuple[float, float]],
    polygon
) -> list[tuple[float, float]]:
    """
    Returns only the points that fall strictly inside the polygon.
    Uses Shapely's vectorized `contains` check.
    """
    return [
        (lat, lon) for lat, lon in points
        if polygon.contains(Point(lon, lat))   # Shapely Point is (x=lon, y=lat)
    ]


# ── Open-Meteo fetch ──────────────────────────────────────────────────────────

def _fetch_batch_climate(
    points: list[tuple[float, float]],
    variables: list[str],
    start_date: str,
    end_date: str,
    cell_selection: str | None = None,
    model: str | None = None,
    max_retries: int = 3,
    chunk_size: int = 25,
) -> list[dict]:
    """
    Fetches climate data for a list of lat/lon points from Open-Meteo Archive API.
    Splits points into safe chunks with sequential execution and exponential backoff.
    """
    if not points:
        return []

    start_date, end_date = clamp_historical_date(start_date, end_date)

    # Dynamically adjust chunk size based on time duration and variable count
    try:
        from datetime import datetime
        d1 = datetime.strptime(start_date, "%Y-%m-%d")
        d2 = datetime.strptime(end_date, "%Y-%m-%d")
        days_span = abs((d2 - d1).days) + 1
    except Exception:
        days_span = 30

    if days_span > 1000:
        effective_chunk_size = min(chunk_size, 5)
    elif days_span > 365:
        effective_chunk_size = min(chunk_size, 8)
    else:
        effective_chunk_size = chunk_size

    cell_sel = cell_selection or getattr(settings, "OPEN_METEO_CELL_SELECTION", "land")
    model_name = model or getattr(settings, "OPEN_METEO_MODEL", "era5_land")

    chunks = [points[i : i + effective_chunk_size] for i in range(0, len(points), effective_chunk_size)]

    def _fetch_single_chunk(chunk_data: tuple[int, list[tuple[float, float]]]) -> tuple[int, list[dict]]:
        chunk_idx, chunk = chunk_data
        lats_str = ",".join(str(lat) for lat, _ in chunk)
        lons_str = ",".join(str(lon) for _, lon in chunk)

        params = {
            "latitude": lats_str,
            "longitude": lons_str,
            "start_date": start_date,
            "end_date": end_date,
            "daily": ",".join(variables),
            "timezone": "auto",
            "cell_selection": cell_sel,
            "models": model_name,
        }

        chunk_res = []
        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
                if r.status_code == 429:
                    sleep_sec = 2.0 * attempt
                    logger.warning(f"Open-Meteo rate limit hit (429). Pausing {sleep_sec}s before retry...")
                    time.sleep(sleep_sec)
                    continue

                if r.status_code in (400, 404):
                    logger.warning(f"Open-Meteo client error ({r.status_code}): {r.text}. Aborting retries for this chunk.")
                    last_error = f"{r.status_code} Client Error"
                    break

                r.raise_for_status()
                data = r.json()

                if isinstance(data, list):
                    chunk_res.extend(data)
                elif isinstance(data, dict):
                    chunk_res.append(data)
                return chunk_idx, chunk_res
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    sleep_sec = 1.5 * (2 ** (attempt - 1))
                    logger.warning(f"Open-Meteo batch chunk {chunk_idx + 1} attempt {attempt} failed ({e}). Retrying in {sleep_sec}s...")
                    time.sleep(sleep_sec)

        logger.error(f"Open-Meteo batch chunk {chunk_idx + 1} failed after {max_retries} attempts: {last_error}")
        return chunk_idx, []

    # Parallelize point chunks concurrently with max 3 workers
    indexed_chunks = list(enumerate(chunks))
    max_workers = min(3, len(indexed_chunks)) if len(indexed_chunks) > 0 else 1
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        fetched = list(executor.map(_fetch_single_chunk, indexed_chunks))

    fetched.sort(key=lambda x: x[0])
    all_results = []
    for _, res_list in fetched:
        all_results.extend(res_list)

    return all_results


def _fetch_point_climate(
        lat: float,
        lon: float,
        variables: list[str],
        start_date: str,
        end_date: str,
        cell_selection: str | None = None,
        model: str | None = None,
) -> dict | None:
    """
    Fetches climate data for a single lat/lon point from Open-Meteo Archive API.
    Delegates to _fetch_batch_climate for retry, model, and land cell snapping support.
    """
    res = _fetch_batch_climate([(lat, lon)], variables, start_date, end_date, cell_selection=cell_selection, model=model)
    return res[0] if res else None


# ── Aggregation ───────────────────────────────────────────────────────────────

CUMULATIVE_SUM_VARIABLES = {
    "precipitation_sum",
    "snowfall_sum",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "et0_evapotranspiration",
}


def _aggregate_grid_results(
    point_results: list[dict],
    variables: list[str]
) -> dict:
    """
    Aggregates per-point climate data across all valid grid points.

    For cumulative variables (e.g. precipitation_sum), computes point cumulative totals first,
    then evaluates mean/min/max/std across grid points. For state variables (temperature),
    computes point mean averages first.
    """
    aggregated = {}

    for var in variables:
        point_totals = []

        for result in point_results:
            daily = result.get("daily", {})
            values = [v for v in daily.get(var, []) if v is not None]
            if not values:
                continue
            if var in CUMULATIVE_SUM_VARIABLES:
                point_totals.append(sum(values))
            else:
                point_totals.append(sum(values) / len(values))

        if not point_totals:
            aggregated[var] = {"mean": None, "min": None, "max": None, "std": None, "unit": None}
            continue

        n = len(point_totals)
        mean_val = sum(point_totals) / n
        min_val = min(point_totals)
        max_val = max(point_totals)
        variance = sum((v - mean_val) ** 2 for v in point_totals) / n
        std_val = math.sqrt(variance)

        # Extract unit from the first successful result
        units = point_results[0].get("daily_units", {})

        aggregated[var] = {
            "mean": round(mean_val, 3),
            "min": round(min_val, 3),
            "max": round(max_val, 3),
            "std": round(std_val, 3),
            "unit": units.get(var, ""),
        }

    return aggregated


def _compute_summary(daily: dict, units: dict) -> dict:
    """
    Compute mean, min, max, std for each numeric variable.
    Useful when the user queries a period rather than a single date.
    """
    summary = {}
    for var, values in daily.items():
        if var == "time" or not values:
            continue
        nums = [v for v in values if v is not None]
        if not nums:
            continue
        import statistics
        summary[var] = {
            "mean": round(statistics.mean(nums), 2),
            "min":  round(min(nums), 2),
            "max":  round(max(nums), 2),
            "std":  round(statistics.stdev(nums), 2) if len(nums) > 1 else 0.0,
            "unit": units.get(var, ""),
        }
    return summary


def _cache_path(key: str) -> Path:
    safe_key = key.replace("/", "_").replace(",", "_")[:120]
    return Path(settings.CACHE_DIR) / f"climate_{safe_key}.json"


def _load_cache(key: str) -> dict:
    path = _cache_path(key)
    if not path.exists():
        return {}
    age = time.time() - path.stat().st_mtime
    if age > settings.CLIMATE_CACHE_TTL:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_cache(key: str, data: dict):
    Path(settings.CACHE_DIR).mkdir(parents=True, exist_ok=True)
    with open(_cache_path(key), "w", encoding="utf-8") as f:
        json.dump(data, f)