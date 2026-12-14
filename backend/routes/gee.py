"""
backend/routes/gee.py

Dedicated FastAPI Router for Google Earth Engine (GEE) Climate Engine endpoints.
Exposes direct GEE health checks, zonal stats extraction, point time-series, and tile layers.
"""

import logging
from hashlib import sha256
from typing import Optional, List
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from fastapi.concurrency import run_in_threadpool
from fastapi import Depends
from backend.auth import require_account

try:
    from config import settings
except ImportError:
    from backend.config import settings

try:
    from tools.gee_climate import (
        get_gee_client,
        GEE_SUPPORTED_VARIABLES,
        DATASET,
        build_boundary_climate_image,
        get_tile_url,
        vis_params,
        _cache,
    )
except ImportError:
    from backend.tools.gee_climate import (
        get_gee_client,
        GEE_SUPPORTED_VARIABLES,
        DATASET,
        build_boundary_climate_image,
        get_tile_url,
        vis_params,
        _cache,
    )

try:
    from tools.boundary_tool import get_boundary, get_centroid
except ImportError:
    from backend.tools.boundary_tool import get_boundary, get_centroid

logger = logging.getLogger("routes.gee")

router = APIRouter(prefix="/api/gee", tags=["Google Earth Engine"], dependencies=[Depends(require_account)])


class GEEClimateRequest(BaseModel):
    region_name: str
    country_code: str = "WLD"
    admin_level: int = 1
    osm_id: Optional[str] = None
    osm_type: Optional[str] = None
    parent_chain: Optional[List[str]] = []
    variable: str = "temperature_2m_mean"
    start_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    grid_size: int = 8


class GEETimeseriesRequest(BaseModel):
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    region_name: Optional[str] = None
    country_code: Optional[str] = "WLD"
    admin_level: Optional[int] = 1
    variables: List[str] = ["temperature_2m_mean"]
    start_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")


class GEETileRequest(BaseModel):
    region_name: str
    country_code: str = "WLD"
    admin_level: int = 1
    osm_id: Optional[str] = None
    osm_type: Optional[str] = None
    parent_chain: Optional[List[str]] = []
    variable: str = "temperature_2m_mean"
    start_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    aggregation_mode: Optional[str] = "mean"
    vis_min: Optional[float] = None
    vis_max: Optional[float] = None


@router.get("/status")
def get_gee_status():
    """Returns GEE engine status, connection health, dataset and routing parameters."""
    client = get_gee_client()
    is_ready = client.is_available()

    return {
        "status": "online" if is_ready else "offline",
        "dataset": DATASET,
        "resolution": "0.1° (~9 km)",
        "routing_threshold_years": getattr(settings, "GEE_ROUTING_THRESHOLD_YEARS", 15),
        "supported_variables": sorted(list(GEE_SUPPORTED_VARIABLES)),
        "service_account_configured": bool(getattr(settings, "GEE_SERVICE_ACCOUNT_EMAIL", "")),
        "caching": "diskcache (data/cache/gee)",
    }


def _fetch_gee_climate_data_sync(req: GEEClimateRequest) -> dict:
    client = get_gee_client()
    if not client.is_available():
        raise HTTPException(status_code=503, detail="Google Earth Engine engine is unavailable.")

    boundary, notice = get_boundary(
        region_name=req.region_name,
        country_code=req.country_code,
        admin_level=req.admin_level,
        osm_id=req.osm_id,
        osm_type=req.osm_type,
        parent_chain=req.parent_chain or [],
    )

    if not boundary or not boundary.get("features"):
        raise HTTPException(status_code=404, detail=f"No boundary polygon found for '{req.region_name}'.")

    try:
        res = client.fetch_spatial_grid_stats(
            boundary_geojson=boundary,
            variables=[req.variable],
            start_date=req.start_date,
            end_date=req.end_date,
            grid_size=req.grid_size,
            region_id=req.region_name,
        )
        if notice:
            res["notice"] = notice
        return res
    except Exception as e:
        logger.error(f"[routes.gee] fetch_spatial_grid_stats error: {e}")
        raise HTTPException(status_code=502, detail=f"GEE spatial stats failed: {e}")


@router.post("/climate/data")
async def get_gee_climate_data(req: GEEClimateRequest):
    """Regional zonal statistics for a named boundary polygon returning standard ClimateGridResponse."""
    result = await run_in_threadpool(_fetch_gee_climate_data_sync, req)
    return JSONResponse(content=result)


def _fetch_gee_timeseries_sync(req: GEETimeseriesRequest) -> dict:
    client = get_gee_client()
    if not client.is_available():
        raise HTTPException(status_code=503, detail="Google Earth Engine engine is unavailable.")

    lat = req.latitude
    lon = req.longitude

    if (lat is None or lon is None) and req.region_name:
        boundary, _ = get_boundary(
            region_name=req.region_name,
            country_code=req.country_code or "WLD",
            admin_level=req.admin_level or 1,
            osm_id=None,
            osm_type=None,
            parent_chain=[],
        )
        if boundary and boundary.get("features"):
            lat, lon = get_centroid(boundary)

    if lat is None or lon is None:
        raise HTTPException(status_code=400, detail="Latitude and longitude or valid region_name required.")

    try:
        return client.fetch_timeseries(
            latitude=lat,
            longitude=lon,
            variables=req.variables,
            start_date=req.start_date,
            end_date=req.end_date,
        )
    except Exception as e:
        logger.error(f"[routes.gee] fetch_timeseries error: {e}")
        raise HTTPException(status_code=502, detail=f"GEE timeseries failed: {e}")


@router.post("/climate/timeseries")
async def get_gee_timeseries(req: GEETimeseriesRequest):
    """Direct point or centroid daily time series extraction from GEE."""
    result = await run_in_threadpool(_fetch_gee_timeseries_sync, req)
    return JSONResponse(content=result)


def _fetch_gee_tiles_sync(req: GEETileRequest) -> dict:
    credentials_key = sha256(f"{settings.GEE_PROJECT_ID}:{settings.GEE_SERVICE_ACCOUNT_EMAIL}".encode()).hexdigest()
    permission_key = f"gee_tiles_permission_denied:{credentials_key}"
    no_tiles = {
        "status": "error", "region_name": req.region_name, "variable": req.variable, "tile_url": "",
        "message": "Earth Engine map tiles are unavailable. Grid sampling can still be used.",
    }
    if _cache.get(permission_key):
        return no_tiles
    client = get_gee_client()
    if not client.is_available():
        raise HTTPException(status_code=503, detail="Google Earth Engine engine is unavailable.")

    # 1. Fast cache lookup for tile session Map IDs (90 min TTL)
    agg_mode = req.aggregation_mode or "mean"
    cache_key = (
        f"gee_tiles_v8:{req.region_name.strip().lower()}:{req.country_code}:"
        f"{req.admin_level}:{req.osm_id or ''}:{req.variable}:{req.start_date}:{req.end_date}:{agg_mode}:{req.vis_min!r}:{req.vis_max!r}"
    )
    cached_tile = _cache.get(cache_key)
    if cached_tile:
        logger.debug(f"[routes.gee] Cache HIT for tile URL: {cache_key}")
        return cached_tile

    boundary, _ = get_boundary(
        region_name=req.region_name,
        country_code=req.country_code,
        admin_level=req.admin_level,
        osm_id=req.osm_id,
        osm_type=req.osm_type,
        parent_chain=req.parent_chain or [],
    )
    if not boundary or not boundary.get("features"):
        raise HTTPException(status_code=404, detail=f"No boundary found for '{req.region_name}'.")

    try:
        image = build_boundary_climate_image(boundary, req.variable, req.start_date, req.end_date, agg_mode)
        visualization = vis_params(req.variable, custom_min=req.vis_min, custom_max=req.vis_max)
        tile_url = get_tile_url(image, visualization)
        palette = visualization["palette"]
        lower, upper = visualization["min"], visualization["max"]
        color_stops = [
            {
                "value": upper if index == len(palette) - 1 else lower + (upper - lower) * index / (len(palette) - 1),
                "color": f"#{color.lstrip('#')}",
            }
            for index, color in enumerate(palette)
        ]
        result = {
            "status": "ok",
            "region_name": req.region_name,
            "variable": req.variable,
            "tile_url": tile_url,
            "vis_min": req.vis_min,
            "vis_max": req.vis_max,
            "color_stops": color_stops,
        }
        # Cache for 90 minutes (GEE Map ID sessions are valid ~2 hours)
        _cache.set(cache_key, result, expire=5400)
        return result
    except Exception as e:
        message = str(e)
        if "earthengine.maps.create" in message and "denied" in message.casefold():
            logger.warning("Earth Engine tile creation denied (earthengine.maps.create). Falling back to grid samples.")
            _cache.set(permission_key, True, expire=300)
            return no_tiles
        logger.error(f"[routes.gee] Tile generation failed: {e}")
        raise HTTPException(status_code=502, detail="Earth Engine could not generate map tiles.") from e


@router.post("/climate/tiles")
async def get_gee_tiles(req: GEETileRequest):
    """Generates a dynamic XYZ tile URL for interactive Map raster layers."""
    result = await run_in_threadpool(_fetch_gee_tiles_sync, req)
    return JSONResponse(content=result)
