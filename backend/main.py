import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import asyncio
import unicodedata
from datetime import date
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")  # Enforce headless, non-GUI Agg backend for thread safety
import matplotlib.pyplot as plt

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Literal
import requests, logging
from contextlib import asynccontextmanager, contextmanager, suppress

from backend.config import settings
from backend.auth import SignedInAccount, require_account
from backend.agent.history import ChatHistory
from backend.models.map_scale import MapColorScale
from pymongo import AsyncMongoClient
from pymongo.errors import PyMongoError

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure agent generated figures storage directory exists
    try:
        settings.AGENT_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"Initialized agent generated figure storage at: {settings.AGENT_GENERATED_DIR}")
    except Exception as e:
        logger.warning(f"Could not initialize agent figure directory {settings.AGENT_GENERATED_DIR}: {e}")

    try:
        from tools.gee_climate import init_earth_engine
        init_earth_engine()
    except Exception as e:
        logger.warning(f"GEE initialization skipped: {e}")
    app.state.chat_history = None
    client = None
    figure_cleanup = None
    if settings.MONGODB_URI:
        try:
            client = AsyncMongoClient(settings.MONGODB_URI, tz_aware=True, timeoutMS=5_000)
            history = ChatHistory(client)
            app.state.chat_history = history
            figure_cleanup = asyncio.create_task(history.figures.maintain_expiry())
            await history.ensure_indexes()
        except (PyMongoError, ValueError) as exc:
            logger.error("Chat database initialization failed (%s)", type(exc).__name__)
    try:
        yield
    finally:
        if figure_cleanup is not None:
            figure_cleanup.cancel()
            with suppress(asyncio.CancelledError):
                await figure_cleanup
        if client is not None:
            await client.close()

app = FastAPI(title="TerraFlux API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS if settings.CORS_ORIGINS else ["http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Climate-Notice"],
)



from backend.routes.agent import router as agent_router
from backend.routes.agent_files import router as agent_files_router
from backend.routes.gee import router as gee_router

app.include_router(agent_router)
app.include_router(agent_files_router)
app.include_router(gee_router)


class BoundaryRequest(BaseModel):
    region_name:  str
    country_code: Optional[str] = "WLD"            # ISO alpha-3
    admin_level:  int   = 1
    clip:         bool  = True
    osm_id:       Optional[str] = None   # e.g. "357981" or "R357981"
    osm_type:     Optional[str] = None   # "relation", "way", "node"
    parent_chain: Optional[list[str]] = None


class ClimateRequest(BaseModel):
    # ── Location fields (mirrors BoundaryRequest) ─────────────────────────────
    region_name:  str
    country_code: str                    = "WLD"
    admin_level:  int                    = 1
    osm_id:       Optional[str]          = None
    osm_type:     Optional[str]          = None
    parent_chain: Optional[List[str]]    = []
    clip:         bool                   = True

    # ── Climate-specific fields ───────────────────────────────────────────────
    variable:     str                    = "temperature_2m_mean"
    start_date:   str                    = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date:     str                    = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    grid_size:    int                    = 5
    aggregation_mode: Optional[str]      = "mean"


class FigureRequest(BaseModel):
    figure_type:     str                    = "anomaly"
    region_name:     str
    country_code:    Optional[str]          = "WLD"
    admin_level:     int                    = 1
    osm_id:          Optional[str]          = None
    osm_type:        Optional[str]          = None
    parent_chain:    Optional[List[str]]    = []
    latitude:        Optional[float]        = None
    longitude:       Optional[float]        = None
    variable:        str                    = "temperature_2m_mean"
    start_year:      int                    = 1980
    end_year:        int                    = 2026
    start_date:      Optional[str]          = None
    end_date:        Optional[str]          = None
    grid_size:       Optional[int]          = None
    baseline_period: str                    = "1991-2020"
    preset:          str                    = "presentation_16_9"
    theme:           str                    = "publication_light"
    format:          str                    = "png"
    dpi:             int                    = Field(default=300, ge=1, le=600)
    vis_min:         Optional[float]        = None
    vis_max:         Optional[float]        = None
    climate_grid:    Optional[List[Dict[str, Any]]] = None
    aggregation_mode: Literal["mean", "max", "min"] = "mean"
    map_color_scale: MapColorScale | None = None
    map_layer: Literal["gee_tiles", "canvas_sampling"] | None = None


class ForecastRequest(BaseModel):
    region_name:     Optional[str]          = None
    latitude:        Optional[float]        = None
    longitude:       Optional[float]        = None
    forecast_days:   int                    = 7
    country_code:    Optional[str]          = "WLD"
    admin_level:     int                    = 1


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
async def readiness(request: Request):
    history = getattr(request.app.state, "chat_history", None)
    if history is not None:
        try:
            server = await history.client.admin.command("hello")
            if server.get("isWritablePrimary") and (server.get("setName") or server.get("msg") == "isdbgrid"):
                await history.ensure_indexes()
                return JSONResponse({"status": "ok"}, headers={"Cache-Control": "no-store"})
        except PyMongoError:
            pass
    return JSONResponse({"status": "unavailable"}, status_code=503, headers={"Cache-Control": "no-store"})


workspace = APIRouter(prefix="/api", dependencies=[Depends(require_account)])


@workspace.get("/search")
def search_regions(q: str = Query(..., min_length=2)):
    """
    Search any place at any level using Nominatim.
    Returns candidates with OSM IDs for precise boundary lookup.
    """
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": q, "format": "jsonv2", "limit": 10,
                    "addressdetails": 1, "extratags": 1},
            headers={"User-Agent": "ClimateMapAgent/1.0", "Accept-Language": "en"},
            timeout=12,
        )
        resp.raise_for_status()

        results = []
        seen    = set()

        for r in resp.json():
            display = r.get("display_name", "")
            key     = display[:80]
            if key in seen:
                continue
            seen.add(key)

            addr     = r.get("address", {})
            cc2      = addr.get("country_code", "").upper()
            cc3      = _a2_to_a3(cc2)
            otype    = r.get("type", "")
            cat      = r.get("category", "")
            extra    = r.get("extratags") or {}
            osm_type = r.get("osm_type", "")
            osm_id   = str(r.get("osm_id", ""))

            # Robust short name: name field → first part of display → fallback
            short = (r.get("name") or "").strip()
            if not short:
                short = display.split(",")[0].strip()
            if not short:
                short = display[:40]

            al_hint = _guess_level(otype, cat, addr, extra)

            place_name = (r.get("name") or "").strip().lower()
            parent_chain = []
            for key in ["county", "state", "country"]:
                val = addr.get(key)
                if val:
                    val_clean = val.strip()
                    if val_clean.lower() != place_name and val_clean not in parent_chain:
                        parent_chain.append(val_clean)

            results.append({
                "display_name":     display,
                "short_name":       short,
                "lat":              float(r["lat"]),
                "lon":              float(r["lon"]),
                "osm_type":        osm_type,
                "osm_id":          osm_id,
                "type":            otype,
                "category":        cat,
                "country":         addr.get("country", ""),
                "country_code_2":  cc2,
                "country_code_3":  cc3,
                "admin_level_hint": al_hint,
                "importance":      r.get("importance", 0),
                "parent_chain":    parent_chain,
            })

        results.sort(key=lambda x: -x["importance"])
        return {"results": results[:8]}

    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Search failed: {str(e)}")


from fastapi.concurrency import run_in_threadpool


def _generate_boundary_map_sync(req: BoundaryRequest) -> tuple[str, dict]:
    """Synchronous boundary pipeline executed in background thread pool."""
    from tools.boundary_tool import get_boundary
    from tools.map_builder import build_boundary_map

    region_name = (req.region_name or "").strip()
    if not region_name:
        raise HTTPException(status_code=400, detail="region_name is required.")

    boundary, notice = get_boundary(
        region_name=region_name,
        country_code=req.country_code or "WLD",
        admin_level=req.admin_level,
        osm_id=req.osm_id,
        osm_type=req.osm_type,
        parent_chain=req.parent_chain,
    )

    if not boundary or not boundary.get("features"):
        raise HTTPException(
            status_code=404,
            detail=notice or f"No boundary found for '{region_name}'."
        )

    html = build_boundary_map(
        boundary_geojson=boundary,
        region_name=region_name,
        notice=notice,
        clip=req.clip,
    )

    headers = {}
    if notice:
        headers["X-Boundary-Notice"] = notice

    return html, headers


def _generate_boundary_geojson_sync(req: BoundaryRequest) -> tuple[dict, dict]:
    """Synchronous boundary GeoJSON resolution pipeline executed in background thread pool."""
    from tools.boundary_tool import get_boundary, get_centroid
    import shapely.geometry

    region_name = (req.region_name or "").strip()
    if not region_name:
        raise HTTPException(status_code=400, detail="region_name is required.")

    boundary, notice, strategy = get_boundary(
        region_name=region_name,
        country_code=req.country_code or "WLD",
        admin_level=req.admin_level,
        osm_id=req.osm_id,
        osm_type=req.osm_type,
        parent_chain=req.parent_chain,
        return_strategy=True,
    )

    if not boundary or not boundary.get("features"):
        raise HTTPException(
            status_code=404,
            detail=notice or f"No boundary found for '{region_name}'."
        )

    c_lat, c_lon = get_centroid(boundary)

    bbox = None
    try:
        poly = shapely.geometry.shape(boundary["features"][0]["geometry"])
        bounds = poly.bounds  # (minx, miny, maxx, maxy) -> [minLon, minLat, maxLon, maxLat]
        bbox = [round(bounds[0], 6), round(bounds[1], 6), round(bounds[2], 6), round(bounds[3], 6)]
    except Exception:
        pass

    headers = {}
    if notice:
        headers["X-Boundary-Notice"] = notice

    result = {
        "status": "ok",
        "region_name": region_name,
        "admin_level": req.admin_level,
        "country_code": req.country_code,
        "centroid": {"lat": c_lat, "lon": c_lon},
        "bbox": bbox,
        "notice": notice,
        "strategy": strategy,
        "geojson": boundary,
    }
    return result, headers


def _generate_climate_map_sync(req: ClimateRequest) -> tuple[int, str | dict, dict]:
    """
    Synchronous climate pipeline executed in background worker thread pool:
      1. Resolve boundary polygon
      2. Sample climate grid clipped to polygon
      3. Render HeatMap + raster overlay Folium map
    Returns: (status_code, content, headers)
    """
    from tools.boundary_tool import get_boundary
    from tools.climate_tool  import sample_climate_grid
    from tools.map_builder   import build_climate_map

    region_name = (req.region_name or "").strip()
    if not region_name:
        return 400, {"status": "error", "message": "region_name is required."}, {}

    # ── Step 1: Resolve boundary ───────────────────────────────────────────────
    try:
        boundary, boundary_notice = get_boundary(
            region_name  = region_name,
            country_code = req.country_code or "WLD",
            admin_level  = req.admin_level,
            osm_id       = req.osm_id,
            osm_type     = req.osm_type,
            parent_chain = req.parent_chain or [],
        )
    except Exception as e:
        logger.error(f"/api/climate boundary step failed: {e}")
        return 502, {"status": "error", "message": f"Could not resolve boundary for '{region_name}': {str(e)}"}, {}

    if not boundary or not boundary.get("features"):
        return 404, {
            "status": "error",
            "message": f"No boundary polygon found for '{region_name}'. Cannot sample climate data without a boundary."
        }, {}

    # ── Step 2: Sample climate grid ────────────────────────────────────────────
    try:
        grid_size = req.grid_size or 5
        climate_results = sample_climate_grid(
            boundary_geojson = boundary,
            variables        = [req.variable],
            start_date       = req.start_date,
            end_date         = req.end_date,
            grid_size        = grid_size,
            region_id        = region_name.lower().replace(" ", "_"),
        )
    except Exception as e:
        logger.error(f"/api/climate grid step failed: {e}")
        return 502, {"status": "error", "message": f"Climate data fetch failed: {str(e)}"}, {}

    if climate_results.get("status") == "error":
        return 502, {
            "status": "error",
            "message": climate_results.get("message", "Climate sampling failed.")
        }, {}

    # ── Step 3: Build climate map ──────────────────────────────────────────────
    try:
        time_label = f"{req.start_date}  →  {req.end_date}"
        combined_notice = boundary_notice or climate_results.get("notice")

        html = build_climate_map(
            boundary_geojson = boundary,
            climate_results  = climate_results,
            variable         = req.variable,
            region_name      = region_name,
            time_label       = time_label,
            clip             = req.clip,
            notice           = combined_notice,
        )
    except Exception as e:
        logger.error(f"/api/climate render step failed: {e}")
        return 500, {"status": "error", "message": f"Map rendering failed: {str(e)}"}, {}

    headers = {}
    if combined_notice:
        headers["X-Climate-Notice"] = combined_notice

    return 200, html, headers


def _generate_climate_data_sync(req: ClimateRequest) -> tuple[int, dict, dict]:
    """
    Synchronous climate sampling pipeline returning structured JSON data for WebGIS:
      1. Resolve boundary polygon
      2. Sample climate grid clipped to polygon
      3. Compute telemetry stats and return points + aggregated metrics
    """
    from tools.boundary_tool import get_boundary
    import numpy as np

    region_name = (req.region_name or "").strip()
    if not region_name:
        return 400, {"status": "error", "message": "region_name is required."}, {}

    try:
        boundary, boundary_notice = get_boundary(
            region_name=region_name,
            country_code=req.country_code or "WLD",
            admin_level=req.admin_level,
            osm_id=req.osm_id,
            osm_type=req.osm_type,
            parent_chain=req.parent_chain or [],
        )
    except Exception as e:
        logger.error(f"/api/climate/data boundary step failed: {e}")
        return 502, {"status": "error", "message": f"Could not resolve boundary for '{region_name}': {str(e)}"}, {}

    if not boundary or not boundary.get("features"):
        return 404, {
            "status": "error",
            "message": f"No boundary polygon found for '{region_name}'."
        }, {}

    from tools.climate_router import get_routing_decision, route_spatial_grid

    # Validate multi-decadal compatibility
    decision = get_routing_decision(req.start_date, req.end_date, [req.variable])
    if decision.get("engine") == "unsupported":
        return 400, {
            "status": "error",
            "message": decision.get("reason", "Variable unsupported for multi-decadal query.")
        }, {}

    try:
        grid_size = req.grid_size or 8
        agg_mode = req.aggregation_mode or "mean"
        climate_results = route_spatial_grid(
            boundary_geojson=boundary,
            variables=[req.variable],
            start_date=req.start_date,
            end_date=req.end_date,
            grid_size=grid_size,
            region_id=region_name.lower().replace(" ", "_"),
            aggregation_mode=agg_mode,
        )
    except Exception as e:
        logger.error(f"/api/climate/data grid step failed: {e}")
        return 502, {"status": "error", "message": f"Climate data fetch failed: {str(e)}"}, {}

    if climate_results.get("status") == "error":
        return 502, {
            "status": "error",
            "message": climate_results.get("message", "Climate sampling failed.")
        }, {}

    combined_notice = boundary_notice or climate_results.get("notice")
    headers = {}
    if combined_notice:
        headers["X-Climate-Notice"] = combined_notice

    # If already in ClimateGridResponse format (from GEE), return directly with region_name and notice
    if "stats" in climate_results and "points" in climate_results:
        climate_results["region_name"] = region_name
        climate_results["aggregation_mode"] = agg_mode
        if combined_notice:
            climate_results["notice"] = combined_notice
        return 200, climate_results, headers

    # Transform raw Open-Meteo points to clean frontend format
    raw_points = climate_results.get("point_results") or climate_results.get("points") or []
    points = []
    values_list = []

    unit_str = climate_results.get("aggregated", {}).get(req.variable, {}).get("unit", "°C")

    for idx, p in enumerate(raw_points):
        val = p.get("values", {}).get(req.variable)
        if val is None or not np.isfinite(val):
            continue
        values_list.append(val)

        loc = p.get("location") or {}
        place_name = loc.get("place_name") or loc.get("name") or f"Station #{idx+1}"

        points.append({
            "id": f"pt_{idx}_{p.get('lat')}_{p.get('lon')}",
            "lat": p.get("lat"),
            "lon": p.get("lon"),
            "elevation_m": p.get("elevation") or 0,
            "place_name": place_name,
            "value": val,
            "unit": unit_str,
        })

    if not values_list:
        return 502, {"status": "error", "message": "No usable climate samples for this selection."}, {}

    stats = {
        "mean": round(float(np.mean(values_list)), 3),
        "min": round(float(np.min(values_list)), 3),
        "max": round(float(np.max(values_list)), 3),
        "std": round(float(np.std(values_list)), 3),
        "p10": round(float(np.percentile(values_list, 10)), 2),
        "p90": round(float(np.percentile(values_list, 90)), 2),
    }

    response_data = {
        "status": "ok",
        "region_name": region_name,
        "variable": req.variable,
        "aggregation_mode": agg_mode,
        "start_date": req.start_date,
        "end_date": req.end_date,
        "grid_size": grid_size,
        "points_sampled": len(points),
        "points": points,
        "stats": stats,
        "notice": combined_notice,
    }

    return 200, response_data, headers


@contextmanager
def _prepare_figure_and_render_sync(req: FigureRequest):
    """Synchronous figure rendering pipeline executed in background thread pool."""
    from tools.boundary_tool import get_boundary, get_centroid
    from backend.visualization import render_figure_by_type
    from backend.visualization.common.export import MATPLOTLIB_RENDER_LOCK
    from backend.visualization.data import ClimateBaselineError

    is_map = req.figure_type in {"spatial_map", "temperature_map", "precipitation_map", "anomaly_map"}
    map_layer = req.map_layer if is_map else None

    region_name = (req.region_name or "").strip()
    if not region_name:
        raise HTTPException(status_code=400, detail="region_name is required.")

    boundary = None
    lat = req.latitude
    lon = req.longitude

    clean_osm_id = (req.osm_id or "").strip() or None
    clean_osm_type = (req.osm_type or "").strip() or None

    if lat is None or lon is None or is_map:
        try:
            boundary, _ = get_boundary(
                region_name=region_name,
                country_code=req.country_code or "WLD",
                admin_level=req.admin_level,
                osm_id=clean_osm_id,
                osm_type=clean_osm_type,
                parent_chain=req.parent_chain or [],
            )
            if boundary and boundary.get("features"):
                c_lat, c_lon = get_centroid(boundary)
                if lat is None:
                    lat = c_lat
                if lon is None:
                    lon = c_lon
        except Exception as e:
            logger.warning(f"Boundary retrieval warning during figure generation: {e}")

    if lat is None or lon is None:
        lat = 30.3753
        lon = 69.3451

    climate_grid = None
    surface = None
    prepared_map_geometry = None
    start_d = req.start_date or f"{req.start_year}-01-01"
    end_d = req.end_date or f"{req.end_year}-12-31"
    if map_layer:
        try:
            start, end = date.fromisoformat(start_d), date.fromisoformat(end_d)
            if start > end:
                raise ValueError("Invalid date order")
            start_d, end_d = start.isoformat(), end.isoformat()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="A valid map date range is required.") from exc
    else:
        from tools.openmeteo_client import clamp_historical_date
        from tools.climate_router import get_routing_decision

        start_d, end_d = clamp_historical_date(start_d, end_d)
        decision = get_routing_decision(start_d, end_d, [req.variable])
        if decision.get("engine") == "unsupported":
            raise HTTPException(status_code=400, detail=decision.get("reason", "Variable unsupported for multi-decadal query."))

    if is_map or (req.start_date and req.end_date):
        start, end = date.fromisoformat(start_d), date.fromisoformat(end_d)
        time_label = f"{start.day} {start:%b %Y} — {end.day} {end:%b %Y}" if is_map else f"{start_d}  →  {end_d}"
    else:
        time_label = f"{req.start_year}–{req.end_year}" if req.start_year != req.end_year else f"{req.start_year}"

    if map_layer:
        from backend.tools.map_surface import (
            PreparedMapGeometry,
            boundary_geometry,
            interpolate_canvas_samples,
            mainland_view,
        )

        geometry = boundary_geometry(boundary or {})
        if geometry.is_empty:
            raise HTTPException(status_code=422, detail="The selected map boundary is unavailable. Reload the map and try again.")
        view = mainland_view(geometry)
        prepared_map_geometry = PreparedMapGeometry(geometry=geometry, view=view)
        if map_layer == "gee_tiles":
            from tools.gee_climate import fetch_map_surface

            try:
                surface = fetch_map_surface(boundary, view.bounds, req.variable, start_d, end_d, req.aggregation_mode)
            except Exception as exc:
                logger.warning("Earth Engine saved map surface failed", exc_info=True)
                raise HTTPException(status_code=503, detail="The Earth Engine map layer could not be retrieved. Try saving the map again.") from exc
        else:
            climate_grid = req.climate_grid or []
            try:
                surface = interpolate_canvas_samples(view, climate_grid)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="The selected map has insufficient samples. Reload the climate layer and try again.") from exc
    elif is_map:
        if req.climate_grid and len(req.climate_grid) >= 3:
            logger.info(f"Re-using client-provided climate_grid points ({len(req.climate_grid)} points) for spatial map figure.")
            climate_grid = req.climate_grid
        elif boundary and boundary.get("features"):
            try:
                from tools.climate_tool import sample_climate_grid
                gsize = min(req.grid_size or 5, 5)
                res = sample_climate_grid(
                    boundary_geojson=boundary,
                    variables=[req.variable],
                    start_date=start_d,
                    end_date=end_d,
                    grid_size=gsize,
                    region_id=region_name.lower().replace(" ", "_"),
                    aggregation_mode=req.aggregation_mode,
                    isolate_variables=True,
                )
                climate_grid = res.get("point_results") or res.get("points") or []
            except Exception as e:
                logger.warning(f"Spatial map grid sample warning: {e}")
                climate_grid = None
        else:
            climate_grid = None

        if not climate_grid or len(climate_grid) < 3:
            raise HTTPException(
                status_code=422,
                detail="Climate data could not be retrieved for this region and date range. Please verify the date selection or retry."
            )


    if req.baseline_period and req.figure_type in ["anomaly", "heatmap"]:
        time_label += f" (Baseline: {req.baseline_period})"

    meta = {
        "region_name": region_name,
        "figure_type": req.figure_type,
        "variable": req.variable,
        "start_year": req.start_year,
        "end_year": req.end_year,
        "baseline_period": req.baseline_period,
        "preset": req.preset,
    }
    if is_map:
        meta.update(start_date=start_d, end_date=end_d, map_layer=map_layer)
    with MATPLOTLIB_RENDER_LOCK:
        try:
            fig = render_figure_by_type(
                figure_type=req.figure_type,
                region_name=region_name,
                latitude=lat,
                longitude=lon,
                variable=req.variable,
                start_year=req.start_year,
                end_year=req.end_year,
                baseline_period=req.baseline_period,
                preset=req.preset,
                theme=req.theme,
                boundary_geojson=boundary,
                climate_grid=climate_grid,
                admin_level=req.admin_level,
                time_label=time_label,
                vmin=req.vis_min,
                vmax=req.vis_max,
                map_color_scale=req.map_color_scale,
                map_surface=surface,
                aggregation_mode=req.aggregation_mode,
                prepared_map_geometry=prepared_map_geometry,
            )
        except ClimateBaselineError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            yield fig, meta
        finally:
            plt.close(fig)


@workspace.get("/figure/catalog")
def get_figure_catalog():
    """Returns the visual figure catalog, presets, variables, and baseline options."""
    from backend.visualization import get_catalog
    return get_catalog()


@workspace.post("/figure/preview")
async def preview_figure(req: FigureRequest):
    """Generates a fast base64 preview image for Figure Builder UI."""
    from backend.visualization import export_figure_to_base64

    def _task():
        with _prepare_figure_and_render_sync(req) as (fig, meta):
            b64 = export_figure_to_base64(fig, format_type="png", dpi=140)
            return {"status": "success", "image_base64": b64, "metadata": meta}

    result = await run_in_threadpool(_task)
    return JSONResponse(content=result)


@workspace.post("/figure/export")
async def export_figure(req: FigureRequest):
    """Generates and streams the publication-grade file (PNG, SVG, PDF)."""
    from backend.visualization import export_figure_to_buffer

    def _task():
        fmt = (req.format or "png").lower().strip()
        # Enforce format policy: Charts support PNG and PDF; Maps support PNG, SVG, PDF
        if req.figure_type not in ["spatial_map", "temperature_map", "precipitation_map", "anomaly_map"]:
            if fmt not in ["png", "pdf"]:
                fmt = "pdf"
        else:
            if fmt not in ["png", "svg", "pdf"]:
                fmt = "png"

        with _prepare_figure_and_render_sync(req) as (fig, meta):
            buf = export_figure_to_buffer(fig, format_type=fmt, dpi=req.dpi)
            return buf.getvalue(), fmt, meta

    content_bytes, fmt, meta = await run_in_threadpool(_task)

    def filename_part(value: str, fallback: str) -> str:
        normalized = unicodedata.normalize("NFC", value)
        return "".join(
            char if char.isalnum() or char in "_-" or unicodedata.category(char).startswith("M") else "_"
            for char in normalized
        ).strip("_-") or fallback

    region = filename_part(req.region_name, "Region")
    figure_type = filename_part(req.figure_type, "figure")
    ascii_region = unicodedata.normalize("NFKD", region).encode("ascii", "ignore").decode().strip("_-") or "Region"
    ascii_type = unicodedata.normalize("NFKD", figure_type).encode("ascii", "ignore").decode().strip("_-") or "figure"
    suffix = f"_{req.start_year}_{req.end_year}.{fmt}"
    filename = f"TerraFlux_{region}_{figure_type}{suffix}"
    ascii_filename = f"TerraFlux_{ascii_region}_{ascii_type}{suffix}"
    disposition = f'attachment; filename="{ascii_filename}"'
    if filename != ascii_filename:
        disposition += f"; filename*=UTF-8''{quote(filename, safe='')}"

    media_map = {
        "pdf": "application/pdf",
        "png": "image/png",
        "svg": "image/svg+xml",
    }
    media_type = media_map.get(fmt, "application/octet-stream")

    return Response(
        content=content_bytes,
        media_type=media_type,
        headers={"Content-Disposition": disposition}
    )


@workspace.post("/boundary")
async def get_boundary_map(req: BoundaryRequest):
    """Fetch precise boundary polygon and return Folium map HTML (non-blocking)."""
    html, headers = await run_in_threadpool(_generate_boundary_map_sync, req)
    return HTMLResponse(content=html, headers=headers)


@workspace.post("/boundary/geojson")
async def get_boundary_geojson(req: BoundaryRequest):
    """Fetch precise boundary polygon and return structured GeoJSON (non-blocking)."""
    result, headers = await run_in_threadpool(_generate_boundary_geojson_sync, req)
    return JSONResponse(content=result, headers=headers)


@workspace.post("/climate")
async def get_climate_map(req: ClimateRequest):
    """Full climate pipeline executed in background thread pool (non-blocking)."""
    status_code, content, headers = await run_in_threadpool(_generate_climate_map_sync, req)
    if isinstance(content, dict):
        return JSONResponse(status_code=status_code, content=content, headers=headers)
    return HTMLResponse(status_code=status_code, content=content, headers=headers)


@workspace.post("/climate/data")
async def get_climate_data(req: ClimateRequest):
    """Full climate sampling data pipeline returning structured JSON points and statistics (non-blocking)."""
    status_code, content, headers = await run_in_threadpool(_generate_climate_data_sync, req)
    return JSONResponse(status_code=status_code, content=content, headers=headers)


@workspace.post("/weather/forecast")
async def get_weather_forecast_endpoint(req: ForecastRequest):
    """Fetch live weather and 7-day weather prediction (non-blocking)."""
    from backend.tools.agent_tools.get_weather_forecast import get_weather_forecast
    from backend.tools.openmeteo_client import get_openmeteo_client

    if req.region_name and req.region_name.strip():
        def _task():
            return get_weather_forecast(
                region_name=req.region_name.strip(),
                forecast_days=req.forecast_days,
                country_code=req.country_code or "WLD",
                admin_level=req.admin_level,
            )
        result = await run_in_threadpool(_task)
        if result.get("status") == "error":
            return JSONResponse(status_code=400, content=result)
        return JSONResponse(content=result)

    if req.latitude is not None and req.longitude is not None:
        def _point_task():
            client = get_openmeteo_client()
            data = client.fetch_weather_forecast(req.latitude, req.longitude, req.forecast_days)
            return {
                "status": "ok",
                "action": "weather_forecast",
                "region_name": f"{req.latitude:.2f}°N, {req.longitude:.2f}°E",
                "lat": req.latitude,
                "lon": req.longitude,
                **data,
            }
        result = await run_in_threadpool(_point_task)
        return JSONResponse(content=result)

    return JSONResponse(status_code=400, content={"status": "error", "message": "region_name or latitude/longitude required"})


app.include_router(workspace)


@app.get("/api/auth/me")
def get_account(account: SignedInAccount):
    return {"uid": account.uid, "email": account.email}


@app.middleware("http")
async def disable_api_caching(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(PyMongoError)
async def database_unavailable(request: Request, exc: PyMongoError):
    logger.error("Chat database operation failed (%s)", type(exc).__name__)
    return JSONResponse({"detail": "Saved chats are temporarily unavailable."}, status_code=503,
                        headers={"Cache-Control": "no-store"})


# ── Frontend Static Distribution (Production) ────────────────────────────────
frontend_dist = getattr(settings, "FRONTEND_DIST_DIR", None)
frontend_index = (frontend_dist / "index.html") if frontend_dist else None
frontend_assets = (frontend_dist / "assets") if frontend_dist else None

if frontend_assets and frontend_assets.exists() and frontend_assets.is_dir():
    app.mount("/assets", StaticFiles(directory=str(frontend_assets)), name="frontend_assets")

@app.get("/")
def serve_root():
    if frontend_index and frontend_index.exists() and frontend_index.is_file():
        return FileResponse(str(frontend_index))
    return {
        "name": "TerraFlux API",
        "status": "online",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }

KNOWN_SPA_ROUTES = {"", "app", "home", "map", "studio", "explore", "guide", "faq"}


@app.get("/{full_path:path}", include_in_schema=False)
def spa_fallback(full_path: str):
    clean_path = full_path.strip().lstrip("/")
    root_segment = clean_path.split("/", 1)[0].lower()
    if frontend_dist is None or root_segment in {"api", "health", "ready", "docs", "openapi.json", "redoc"} or ".." in clean_path:
        raise HTTPException(status_code=404, detail="Not found")

    possible_file = (frontend_dist / clean_path).resolve()
    if possible_file.is_relative_to(frontend_dist.resolve()) and possible_file.is_file():
        return FileResponse(str(possible_file))
    if root_segment in KNOWN_SPA_ROUTES and frontend_index and frontend_index.is_file():
        return FileResponse(str(frontend_index))

    raise HTTPException(status_code=404, detail="Not found")



# ── Helpers ────────────────────────────────────────────────────────────────────

def _guess_level(otype, cat, addr, extra) -> int:
    """Guess best admin level from OSM metadata."""
    osm_al = (extra or {}).get("admin_level", "")
    if osm_al:
        try:
            al = int(osm_al)
            if al <= 2:  return 0
            if al <= 4:  return 1
            if al <= 7:  return 2
            return 3
        except ValueError:
            pass
    if otype == "country":                                    return 0
    if otype in ("state","province","region","county"):       return 1
    if otype in ("district","subdistrict"):                   return 2
    if otype in ("city","town","village","suburb",
                 "quarter","neighbourhood","residential"):    return 3
    if "state" in addr:   return 1
    if "county" in addr:  return 2
    return 2


_A2_A3 = {
    "AF":"AFG","AL":"ALB","DZ":"DZA","AR":"ARG","AU":"AUS","AT":"AUT",
    "AZ":"AZE","BD":"BGD","BE":"BEL","BR":"BRA","BG":"BGR","KH":"KHM",
    "CA":"CAN","CN":"CHN","CO":"COL","HR":"HRV","CZ":"CZE","DK":"DNK",
    "EG":"EGY","ET":"ETH","FI":"FIN","FR":"FRA","DE":"DEU","GH":"GHA",
    "GR":"GRC","HU":"HUN","IN":"IND","ID":"IDN","IR":"IRN","IQ":"IRQ",
    "IE":"IRL","IL":"ISR","IT":"ITA","JP":"JPN","JO":"JOR","KZ":"KAZ",
    "KE":"KEN","KP":"PRK","KR":"KOR","KW":"KWT","LB":"LBN","LY":"LBY",
    "MY":"MYS","MX":"MEX","MA":"MAR","MM":"MMR","NP":"NPL","NL":"NLD",
    "NZ":"NZL","NG":"NGA","NO":"NOR","PK":"PAK","PE":"PER","PH":"PHL",
    "PL":"POL","PT":"PRT","QA":"QAT","RO":"ROU","RU":"RUS","SA":"SAU",
    "SN":"SEN","ZA":"ZAF","ES":"ESP","LK":"LKA","SD":"SDN","SE":"SWE",
    "CH":"CHE","SY":"SYR","TW":"TWN","TZ":"TZA","TH":"THA","TN":"TUN",
    "TR":"TUR","UG":"UGA","UA":"UKR","AE":"ARE","GB":"GBR","US":"USA",
    "UZ":"UZB","VN":"VNM","YE":"YEM","ZM":"ZMB","ZW":"ZWE",
}
def _a2_to_a3(cc2): return _A2_A3.get(cc2.upper(), cc2)
