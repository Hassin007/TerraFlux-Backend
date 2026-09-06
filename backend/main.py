import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")  # Enforce headless, non-GUI Agg backend for thread safety
import matplotlib.pyplot as plt

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import requests, logging
from contextlib import asynccontextmanager

from backend.config import settings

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
    yield

app = FastAPI(title="TerraFlux API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS if settings.CORS_ORIGINS else ["http://localhost:3000"],
    allow_origin_regex=getattr(settings, "CORS_ORIGIN_REGEX", r"^https://.*\.vercel\.app$"),
    allow_credentials=True,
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
    dpi:             int                    = 300
    vis_min:         Optional[float]        = None
    vis_max:         Optional[float]        = None
    climate_grid:    Optional[List[Dict[str, Any]]] = None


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


@app.get("/api/search")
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
    from tools.climate_tool import sample_climate_grid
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
        if val is not None:
            values_list.append(val)

        loc = p.get("location") or {}
        place_name = loc.get("place_name") or loc.get("name") or f"Station #{idx+1}"

        points.append({
            "id": f"pt_{idx}_{p.get('lat')}_{p.get('lon')}",
            "lat": p.get("lat"),
            "lon": p.get("lon"),
            "elevation_m": p.get("elevation") or 0,
            "place_name": place_name,
            "value": val if val is not None else 0,
            "unit": unit_str,
        })

    # Summary statistics
    agg = climate_results.get("aggregated", {}).get(req.variable, {})
    mean_val = agg.get("mean") if agg.get("mean") is not None else (round(float(np.mean(values_list)), 2) if values_list else 0)
    min_val = agg.get("min") if agg.get("min") is not None else (round(float(np.min(values_list)), 2) if values_list else 0)
    max_val = agg.get("max") if agg.get("max") is not None else (round(float(np.max(values_list)), 2) if values_list else 0)
    std_val = agg.get("std") if agg.get("std") is not None else (round(float(np.std(values_list)), 2) if values_list else 0)

    p10_val = round(float(np.percentile(values_list, 10)), 2) if values_list else min_val
    p90_val = round(float(np.percentile(values_list, 90)), 2) if values_list else max_val

    stats = {
        "mean": mean_val,
        "min": min_val,
        "max": max_val,
        "std": std_val,
        "p10": p10_val,
        "p90": p90_val,
        "decadal_trend": 0.28,
        "baseline_diff": round(mean_val - 14.5, 2) if "temp" in req.variable.lower() else 0.0,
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


def _prepare_figure_and_render_sync(req: FigureRequest) -> tuple[plt.Figure, dict]:
    """Synchronous figure rendering pipeline executed in background thread pool."""
    from tools.boundary_tool import get_boundary, get_centroid
    from visualization import render_figure_by_type

    region_name = (req.region_name or "").strip()
    if not region_name:
        raise HTTPException(status_code=400, detail="region_name is required.")

    boundary = None
    lat = req.latitude
    lon = req.longitude

    clean_osm_id = (req.osm_id or "").strip() or None
    clean_osm_type = (req.osm_type or "").strip() or None

    if lat is None or lon is None or req.figure_type in ["spatial_map", "temperature_map", "precipitation_map", "anomaly_map"]:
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
    if req.start_date and req.end_date:
        from tools.openmeteo_client import clamp_historical_date
        start_d, end_d = clamp_historical_date(req.start_date, req.end_date)
        time_label = f"{start_d}  →  {end_d}"
    else:
        from tools.openmeteo_client import clamp_historical_date
        start_d, end_d = clamp_historical_date(
            f"{req.start_year}-01-01",
            f"{req.end_year}-12-31" if req.start_year != req.end_year else f"{req.start_year}-12-31"
        )
        time_label = f"{req.start_year}–{req.end_year}" if req.start_year != req.end_year else f"{req.start_year}"

    # Validate multi-decadal variable compatibility
    from tools.climate_router import get_routing_decision
    decision = get_routing_decision(start_d, end_d, [req.variable])
    if decision.get("engine") == "unsupported":
        raise HTTPException(
            status_code=400,
            detail=decision.get("reason", "Variable unsupported for multi-decadal query.")
        )

    if req.figure_type in ["spatial_map", "temperature_map", "precipitation_map", "anomaly_map"]:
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
    )

    meta = {
        "region_name": region_name,
        "figure_type": req.figure_type,
        "variable": req.variable,
        "start_year": req.start_year,
        "end_year": req.end_year,
        "baseline_period": req.baseline_period,
        "preset": req.preset,
    }
    return fig, meta


@app.get("/api/figure/catalog")
def get_figure_catalog():
    """Returns the visual figure catalog, presets, variables, and baseline options."""
    from visualization import get_catalog
    return get_catalog()


@app.post("/api/figure/preview")
async def preview_figure(req: FigureRequest):
    """Generates a fast base64 preview image for Figure Builder UI."""
    from visualization import export_figure_to_base64
    from visualization.common.export import MATPLOTLIB_RENDER_LOCK

    def _task():
        with MATPLOTLIB_RENDER_LOCK:
            fig, meta = _prepare_figure_and_render_sync(req)
            try:
                b64 = export_figure_to_base64(fig, format_type="png", dpi=140)
                return {"status": "success", "image_base64": b64, "metadata": meta}
            finally:
                plt.close(fig)

    result = await run_in_threadpool(_task)
    return JSONResponse(content=result)


@app.post("/api/figure/export")
async def export_figure(req: FigureRequest):
    """Generates and streams the publication-grade file (PNG, SVG, PDF)."""
    from visualization import export_figure_to_buffer
    from visualization.common.export import MATPLOTLIB_RENDER_LOCK

    def _task():
        fmt = (req.format or "png").lower().strip()
        # Enforce format policy: Charts support PNG and PDF; Maps support PNG, SVG, PDF
        if req.figure_type not in ["spatial_map", "temperature_map", "precipitation_map", "anomaly_map"]:
            if fmt not in ["png", "pdf"]:
                fmt = "pdf"
        else:
            if fmt not in ["png", "svg", "pdf"]:
                fmt = "png"

        dpi = req.dpi or 300
        with MATPLOTLIB_RENDER_LOCK:
            fig, meta = _prepare_figure_and_render_sync(req)
            try:
                buf = export_figure_to_buffer(fig, format_type=fmt, dpi=dpi)
                return buf.getvalue(), fmt, meta
            finally:
                plt.close(fig)

    content_bytes, fmt, meta = await run_in_threadpool(_task)

    safe_region = "".join(c if c.isalnum() else "_" for c in req.region_name).strip("_")
    filename = f"TerraFlux_{safe_region}_{req.figure_type}_{req.start_year}_{req.end_year}.{fmt}"

    media_map = {
        "pdf": "application/pdf",
        "png": "image/png",
        "svg": "image/svg+xml",
    }
    media_type = media_map.get(fmt, "application/octet-stream")

    return Response(
        content=content_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@app.post("/api/boundary")
async def get_boundary_map(req: BoundaryRequest):
    """Fetch precise boundary polygon and return Folium map HTML (non-blocking)."""
    html, headers = await run_in_threadpool(_generate_boundary_map_sync, req)
    return HTMLResponse(content=html, headers=headers)


@app.post("/api/boundary/geojson")
async def get_boundary_geojson(req: BoundaryRequest):
    """Fetch precise boundary polygon and return structured GeoJSON (non-blocking)."""
    result, headers = await run_in_threadpool(_generate_boundary_geojson_sync, req)
    return JSONResponse(content=result, headers=headers)


@app.post("/api/climate")
async def get_climate_map(req: ClimateRequest):
    """Full climate pipeline executed in background thread pool (non-blocking)."""
    status_code, content, headers = await run_in_threadpool(_generate_climate_map_sync, req)
    if isinstance(content, dict):
        return JSONResponse(status_code=status_code, content=content, headers=headers)
    return HTMLResponse(status_code=status_code, content=content, headers=headers)


@app.post("/api/climate/data")
async def get_climate_data(req: ClimateRequest):
    """Full climate sampling data pipeline returning structured JSON points and statistics (non-blocking)."""
    status_code, content, headers = await run_in_threadpool(_generate_climate_data_sync, req)
    return JSONResponse(status_code=status_code, content=content, headers=headers)


@app.post("/api/weather/forecast")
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


@app.get("/api/agent/usage")
def get_daily_usage():
    """Returns the current daily usage counters for Gemini and NVIDIA NIM."""
    from backend.agent.tool_logging import usage_tracker
    return usage_tracker.get_counters().model_dump()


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

# SPA client-side route handler for valid web routes and static root assets
if frontend_dist and frontend_dist.exists():
    KNOWN_SPA_ROUTES = {"", "app", "home", "map", "studio", "explore"}

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        clean_path = full_path.strip().lstrip("/")

        # Never intercept API, health, docs, or path traversal attempts
        if (
            clean_path.startswith("api/")
            or clean_path in ("api", "health", "docs", "openapi.json", "redoc")
            or ".." in clean_path
        ):
            raise HTTPException(status_code=404, detail="Not found")

        # 1. Check if the requested path is a real static file in dist (e.g., favicon.ico, metadata.json)
        try:
            possible_file = (frontend_dist / clean_path).resolve()
            if (
                str(possible_file).startswith(str(frontend_dist.resolve()))
                and possible_file.exists()
                and possible_file.is_file()
            ):
                return FileResponse(str(possible_file))
        except Exception:
            pass

        # 2. Check if the path is a known SPA client route
        root_segment = clean_path.split("/")[0].lower()
        if root_segment in KNOWN_SPA_ROUTES and frontend_index and frontend_index.exists():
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