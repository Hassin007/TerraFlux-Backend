import folium, json
import logging
import leafmap.foliumap as leafmap
from folium.plugins import MiniMap, MousePosition, MarkerCluster
from branca.element import Element, Figure
from tools.boundary_tool import get_centroid, _extract_coords
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
import colorsys
import io
import base64
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
from matplotlib.path import Path as MplPath
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)



# ── AccuWeather-Style Fixed Multi-Stop Color Scales ───────────────────────────

VARIABLE_COLOR_SCALES = {
    "temperature_2m_mean": {
        "stops": [
            (-45, "#4a00e0"),   # deep polar purple
            (-25, "#00d2ff"),   # arctic cyan
            (-10, "#00f2fe"),   # ice blue
            (  0, "#4facfe"),   # freezing blue
            ( 10, "#43e97b"),   # cool green
            ( 20, "#ffeb3b"),   # mild yellow
            ( 28, "#ff9800"),   # warm orange
            ( 35, "#ff5722"),   # hot red-orange
            ( 42, "#e91e63"),   # very hot magenta
            ( 54, "#6b0000"),   # extreme heat crimson
        ],
        "label": "Mean Temp",
        "unit":  "°C",
        "aggregation": "mean",
        "decimals": 0,
    },
    "temperature_2m_max": {
        "stops": [
            (-45, "#4a00e0"), (-25, "#00d2ff"), (-10, "#00f2fe"),
            (  0, "#4facfe"), ( 10, "#43e97b"), ( 20, "#ffeb3b"),
            ( 28, "#ff9800"), ( 35, "#ff5722"), ( 42, "#e91e63"),
            ( 54, "#6b0000"),
        ],
        "label": "Max Temp",
        "unit":  "°C",
        "aggregation": "mean",
        "decimals": 0,
    },
    "temperature_2m_min": {
        "stops": [
            (-45, "#4a00e0"), (-25, "#00d2ff"), (-10, "#00f2fe"),
            (  0, "#4facfe"), ( 10, "#43e97b"), ( 20, "#ffeb3b"),
            ( 28, "#ff9800"), ( 35, "#ff5722"), ( 42, "#e91e63"),
            ( 54, "#6b0000"),
        ],
        "label": "Min Temp",
        "unit":  "°C",
        "aggregation": "mean",
        "decimals": 0,
    },
    "precipitation_sum": {
        "stops": [
            (  0, "#70d6ff"),   # light cyan — trace rain
            ( 10, "#0077b6"),   # vibrant blue — light rain
            ( 30, "#00b4d8"),   # cyan-green
            ( 60, "#38b000"),   # emerald green — moderate rain
            (120, "#ffb703"),   # bright yellow — heavy rain
            (250, "#fb8500"),   # orange — downpour
            (450, "#e63946"),   # crimson red — deluge
            (700, "#7209b7"),   # deep purple — extreme monsoon
        ],
        "label": "Precipitation",
        "unit":  "mm",
        "aggregation": "sum",
        "decimals": 1,
    },
    "wind_speed_10m_max": {
        "stops": [
            (  0, "#2c3e50"), ( 10, "#3498db"), ( 25, "#1abc9c"),
            ( 45, "#f1c40f"), ( 65, "#e67e22"), ( 90, "#e74c3c"),
            (120, "#8e44ad"),
        ],
        "label": "Wind Speed",
        "unit":  "km/h",
        "aggregation": "mean",
        "decimals": 1,
    },
    "relative_humidity_2m_mean": {
        "stops": [
            (  0, "#f39c12"), ( 25, "#e67e22"), ( 50, "#3498db"),
            ( 75, "#2980b9"), (100, "#16a085"),
        ],
        "label": "Humidity",
        "unit":  "%",
        "aggregation": "mean",
        "decimals": 0,
    },
    "cloud_cover_mean": {
        "stops": [
            (  0, "#2166ac"), ( 25, "#67a9cf"), ( 50, "#d1e5f0"),
            ( 75, "#f7f7f7"), (100, "#ffffff"),
        ],
        "label": "Cloud Cover",
        "unit":  "%",
        "aggregation": "mean",
        "decimals": 0,
    },
    "shortwave_radiation_sum": {
        "stops": [
            (  0, "#ffffcc"), (  8, "#fed976"), ( 16, "#fd8d3c"),
            ( 24, "#e31a1c"), ( 32, "#800026"),
        ],
        "label": "Solar Rad.",
        "unit":  "MJ/m²",
        "aggregation": "sum",
        "decimals": 1,
    },
    "snow_depth_max": {
        "stops": [
            (  0, "#f7fbff"), ( 10, "#c6dbef"), ( 30, "#6baed6"),
            ( 60, "#2171b5"), (100, "#084594"),
        ],
        "label": "Snow Depth",
        "unit":  "cm",
        "aggregation": "mean",
        "decimals": 1,
    },
    "snowfall_sum": {
        "stops": [
            (  0, "#70d6ff"),   # trace / dusting
            (  5, "#a0c4ff"),   # light snowfall
            ( 15, "#6baed6"),   # moderate snowfall
            ( 30, "#2171b5"),   # heavy snowfall
            ( 60, "#084594"),   # major blizzard
            (120, "#4a1486"),   # extreme snowfall
        ],
        "label": "Snowfall",
        "unit":  "cm",
        "aggregation": "sum",
        "decimals": 1,
    },
    "soil_moisture_0_to_7cm_mean": {
        "stops": [
            (0.0, "#fff7bc"), (0.1, "#fec44f"), (0.2, "#d95f0e"),
            (0.3, "#993404"), (0.4, "#662506"),
        ],
        "label": "Soil Moisture",
        "unit":  "m³/m³",
        "aggregation": "mean",
        "decimals": 2,
    },
    "et0_fao_evapotranspiration": {
        "stops": [
            (0, "#edf8e9"), (2, "#a1d99b"), (4, "#41ab5d"),
            (6, "#005a32"), (10, "#002910"),
        ],
        "label": "Evapotransp.",
        "unit":  "mm",
        "aggregation": "sum",
        "decimals": 1,
    },
    "pressure_msl_mean": {
        "stops": [
            ( 980, "#d0d1e6"), ( 1000, "#74a9cf"), (1013, "#3690c0"),
            (1025, "#0570b0"), (1040, "#023858"),
        ],
        "label": "Pressure",
        "unit":  "hPa",
        "aggregation": "mean",
        "decimals": 0,
    },
}

_DEFAULT_COLOR_SCALE = {
    "stops": [(0, "#f7f7f7"), (50, "#737373"), (100, "#252525")],
    "label": "Value",
    "unit":  "",
    "aggregation": "mean",
    "decimals": 1,
}


def _build_colormap(stops: list[tuple[float, str]]) -> tuple[mcolors.LinearSegmentedColormap, float, float]:
    """
    Builds a matplotlib colormap from fixed (value, hex_color) stops.

    Unlike a simple 2-color gradient, this preserves the exact color at
    each breakpoint value — e.g. 21°C is ALWAYS yellow, 38°C is ALWAYS
    red, regardless of what other values are in the current view.

    Args:
        stops: List of (value, hex_color) tuples, sorted ascending by value.

    Returns:
        (colormap, val_min, val_max) — colormap accepts normalized [0,1]
        input; val_min/val_max are the fixed absolute range these stops cover.
    """
    values = [s[0] for s in stops]
    colors = [s[1] for s in stops]

    val_min, val_max = values[0], values[-1]

    # Normalize each stop's value to [0, 1] position within the fixed range
    positions = [(v - val_min) / (val_max - val_min) for v in values]

    def _hex_to_rgb(h):
        h = h.lstrip("#")
        return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

    rgb_colors = [_hex_to_rgb(c) for c in colors]

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "terraflux_fixed_cmap",
        list(zip(positions, rgb_colors))
    )
    return cmap, val_min, val_max


def _lat_to_mercator_y(lat_deg: np.ndarray | float) -> np.ndarray | float:
    lat_rad = np.radians(lat_deg)
    return np.log(np.tan(np.pi / 4.0 + lat_rad / 2.0))


def _mercator_y_to_lat(y: np.ndarray | float) -> np.ndarray | float:
    return np.degrees(2.0 * np.arctan(np.exp(y)) - np.pi / 2.0)


def _get_dominant_landmass_bounds_and_polys(polygon) -> tuple[tuple[float, float, float, float], list]:
    """
    Returns (bbox, significant_polygons) for the dominant landmass.
    If the geometry crosses the 180° Anti-Meridian (span > 180°),
    it isolates the dominant hemisphere sub-polygons (e.g. New Zealand main islands)
    to prevent global 355° bounding box explosion and preserve high raster resolution.
    """
    if not hasattr(polygon, "geoms"):
        return polygon.bounds, [polygon]

    total_area = polygon.area
    # Keep polygons >= 0.05% of total area to eliminate micro-islands during raster creation
    significant = [g for g in polygon.geoms if (total_area == 0 or (g.area / total_area) >= 0.0005)]
    if not significant:
        significant = list(polygon.geoms)

    minx, miny, maxx, maxy = polygon.bounds
    if (maxx - minx) > 180.0:
        # Crosses anti-meridian — split into positive vs negative longitude groups
        pos_geoms = [g for g in significant if g.bounds[0] >= 0]
        neg_geoms = [g for g in significant if g.bounds[2] <= 0]

        pos_area = sum(g.area for g in pos_geoms)
        neg_area = sum(g.area for g in neg_geoms)

        chosen_geoms = pos_geoms if pos_area >= neg_area else neg_geoms
        if chosen_geoms:
            all_bounds = [g.bounds for g in chosen_geoms]
            dom_minx = min(b[0] for b in all_bounds)
            dom_miny = min(b[1] for b in all_bounds)
            dom_maxx = max(b[2] for b in all_bounds)
            dom_maxy = max(b[3] for b in all_bounds)
            return (dom_minx, dom_miny, dom_maxx, dom_maxy), chosen_geoms

    return (minx, miny, maxx, maxy), significant


def _polygon_to_mask(polygon_or_geoms, grid_lon: np.ndarray, grid_lat: np.ndarray) -> np.ndarray:
    """
    Returns a boolean 2D array (shape: len(grid_lat) x len(grid_lon))
    where True = pixel is inside the polygon.

    Uses PIL C-accelerated scanline polygon rasterization for ultra-fast performance (<25ms).
    Handles Polygon, MultiPolygon geometries, and subtracts interior holes (lakes).
    """
    W = len(grid_lon)
    H = len(grid_lat)

    if isinstance(polygon_or_geoms, (list, tuple)):
        geoms_list = polygon_or_geoms
    elif hasattr(polygon_or_geoms, "geoms"):
        total_area = polygon_or_geoms.area
        geoms_list = [g for g in polygon_or_geoms.geoms if (total_area == 0 or (g.area / total_area) >= 0.0005)] or list(polygon_or_geoms.geoms)
    else:
        geoms_list = [polygon_or_geoms]

    min_lon = grid_lon[0]
    max_lon = grid_lon[-1]
    min_lat = grid_lat[0]
    max_lat = grid_lat[-1]

    # Convert coordinates to Web Mercator Y space to match grid_lat spacing
    min_y = _lat_to_mercator_y(min_lat)
    max_y = _lat_to_mercator_y(max_lat)

    lon_span = max_lon - min_lon
    y_span = max_y - min_y

    if lon_span <= 0 or y_span <= 0:
        return np.ones((H, W), dtype=bool)

    mask_img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(mask_img)

    for geom in geoms_list:
        gbx = geom.bounds
        # Bounding box cull
        if gbx[2] < min_lon or gbx[0] > max_lon or gbx[3] < min_lat or gbx[1] > max_lat:
            continue

        # Exterior ring
        ext_coords = [
            (
                (x - min_lon) / lon_span * (W - 1),
                (_lat_to_mercator_y(y) - min_y) / y_span * (H - 1)
            )
            for x, y in geom.exterior.coords
        ]
        draw.polygon(ext_coords, outline=1, fill=1)

        # Interior holes (lakes)
        if hasattr(geom, "interiors"):
            for interior in geom.interiors:
                hole_coords = [
                    (
                        (x - min_lon) / lon_span * (W - 1),
                        (_lat_to_mercator_y(y) - min_y) / y_span * (H - 1)
                    )
                    for x, y in interior.coords
                ]
                draw.polygon(hole_coords, outline=0, fill=0)

    return np.array(mask_img, dtype=bool)



def _build_raster_overlay(
    point_results: list[dict],
    variable:      str,
    polygon,
    bbox:          tuple[float, float, float, float] = None,
    color_scale:   dict = None,          # full scale dict with "stops", "label", "unit"
    resolution:    int = 300,
    opacity:       float = 0.78,
) -> tuple[str | None, list | None]:
    """
    Builds an interpolated raster overlay from climate grid point data.
    """
    if color_scale is None:
        color_scale = VARIABLE_COLOR_SCALES.get(variable, _DEFAULT_COLOR_SCALE)

    # Determine dominant landmass bounding box and significant geometries
    dom_bbox, significant_geoms = _get_dominant_landmass_bounds_and_polys(polygon)
    if bbox is None or (bbox[2] - bbox[0]) > 180.0:
        bbox = dom_bbox

    min_lon, min_lat, max_lon, max_lat = bbox

    pad_lon = (max_lon - min_lon) * 0.02
    pad_lat = (max_lat - min_lat) * 0.02

    min_lat_pad = min_lat - pad_lat
    max_lat_pad = max_lat + pad_lat
    min_lon_pad = min_lon - pad_lon
    max_lon_pad = max_lon + pad_lon

    lons, lats, vals = [], [], []
    for pt in point_results:
        v = pt["values"].get(variable)
        if v is not None:
            pt_lon = pt["lon"]
            pt_lat = pt["lat"]
            # Filter points to the dominant landmass bounding box with safety padding
            if (min_lon_pad - pad_lon*4) <= pt_lon <= (max_lon_pad + pad_lon*4) and (min_lat_pad - pad_lat*4) <= pt_lat <= (max_lat_pad + pad_lat*4):
                lons.append(pt_lon)
                lats.append(pt_lat)
                vals.append(v)

    if len(vals) < 3:
        for pt in point_results:
            v = pt["values"].get(variable)
            if v is not None and (pt["lon"], pt["lat"]) not in zip(lons, lats):
                lons.append(pt["lon"])
                lats.append(pt["lat"])
                vals.append(v)

    if len(vals) < 3:
        logger.warning(
            f"Raster overlay: only {len(vals)} valid point(s) for '{variable}'. "
            f"Need at least 3 to interpolate. Skipping raster layer."
        )
        return None, None

    lons = np.array(lons)
    lats = np.array(lats)
    vals = np.array(vals)

    # Compute latitude grid in Web Mercator Y space to prevent latitudinal Y-shift
    # when Leaflet overlays the flat PNG onto Web Mercator tiles
    min_y = _lat_to_mercator_y(min_lat_pad)
    max_y = _lat_to_mercator_y(max_lat_pad)

    grid_lon = np.linspace(min_lon_pad, max_lon_pad, resolution)
    grid_y   = np.linspace(min_y, max_y, resolution)
    grid_lat = _mercator_y_to_lat(grid_y)

    grid_lon_2d, grid_lat_2d = np.meshgrid(grid_lon, grid_lat)

    # ── Check coordinate dimensionality and collinearity to prevent Qhull (QH6013) errors ──
    coords = np.column_stack((lons, lats))
    unique_coords = np.unique(coords, axis=0)

    lon_span = float(np.ptp(lons))
    lat_span = float(np.ptp(lats))

    # Points are collinear if < 3 unique points or 1D span along lon/lat or rank < 2
    is_collinear = (len(unique_coords) < 3) or (lon_span < 1e-6) or (lat_span < 1e-6)
    if not is_collinear and len(unique_coords) >= 3:
        centered = unique_coords - unique_coords.mean(axis=0)
        if np.linalg.matrix_rank(centered) < 2:
            is_collinear = True

    grid_vals = None
    if not is_collinear:
        try:
            grid_vals = griddata(
                points=(lons, lats),
                values=vals,
                xi=(grid_lon_2d, grid_lat_2d),
                method="linear"
            )
        except Exception as e:
            logger.warning(
                f"Linear griddata interpolation failed ({e}), "
                f"falling back to nearest-neighbor interpolation."
            )
            grid_vals = None

    if grid_vals is None or np.isnan(grid_vals).all():
        grid_vals = griddata(
            points=(lons, lats),
            values=vals,
            xi=(grid_lon_2d, grid_lat_2d),
            method="nearest"
        )
    else:
        grid_vals_nearest = griddata(
            points=(lons, lats),
            values=vals,
            xi=(grid_lon_2d, grid_lat_2d),
            method="nearest"
        )
        grid_vals = np.where(np.isnan(grid_vals), grid_vals_nearest, grid_vals)

    # AccuWeather Smooth Radar Filtering (sigma = 1.8 pixels)
    # Smooths blocky Voronoi steps into continuous, realistic weather radar contours
    grid_vals_smooth = gaussian_filter(grid_vals, sigma=1.8)

    # Normalize against FIXED ABSOLUTE breakpoints — same value = same color everywhere
    cmap, scale_min, scale_max = _build_colormap(color_scale["stops"])

    # Clip grid values to the fixed scale range before normalizing
    # (values outside the defined range get clamped to the nearest end color)
    clipped_vals = np.clip(grid_vals_smooth, scale_min, scale_max)
    normalized   = (clipped_vals - scale_min) / (scale_max - scale_min)

    rgba = cmap(normalized)

    inside_mask = _polygon_to_mask(significant_geoms, grid_lon, grid_lat)
    if variable in ("precipitation_sum", "snowfall_sum"):
        # Zero precipitation / snowfall (0 mm/cm) areas stay transparent (opacity 0.0)
        # so dry/snow-free land stays uncolored and active weather regions stand out cleanly.
        is_active = grid_vals_smooth > 0.05
        mask_final = inside_mask & is_active
        rgba[:, :, 3] = np.where(mask_final, opacity, 0.0)
    else:
        rgba[:, :, 3] = np.where(inside_mask, opacity, 0.0)

    img_array = (rgba * 255).astype(np.uint8)
    img_array = np.flipud(img_array)   # Flip vertically so Row 0 maps to North (max_lat)
    img = Image.fromarray(img_array, mode="RGBA")

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    b64 = base64.b64encode(buffer.read()).decode("utf-8")

    data_url = f"data:image/png;base64,{b64}"
    bounds   = [[min_lat_pad, min_lon_pad],
                [max_lat_pad, max_lon_pad]]

    logger.info(
        f"Raster overlay built: {resolution}x{resolution}px, "
        f"{inside_mask.sum()} pixels inside polygon, "
        f"data range [{vals.min():.2f}, {vals.max():.2f}], "
        f"fixed scale [{scale_min}, {scale_max}]"
    )
    return data_url, bounds





def build_boundary_map(
    boundary_geojson: dict,
    region_name:      str,
    notice:           str  = None,
    clip:             bool = True,
) -> str:
    lat, lon = get_centroid(boundary_geojson)
    zoom     = _auto_zoom(boundary_geojson)

    fig = Figure(width="100%", height="100%")
    m   = folium.Map(location=[lat, lon], zoom_start=zoom, tiles=None, control_scale=False)
    fig.add_child(m)

    # Base tiles
    folium.TileLayer(
        "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="© CartoDB © OpenStreetMap", name="Light", show=True, max_zoom=19,
    ).add_to(m)
    folium.TileLayer(
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="© CartoDB © OpenStreetMap", name="Dark", show=False, max_zoom=19,
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street", show=False).add_to(m)

    feature_count = len(boundary_geojson.get("features", []))

    # Clip mask (world minus boundary)
    if clip:
        mask_geojson = _build_clip_mask(boundary_geojson)
        if mask_geojson:
            folium.GeoJson(
                mask_geojson,
                style_function=lambda f: {
                    "fillColor":   "#000000",
                    "fillOpacity": 0.45,
                    "color":       "none",
                    "weight":      0,
                },
                name="Clip Mask",
                show=True,
            ).add_to(m)

    # Boundary
    folium.GeoJson(
        boundary_geojson, name="Boundary",
        style_function=lambda _: {
            "fillColor": "#3b82f6", "fillOpacity": 0.18,
            "color": "#1d4ed8", "weight": 2.5,
        },
        highlight_function=lambda _: {
            "fillOpacity": 0.35, "color": "#60a5fa", "weight": 3.5,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=_tip_fields(boundary_geojson),
            aliases=_tip_aliases(boundary_geojson),
            style="font-family:'Inter',sans-serif;font-size:13px;padding:6px 10px;",
            sticky=True,
        ),
        show=True,
    ).add_to(m)

    MiniMap(toggle_display=True, position="bottomright",
            tile_layer="CartoDB positron", zoom_level_offset=-5,
            width=140, height=100).add_to(m)

    MousePosition(position="bottomleft", separator="  |  ", prefix="📍 ",
        lat_formatter="function(n){return n.toFixed(5)+'°';}",
        lng_formatter="function(n){return n.toFixed(5)+'°';}",
    ).add_to(m)

    folium.LayerControl(collapsed=False, position="topright").add_to(m)

    m.get_root().header.add_child(Element(_css()))
    m.get_root().html.add_child(Element(_panel(region_name, notice, feature_count)))
    m.get_root().html.add_child(Element(_compass()))

    return m.get_root().render()


def _build_clip_mask(boundary_geojson: dict) -> dict | None:
    """
    Builds an inverted mask for Folium rendering.

    Creates a world-covering rectangle with the actual boundary polygon
    punched out of it as a hole, so that:
      - Everything OUTSIDE the boundary is darkened
      - Everything INSIDE the boundary is clear/unmasked

    Uses the real polygon shape — not the bounding box — so the cutout
    precisely follows the boundary edges.

    Args:
        boundary_geojson: GeoJSON dict (FeatureCollection, Feature, or
                          bare geometry) returned by get_boundary().

    Returns:
        GeoJSON-compatible dict of the mask geometry, ready for folium.GeoJson().
        Returns None if no valid geometry can be extracted.
    """
    # World-covering rectangle — large enough to darken all visible map tiles
    world = shape({
        "type": "Polygon",
        "coordinates": [[
            [-180, -90],
            [ 180, -90],
            [ 180,  90],
            [-180,  90],
            [-180, -90],
        ]]
    })

    # Extract actual polygon geometry from the GeoJSON
    try:
        geom_type = boundary_geojson.get("type", "")

        if geom_type == "FeatureCollection":
            features = boundary_geojson.get("features", [])
            if not features:
                return None
            polys = [
                shape(f["geometry"])
                for f in features
                if f.get("geometry")
            ]
            boundary_shape = unary_union(polys)

        elif geom_type == "Feature":
            boundary_shape = shape(boundary_geojson["geometry"])

        else:
            # Bare geometry (Polygon, MultiPolygon, etc.)
            boundary_shape = shape(boundary_geojson)

    except Exception as e:
        logger.warning(f"Clip mask: could not extract polygon geometry: {e}")
        return None

    if boundary_shape.is_empty:
        return None

    # Filter out micro-island specks (<0.05% of area) for fast difference calculation
    if hasattr(boundary_shape, "geoms"):
        total_area = boundary_shape.area
        significant = [g for g in boundary_shape.geoms if (total_area == 0 or (g.area / total_area) >= 0.0005)]
        clean_boundary = unary_union(significant) if significant else boundary_shape
    else:
        clean_boundary = boundary_shape

    # Punch the actual polygon out of the world rectangle
    # Result: world with a polygon-shaped hole — darkens only the exterior
    mask = world.difference(clean_boundary)

    return mapping(mask)   # convert back to GeoJSON dict for Folium


def _auto_zoom(geojson: dict) -> int:
    coords = []
    for f in geojson.get("features", []):
        _extract_coords(f.get("geometry", {}), coords)
    if not coords: return 6
    lons = [c[0] for c in coords]; lats = [c[1] for c in coords]

    lon_span = max(lons) - min(lons)
    if lon_span > 180.0:
        pos_lons = [x for x in lons if x >= 0]
        neg_lons = [x for x in lons if x < 0]
        if len(pos_lons) >= len(neg_lons) and pos_lons:
            lon_span = max(pos_lons) - min(pos_lons)
        elif neg_lons:
            lon_span = max(neg_lons) - min(neg_lons)

    lat_span = max(lats) - min(lats)
    span = max(lon_span, lat_span)
    for threshold, zoom in [(100,2),(50,3),(20,4),(10,5),(5,6),(2,7),(0.5,9),(0.1,11)]:
        if span > threshold: return zoom
    return 13



def _tip_fields(gj):
    keys = ["shapeName","name","NAME","name:en","NAME_1","NAME_2","admin_level"]
    if not gj.get("features"): return []
    props = gj["features"][0].get("properties", {})
    found = [k for k in keys if k in props and props[k]]
    return found[:3] or list(props.keys())[:2]

def _tip_aliases(gj):
    m = {"shapeName":"Name","name":"Name","NAME":"Name","name:en":"Name (EN)",
         "NAME_1":"Province","NAME_2":"District","admin_level":"Admin Level"}
    return [m.get(f, f.replace("_"," ").title()) for f in _tip_fields(gj)]


def _panel(region_name, notice, feature_count) -> str:
    notice_html = ""
    if notice:
        notice_html = f"""<div class="panel-notice">
          <span class="ni">⚠️</span><span class="nt">{notice}</span></div>"""
    fl = f"{feature_count} feature{'s' if feature_count!=1 else ''}"
    return f"""
    <div id="info-panel">
      <div class="ph">
        <div class="pr">{region_name}</div>
        <div class="pm"><span class="pmc">📐 {fl}</span>
          <span class="pms">· Latest boundaries</span></div>
      </div>
      {notice_html}
      <div class="pt">Hover the region to inspect properties</div>
    </div>"""


def _compass() -> str:
    return """<div id="cr"><div class="crn">N</div><div class="cra">▲</div>
    <div class="crs">S</div><div class="crew"><span>W</span><span>E</span></div></div>"""


def _css() -> str:
    return """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body,#map{width:100%;height:100%}
#info-panel{position:fixed;top:16px;left:16px;min-width:220px;max-width:300px;
  background:rgba(255,255,255,.90);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);border-radius:12px;
  border:1px solid rgba(0,0,0,.08);box-shadow:0 8px 30px rgba(0,0,0,.08);
  z-index:1001;font-family:'Inter',sans-serif;overflow:hidden}
.ph{padding:14px 16px 12px;border-bottom:1px solid rgba(0,0,0,.06)}
.pr{font-size:17px;font-weight:700;color:#0f172a;letter-spacing:-.2px}
.pm{display:flex;align-items:center;gap:6px;margin-top:5px;font-size:11px}
.pmc{color:#2563eb;font-weight:600}.pms{color:#64748b}
.panel-notice{display:flex;gap:8px;align-items:flex-start;padding:10px 14px;
  background:rgba(245,158,11,.10);border-top:1px solid rgba(245,158,11,.2)}
.ni{font-size:14px;flex-shrink:0;margin-top:1px}.nt{font-size:11px;color:#b45309;line-height:1.5}
.pt{padding:8px 14px;font-size:10px;color:#64748b;text-align:center}
#cr{position:fixed;bottom:128px;right:16px;width:52px;height:52px;
  background:rgba(255,255,255,.90);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border-radius:50%;border:1px solid rgba(0,0,0,.08);
  box-shadow:0 2px 10px rgba(0,0,0,.10);z-index:1001;
  display:flex;flex-direction:column;align-items:center;justify-content:center;
  font-family:'Inter',sans-serif;pointer-events:none}
.crn{font-size:10px;font-weight:700;color:#ef4444;line-height:1}
.cra{font-size:16px;color:#ef4444;line-height:1}
.crs{font-size:10px;font-weight:600;color:#64748b;line-height:1}
.crew{position:absolute;width:40px;top:50%;transform:translateY(-50%);
  display:flex;justify-content:space-between;font-size:9px;font-weight:600;
  color:#64748b;padding:0 3px}
.leaflet-control-zoom{margin-top:16px!important;margin-left:16px!important;
  border:none!important;border-radius:10px!important;overflow:hidden;
  box-shadow:0 4px 16px rgba(0,0,0,.08)!important}
.leaflet-control-zoom a{background:rgba(255,255,255,.92)!important;color:#334155!important;
  border:none!important;border-bottom:1px solid rgba(0,0,0,.06)!important;
  font-size:18px!important;width:34px!important;height:34px!important;
  line-height:34px!important;transition:background .15s}
.leaflet-control-zoom a:hover{background:rgba(37,99,235,.12)!important;color:#2563eb!important}
.leaflet-control-zoom-in{border-radius:10px 10px 0 0!important}
.leaflet-control-zoom-out{border-radius:0 0 10px 10px!important}
.leaflet-control-layers{margin-top:16px!important;margin-right:16px!important;
  background:rgba(255,255,255,.92)!important;backdrop-filter:blur(8px)!important;-webkit-backdrop-filter:blur(8px)!important;border:1px solid rgba(0,0,0,.08)!important;
  border-radius:10px!important;box-shadow:0 4px 16px rgba(0,0,0,.08)!important;
  font-family:'Inter',sans-serif!important;font-size:12px!important;color:#1e293b!important}
.leaflet-control-layers label{color:#1e293b!important;padding:3px 0!important}
.leaflet-control-layers-separator{border-color:rgba(0,0,0,.06)!important}
.leaflet-control-layers-list{padding:6px 12px!important}
.leaflet-control-mouseposition{background:rgba(255,255,255,.90)!important;color:#475569!important;
  font-size:11px!important;font-family:monospace!important;border-radius:8px!important;
  border:1px solid rgba(0,0,0,.06)!important;padding:4px 10px!important;box-shadow:0 2px 8px rgba(0,0,0,.06)!important;
  margin-bottom:8px!important;margin-left:8px!important}
.leaflet-control-minimap{border-radius:8px!important;
  border:1px solid rgba(0,0,0,.10)!important;
  box-shadow:0 2px 12px rgba(0,0,0,.08)!important}
.leaflet-control-attribution{background:rgba(255,255,255,.80)!important;
  color:#64748b!important;font-size:10px!important}
.leaflet-control-attribution a{color:#2563eb!important}
.leaflet-div-icon, .terraflux-label-marker, .terraflux-temp-cluster, .geoscope-label-marker, .geoscope-temp-cluster {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}
.leaflet-tooltip {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
</style>"""


def _normalize_values(values: list[float]) -> list[float]:
    """
    Linearly normalizes a list of floats to [0.0, 1.0].
    Returns 0.5 for all values if all values are identical (flat field).
    """
    finite = [v for v in values if v is not None]
    if not finite:
        return [0.5] * len(values)
    lo, hi = min(finite), max(finite)
    if hi == lo:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) if v is not None else 0.5 for v in values]


def _interpolate_hex(low_hex: str, high_hex: str, t: float) -> str:
    """
    Linearly interpolates between two hex colors.
    t=0.0 → low_hex, t=1.0 → high_hex.
    """
    def _hex_to_rgb(h):
        h = h.lstrip("#")
        return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

    lr, lg, lb = _hex_to_rgb(low_hex)
    hr, hg, hb = _hex_to_rgb(high_hex)

    r = int((lr + (hr - lr) * t) * 255)
    g = int((lg + (hg - lg) * t) * 255)
    b = int((lb + (hb - lb) * t) * 255)

    return f"#{r:02x}{g:02x}{b:02x}"


def _climate_legend_html(variable: str, val_min: float = None, val_max: float = None, points_sampled: int = None) -> str:
    """
    Builds a bottom-center AccuWeather-style scale bar with multi-stop color gradient
    and exact breakpoint tick numbers.
    """
    scale = VARIABLE_COLOR_SCALES.get(variable, _DEFAULT_COLOR_SCALE)
    stops = scale["stops"]
    label = scale["label"]
    unit  = scale["unit"]
    decimals = scale.get("decimals", 0)

    scale_min = stops[0][0]
    scale_max = stops[-1][0]

    # Build CSS gradient stops
    gradient_stops = []
    for value, hex_color in stops:
        pct = (value - scale_min) / (scale_max - scale_min) * 100
        gradient_stops.append(f"{hex_color} {pct:.1f}%")
    gradient_css = ", ".join(gradient_stops)

    # Build tick labels along the scale
    if len(stops) <= 7:
        tick_stops = stops
    else:
        # Sample 6 readable stops including first and last
        step = (len(stops) - 1) / 5
        indices = [int(round(i * step)) for i in range(6)]
        tick_stops = [stops[i] for i in sorted(list(set(indices)))]

    ticks_html = ""
    for val, _ in tick_stops:
        pct = (val - scale_min) / (scale_max - scale_min) * 100
        val_str = f"{val:.0f}" if decimals == 0 or val == int(val) else f"{val:.1f}"
        ticks_html += f"""
        <div style="position: absolute; left: {pct:.1f}%; transform: translateX(-50%); font-size: 10px; font-weight: 600; color: #475569;">
            {val_str}
        </div>
        """

    unit_display = f" ({unit})" if unit else ""

    return f"""
    <div id="climate-legend" style="
        position: fixed;
        bottom: 20px;
        left: 50%;
        transform: translateX(-50%);
        z-index: 1001;
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(0, 0, 0, 0.08);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.10);
        border-radius: 12px;
        padding: 8px 16px 10px 16px;
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 4px;
        font-family: 'Inter', sans-serif;
        color: #0f172a;
        pointer-events: none;
        min-width: 320px;
        max-width: 440px;
        width: 85vw;
    ">
        <div style="font-size: 11px; font-weight: 700; color: #1e293b; letter-spacing: 0.2px;">
            {label}{unit_display}
        </div>
        <div style="position: relative; width: 100%; height: 14px; margin-top: 12px; margin-bottom: 2px;">
            <div style="position: absolute; top: -14px; left: 0; right: 0; height: 14px;">
                {ticks_html}
            </div>
            <div style="
                width: 100%;
                height: 10px;
                border-radius: 5px;
                background: linear-gradient(to right, {gradient_css});
                border: 1px solid rgba(0, 0, 0, 0.12);
                box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.1);
            "></div>
        </div>
    </div>
    """


def _climate_stats_panel_html(
    region_name: str,
    variable: str,
    aggregated: dict,
    time_label: str,
    points_sampled: int,
    notice: str | None,
) -> str:
    """
    Builds the climate statistics panel — shown alongside the map region
    panel. Displays mean/min/max/std for the active variable.
    """
    stats = aggregated.get(variable, {})
    mean  = stats.get("mean")
    lo    = stats.get("min")
    hi    = stats.get("max")
    std   = stats.get("std")
    unit  = stats.get("unit", "")

    scale = VARIABLE_COLOR_SCALES.get(variable, _DEFAULT_COLOR_SCALE)
    label = scale["label"]

    def _fmt(v):
        return f"{v:.1f} {unit}" if v is not None else "—"

    notice_html = ""
    if notice:
        notice_html = f"""
        <div style="margin-top:8px; padding:6px 10px;
                    background:rgba(245,158,11,0.12);
                    border-radius:8px; font-size:11px; color:#b45309;">
            ⚠ {notice}
        </div>"""

    return f"""
    <div id="climate-panel" style="
        position: fixed;
        top: 20px;
        left: 20px;
        z-index: 9999;
        background: rgba(255,255,255,0.90);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(0,0,0,0.08);
        box-shadow: 0 8px 30px rgba(0,0,0,0.08);
        border-radius: 16px;
        padding: 16px 20px;
        min-width: 210px;
        font-family: 'Inter', sans-serif;
        color: #0f172a;
        pointer-events: none;
    ">
        <div style="font-size:11px; opacity:0.6; text-transform:uppercase;
                    letter-spacing:1px; margin-bottom:4px; font-weight:600; color:#64748b;">Climate</div>
        <div style="font-size:17px; font-weight:700; margin-bottom:2px; color:#0f172a;">{region_name}</div>
        <div style="font-size:11px; opacity:0.7; margin-bottom:10px; color:#64748b;">{time_label}</div>

        <div style="font-size:12px; color:#2563eb; font-weight:600;
                    margin-bottom:8px;">{label}</div>

        <div style="display:grid; grid-template-columns:1fr 1fr; gap:6px 12px;">
            <div>
                <div style="font-size:10px; opacity:0.6; color:#64748b;">Mean</div>
                <div style="font-size:14px; font-weight:600; color:#0f172a;">{_fmt(mean)}</div>
            </div>
            <div>
                <div style="font-size:10px; opacity:0.6; color:#64748b;">Std Dev</div>
                <div style="font-size:14px; font-weight:600; color:#0f172a;">{_fmt(std)}</div>
            </div>
            <div>
                <div style="font-size:10px; opacity:0.6; color:#64748b;">Min</div>
                <div style="font-size:14px; font-weight:600; color:#0f172a;">{_fmt(lo)}</div>
            </div>
            <div>
                <div style="font-size:10px; opacity:0.6; color:#64748b;">Max</div>
                <div style="font-size:14px; font-weight:600; color:#0f172a;">{_fmt(hi)}</div>
            </div>
        </div>

        <div style="margin-top:10px; font-size:10px; opacity:0.6; color:#64748b;">
            {points_sampled} grid point{'s' if points_sampled != 1 else ''} sampled
        </div>
        {notice_html}
    </div>
    """


def _make_point_tooltip_html(pt: dict, var_label: str, active_val: str, active_unit: str) -> str:
    """
    Builds an authentic metadata hover card showing OSM reverse-geocoded place name,
    Open-Meteo elevation, coordinates, and full per-point weather breakdown.
    """
    loc = pt.get("location") or {}
    city = loc.get("city") or loc.get("name") or ""
    state = loc.get("state") or loc.get("country") or ""
    place_str = f"{city}, {state}".strip(", ") if (city or state) else "Sample Station"

    lat = pt.get("lat", 0.0)
    lon = pt.get("lon", 0.0)
    elev = pt.get("elevation")
    elev_str = f" • {elev:.0f}m elev" if elev is not None else ""
    coords_str = f"{abs(lat):.3f}°{'N' if lat>=0 else 'S'}, {abs(lon):.3f}°{'E' if lon>=0 else 'W'}{elev_str}"

    vals = pt.get("values", {})
    temp = vals.get("temperature_2m_mean") or vals.get("temperature_2m_max")
    precip = vals.get("precipitation_sum")
    wind = vals.get("wind_speed_10m_max")
    humid = vals.get("relative_humidity_2m_mean")
    snow = vals.get("snowfall_sum") or vals.get("snow_depth_max")

    temp_str = f"{temp:.1f} °C" if temp is not None else "—"
    precip_str = f"{precip:.1f} mm" if precip is not None else "—"
    wind_str = f"{wind:.1f} km/h" if wind is not None else "—"
    humid_str = f"{humid:.0f} %" if humid is not None else "—"
    snow_str = f"{snow:.1f} cm" if snow is not None else "—"

    unit_display = f" {active_unit}" if active_unit else ""

    return f"""
    <div style="
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
        min-width: 190px;
        padding: 10px 14px;
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        color: #0f172a;
        border-radius: 12px;
        border: 1px solid rgba(0,0,0,0.08);
        box-shadow: 0 10px 25px -5px rgba(0,0,0,0.15), 0 8px 10px -6px rgba(0,0,0,0.1);
        line-height: 1.4;
    ">
        <div style="font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 2px;">
            📍 {place_str}
        </div>
        <div style="font-size: 10px; color: #64748b; margin-bottom: 8px; font-weight: 500;">
            {coords_str}
        </div>
        <div style="
            background: rgba(37, 99, 235, 0.08);
            border-left: 3px solid #2563eb;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: 700;
            color: #1d4ed8;
            margin-bottom: 8px;
        ">
            {var_label}: {active_val}{unit_display}
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px; font-size: 11px;">
            <div style="color: #64748b;">Temp: <span style="font-weight:600; color:#0f172a;">{temp_str}</span></div>
            <div style="color: #64748b;">Precip: <span style="font-weight:600; color:#0f172a;">{precip_str}</span></div>
            <div style="color: #64748b;">Humidity: <span style="font-weight:600; color:#0f172a;">{humid_str}</span></div>
            <div style="color: #64748b;">Wind: <span style="font-weight:600; color:#0f172a;">{wind_str}</span></div>
            <div style="color: #64748b;">Snow: <span style="font-weight:600; color:#0f172a;">{snow_str}</span></div>
        </div>
    </div>
    """


def _make_label_marker(val: float, unit: str = "", decimals: int = 0, font_size: int = 14) -> folium.DivIcon:
    """
    Builds a Folium DivIcon showing pure white text with crisp drop-shadow —
    AccuWeather-style floating value without dark background box.
    """
    if decimals == 0:
        formatted_val = f"{val:.0f}"
    else:
        formatted_val = f"{val:.{decimals}f}"

    text = f"{formatted_val} {unit}".strip() if unit else formatted_val

    html = f"""
    <div style="
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
        font-size: {font_size}px;
        font-weight: 800;
        color: #ffffff;
        text-shadow:
            0 1px 3px rgba(0, 0, 0, 0.95),
            0 0 6px rgba(0, 0, 0, 0.85),
            0 0 10px rgba(0, 0, 0, 0.65);
        white-space: nowrap;
        transform: translate(-50%, -50%);
        pointer-events: auto;
        cursor: pointer;
        letter-spacing: -0.2px;
        user-select: none;
        display: inline-block;
    ">{text}</div>
    """
    return folium.DivIcon(
        html=html,
        class_name="terraflux-label-marker",
        icon_size=None,
        icon_anchor=(0, 0),
    )


def build_climate_map(
    boundary_geojson:  dict,
    climate_results:   dict,
    variable:          str,
    region_name:       str,
    time_label:        str  = "",
    metric:            str  = "mean",
    clip:              bool = True,
    notice:            str  = None,
) -> str:
    """
    Builds an interactive Folium map combining:
      - Boundary polygon with clip mask (same as build_boundary_map)
      - HeatMap layer showing spatial distribution of the climate variable
      - CircleMarker layer showing exact values per grid point with tooltips
      - LayerControl to toggle each layer independently
      - Climate stats panel (mean/min/max/std)
      - Color gradient legend

    Args:
        boundary_geojson: GeoJSON dict returned by get_boundary().
        climate_results:  Dict returned by sample_climate_grid() from climate_tool.py.
        variable:         The ClimateVariable string to render, e.g. "temperature_2m_mean".
        region_name:      Human-readable label for panels.
        time_label:       Display string for the time range, e.g. "January 2006".
        metric:           Which aggregated stat to show in panel ("mean"/"min"/"max"/"std").
        clip:             Whether to darken outside the boundary polygon.
        notice:           Optional fallback warning from boundary or climate tool.
        map_center:       If provided, opens the map at this center instead of
                          the boundary centroid. Used when re-rendering after a
                          zoom/pan-triggered resample, to preserve the user's
                          current view instead of resetting to the region centroid.
        map_zoom:         If provided, opens the map at this zoom level instead
                          of the auto-computed zoom.

    Returns:
        HTML string — the full interactive map page, ready for iframe injection.
    """
    lat, lon = get_centroid(boundary_geojson)
    zoom = _auto_zoom(boundary_geojson)

    fig = Figure(width="100%", height="100%")
    m   = leafmap.Map(location=[lat, lon], zoom_start=zoom, tiles=None, control_scale=False)
    fig.add_child(m)

    # ── Tile Layers (same as build_boundary_map) ─────────────────────────────
    folium.TileLayer(
        "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="© CartoDB © OpenStreetMap", name="Light", show=True, max_zoom=19
    ).add_to(m)
    folium.TileLayer(
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="© CartoDB © OpenStreetMap", name="Dark", show=False, max_zoom=19
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street", show=False).add_to(m)

    # ── Clip Mask ─────────────────────────────────────────────────────────────
    if clip:
        mask_geojson = _build_clip_mask(boundary_geojson)
        if mask_geojson:
            folium.GeoJson(
                mask_geojson,
                style_function=lambda f: {
                    "fillColor": "#000000", "fillOpacity": 0.35,
                    "color": "none", "weight": 0
                },
                name="Clip Mask", show=True,
            ).add_to(m)

    # ── Boundary Outer Glow ───────────────────────────────────────────────────
    folium.GeoJson(
        boundary_geojson, name="Boundary Glow",
        style_function=lambda _: {
            "fillColor": "#ffffff", "fillOpacity": 0.0,
            "color": "#3b82f6", "weight": 4.0, "opacity": 0.25
        },
        show=True,
    ).add_to(m)

    # ── Boundary Inner Outline ────────────────────────────────────────────────
    folium.GeoJson(
        boundary_geojson, name="Boundary Outline",
        style_function=lambda _: {
            "fillColor": "#ffffff", "fillOpacity": 0.0,
            "color": "#1d4ed8", "weight": 2.0, "opacity": 0.90
        },
        show=True,
    ).add_to(m)

    # ── Prepare grid point data ───────────────────────────────────────────────
    point_results = climate_results.get("point_results", [])
    aggregated    = climate_results.get("aggregated", {})
    points_sampled = climate_results.get("points_sampled", 0)
    stats         = aggregated.get(variable, {})
    unit          = stats.get("unit", "")
    val_min       = stats.get("min")
    val_max       = stats.get("max")

    color_scale = VARIABLE_COLOR_SCALES.get(variable, _DEFAULT_COLOR_SCALE)
    var_label   = color_scale["label"]
    unit_str    = color_scale.get("unit", unit)
    decimals    = color_scale.get("decimals", 0)

    # Extract per-point values for the requested variable
    raw_values = [
        pt["values"].get(variable)
        for pt in point_results
    ]

    # Build colormap from fixed stops for circle marker coloring
    cmap_markers, marker_scale_min, marker_scale_max = _build_colormap(color_scale["stops"])

    # ── Raster Overlay ────────────────────────────────────────────────────────
    if point_results:
        try:
            geom_type = boundary_geojson.get("type", "")
            if geom_type == "FeatureCollection":
                features = boundary_geojson.get("features", [])
                polys    = [shape(f["geometry"]) for f in features if f.get("geometry")]
                polygon  = unary_union(polys)
            elif geom_type == "Feature":
                polygon = shape(boundary_geojson["geometry"])
            else:
                polygon = shape(boundary_geojson)

            bbox = polygon.bounds

            data_url, img_bounds = _build_raster_overlay(
                point_results = point_results,
                variable      = variable,
                polygon       = polygon,
                bbox          = bbox,
                color_scale   = color_scale,
                resolution    = 300,
                opacity       = 0.78,
            )

            if data_url and img_bounds:
                raster_group = folium.FeatureGroup(name="🌡 Climate Layer", show=True)
                folium.raster_layers.ImageOverlay(
                    image        = data_url,
                    bounds       = img_bounds,
                    opacity      = 1.0,
                    name         = "Climate Raster",
                    show         = True,
                    cross_origin = False,
                    zindex       = 10,
                ).add_to(raster_group)
                raster_group.add_to(m)
            else:
                logger.warning("Raster overlay skipped — insufficient points to interpolate.")

        except Exception as e:
            logger.error(f"Raster overlay failed: {e}")


    # ── Sample Points as a Clustered Label Layer ────────────────────────────────
    # Replaces individual CircleMarkers with MarkerCluster: at low zoom, nearby
    # points automatically merge into one bubble showing their AVERAGE value
    # (computed client-side by the JS below, zero network calls). As the user
    # zooms in, clusters break apart into individual labels automatically.
    if point_results:
        icon_create_function = f"""
        function(cluster) {{
            var markers = cluster.getAllChildMarkers();
            var sum = 0, count = 0;
            markers.forEach(function(m) {{
                if (m.options.tempValue !== undefined && m.options.tempValue !== null) {{
                    sum += m.options.tempValue;
                    count++;
                }}
            }});
            var avgNum = count > 0 ? (sum / count) : null;
            var avgStr = avgNum !== null ? ({decimals} === 0 ? Math.round(avgNum) : avgNum.toFixed({decimals})) : '?';
            var unitText = "{unit_str}";
            var displayText = unitText ? (avgStr + ' ' + unitText) : avgStr;
            return L.divIcon({{
                html: '<div style="' +
                      'background:rgba(255, 255, 255, 0.88);' +
                      'backdrop-filter:blur(8px);' +
                      '-webkit-backdrop-filter:blur(8px);' +
                      'color:#0f172a;' +
                      'border-radius:20px;' +
                      'padding:4px 12px;' +
                      'display:flex;align-items:center;justify-content:center;' +
                      'font-family:\\'Inter\\',sans-serif;' +
                      'font-weight:800;font-size:12px;' +
                      'border:1.5px solid #2563eb;' +
                      'box-shadow:0 2px 10px rgba(0,0,0,0.15);' +
                      'white-space:nowrap;' +
                      '">' + displayText + '</div>',
                className: 'terraflux-temp-cluster',
                iconSize: [68, 32]
            }});
        }}
        """

        cluster = MarkerCluster(
            name="📍 Sample Points",
            icon_create_function=icon_create_function,
            disableClusteringAtZoom=13,   # below this: cluster; at/above: individual points
            maxClusterRadius=60,          # pixel radius for grouping nearby points
            spiderfyOnMaxZoom=False,
        ).add_to(m)

        for pt in point_results:
            raw_val = pt["values"].get(variable)
            if raw_val is None:
                continue

            if decimals == 0:
                val_str = f"{raw_val:.0f}"
            else:
                val_str = f"{raw_val:.{decimals}f}"

            tooltip_html = _make_point_tooltip_html(pt, var_label, val_str, unit_str)

            marker = folium.Marker(
                location=[pt["lat"], pt["lon"]],
                icon=_make_label_marker(raw_val, unit=unit_str, decimals=decimals),
                tooltip=folium.Tooltip(tooltip_html, sticky=True),
            )
            # Attach the raw value so the cluster JS above can read it via
            # m.options.tempValue when computing the cluster average
            marker.options = {"tempValue": raw_val}
            marker.add_to(cluster)

    # ── Plugins ───────────────────────────────────────────────────────────────
    MiniMap(
        toggle_display=True, position="bottomright",
        tile_layer="CartoDB positron",
        zoom_level_offset=-5, width=140, height=100
    ).add_to(m)
    MousePosition(
        position="bottomleft", separator="  |  ", prefix="📍 ",
        lat_formatter="function(n){return n.toFixed(5)+'°';}",
        lng_formatter="function(n){return n.toFixed(5)+'°';}"
    ).add_to(m)
    folium.LayerControl(collapsed=False, position="topright").add_to(m)

    # ── Custom HTML Overlays ──────────────────────────────────────────────────
    combined_notice = notice or climate_results.get("notice")
    m.get_root().header.add_child(Element(_css()))
    m.get_root().html.add_child(Element(
        _climate_stats_panel_html(
            region_name, variable, aggregated,
            time_label, points_sampled, combined_notice
        )
    ))
    # ── Bottom-Center Climate Scale Bar ───────────────────────────────────────
    m.get_root().html.add_child(Element(
        _climate_legend_html(variable, val_min, val_max, points_sampled)
    ))

    m.get_root().html.add_child(Element(_compass()))

    return m.get_root().render()