"""Render publication maps using the saved climate surface and a shared color scale."""

import logging
from functools import lru_cache

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from cartopy.io import shapereader
from cartopy.mpl.path import shapely_to_path
from matplotlib.lines import Line2D
from matplotlib.image import NonUniformImage
from matplotlib.patches import FancyBboxPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import BboxTransformTo
from shapely import contains_xy, orient_polygons
from shapely.geometry import LineString, box
from shapely.ops import unary_union
from scipy.interpolate import Rbf, griddata
from scipy.ndimage import gaussian_filter

from backend.models.map_scale import MapColorScale
from backend.tools.map_surface import MapSurface, PreparedMapGeometry, boundary_geometry, mainland_view

from ..common.frame import load_brand_assets
from ..common.labels import format_footer_banner, get_variable_info
from ..common.presets import get_preset_figsize
from ..common.theme import get_theme


logger = logging.getLogger(__name__)
MAP_PANEL = (0.026, 0.099, 0.835, 0.702)
LEGEND_PANEL = (0.876, 0.099, 0.098, 0.702)


def _fit_text(fig, text, size, width, weight="normal"):
    path = TextPath((0, 0), text, size=size, prop={"weight": weight})
    required = path.get_extents().width
    return size * min(1, fig.get_figwidth() * 72 * width / required) if required > 0 else size


def _draw_header(fig, title, region_name, time_label, aggregation_mode, theme, scale, dark):
    asset = load_brand_assets().get("white_tf" if dark else "tf_mark")
    if asset is not None:
        logo_width = 0.048
        logo = fig.add_axes((0.026, 0.923, logo_width, 0.053))
        logo.imshow(asset)
        logo.set_axis_off()
    fig.text(0.079, 0.949, "TERRAFLUX", size=13.5 * scale, weight="bold",
             color=theme["text_color"], va="center")
    fig.text(0.216, 0.949, "│   PLANETARY INTELLIGENCE", size=9 * scale,
             color=theme["subtitle_color"], va="center")

    fig.text(0.026, 0.884, title, size=_fit_text(fig, title, 26 * scale, 0.948, "bold"),
             weight="bold", color=theme["text_color"], va="center")
    metadata = f"{region_name}   │   {time_label}"
    fig.text(0.026, 0.830, metadata, size=_fit_text(fig, metadata, 12.5 * scale, 0.948),
             color=theme["subtitle_color"], va="center")
    fig.add_artist(Line2D([0.026, 0.974], [0.813, 0.813], transform=fig.transFigure,
                          color=theme["border_color"], linewidth=0.65))

    reducer = {"min": "Lowest minimum", "max": "Peak maximum"}.get(aggregation_mode)
    if reducer:
        fig.text(0.969, 0.949, reducer, size=9.5 * scale, va="center", ha="right",
                 color="#d1fae5" if dark else "#215548",
                 bbox={"boxstyle": "round,pad=0.45,rounding_size=0.8",
                       "facecolor": "#173f37" if dark else "#e4eee3",
                       "edgecolor": "#4a7867" if dark else "#bad2bc", "linewidth": 0.65})


def _focus_geometry(geometry, points):
    # Keep the existing regional focus for countries with outlying territories.
    if geometry.geom_type != "MultiPolygon":
        return geometry
    parts = list(geometry.geoms)
    sample_lons = [lon for lon, _, _ in points]
    sample_lats = [lat for _, lat, _ in points]
    west, _, east, _ = geometry.bounds
    if east - west > 180:
        groups = [[part for part in parts if part.bounds[0] >= 0],
                  [part for part in parts if part.bounds[2] <= 0]]
        if sample_lons:
            chosen = groups[0 if np.mean(sample_lons) >= 0 else 1]
        else:
            chosen = max(groups, key=lambda group: sum(part.area for part in group))
        if chosen:
            return unary_union(chosen)
    elif sample_lons and sample_lats and east - west > 60 and np.ptp(sample_lons) < (east - west) * 0.75:
        samples = box(min(sample_lons) - 2, min(sample_lats) - 2, max(sample_lons) + 2, max(sample_lats) + 2)
        chosen = [part for part in parts if part.intersects(samples)]
        if chosen:
            return unary_union(chosen)
    return geometry


def _fit_extent(bounds, aspect):
    west, south, east, north = bounds
    width = max(east - west, 0.01) * 1.18
    height = max(north - south, 0.01) * 1.18
    width, height = min(360, max(width, height * aspect)), min(180, max(height, width / aspect))
    left = np.clip((west + east - width) / 2, -180, 180 - width)
    bottom = np.clip((south + north - height) / 2, -90, 90 - height)
    return left, left + width, bottom, bottom + height


@lru_cache(maxsize=1)
def _country_records():
    try:
        reader = shapereader.Reader(shapereader.natural_earth("110m", "cultural", "admin_0_countries"))
    except OSError as exc:
        logger.info("Country labels unavailable (%s)", type(exc).__name__)
        return ()
    try:
        return tuple((record.attributes["NAME"], record.geometry) for record in reader.records())
    finally:
        reader.close()


def _relative_luminance(rgb):
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


def _region_label_colors(layer, glyph_bounds, geometry, land_color):
    background = np.asarray(mpl.colors.to_rgb(land_color))
    if layer is not None:
        artist, (longitudes, latitudes, values, bounds) = layer
        west, south, east, north = bounds
        left, right, bottom, top = glyph_bounds
        x = np.linspace(left, right, 9)
        y = np.linspace(bottom, top, 3)
        columns = np.abs(longitudes[:, None] - x).argmin(axis=0)
        rows = np.abs(latitudes[:, None] - y).argmin(axis=0)
        colors = artist.to_rgba(values[np.ix_(rows, columns)])
        inside = contains_xy(geometry, x[None, :], y[:, None])
        covered = ((x >= west) & (x <= east))[None, :] & ((y >= south) & (y <= north))[:, None]
        alpha = (colors[..., 3] * inside * covered)[..., None]
        background = colors[..., :3] * alpha + background * (1 - alpha)

    luminance = np.ravel(_relative_luminance(background))
    candidates = ("#142536", "#ffffff")
    foregrounds = _relative_luminance(np.asarray([mpl.colors.to_rgb(color) for color in candidates]))[:, None]
    contrast = (np.maximum(luminance, foregrounds) + 0.05) / (np.minimum(luminance, foregrounds) + 0.05)
    # Prefer a color that holds up across the label on a varied surface.
    chosen = int(np.argmax(np.percentile(contrast, 25, axis=1)))
    return candidates[chosen], ("#fffaf2e6", "#142536e6")[chosen]


def _add_place_labels(ax, projection, extent, geometry, region_name, admin_level, scale, dark, layer, land_color):
    west, east, south, north = extent
    viewport = box(west, south, east, north)
    region = max(geometry.geoms, key=lambda part: part.area) if geometry.geom_type == "MultiPolygon" else geometry
    center = region.representative_point()
    if region.area / viewport.area > 0.045:
        label = " ".join(region_name.upper())
        row = region.intersection(LineString([(west, center.y), (east, center.y)]))
        segments = row.geoms if hasattr(row, "geoms") else [row]
        segment = next((part for part in segments if part.length and part.distance(center) < 1e-8), None)
        if segment is not None:
            point = segment.interpolate(0.5, normalized=True)
            width = 0.88 * MAP_PANEL[2] * segment.length / (east - west)
            size = _fit_text(ax.figure, label, 10 * scale, width, "bold")
            if size >= 5.5 * scale:
                text_path = TextPath((0, 0), label, size=size, prop={"weight": "bold"})
                panel = ax.get_position()
                half_width = text_path.get_extents().width * (east - west) / (144 * ax.figure.get_figwidth() * panel.width)
                half_height = size * (north - south) / (144 * ax.figure.get_figheight() * panel.height)
                glyph_bounds = (point.x - half_width, point.x + half_width, point.y - half_height, point.y + half_height)
                foreground, outline = _region_label_colors(layer, glyph_bounds, region, land_color)
                ax.text(point.x, point.y, label, transform=projection, color=foreground,
                        size=size, weight="bold", ha="center", va="center", clip_on=True, zorder=9,
                        path_effects=[path_effects.withStroke(linewidth=1.3, foreground=outline)])

    if admin_level != 0:
        return
    try:
        candidates = []
        for name, country in _country_records():
            if country.intersects(viewport):
                visible = country.intersection(viewport).difference(geometry)
                if visible.area > viewport.area * 0.035 and not country.covers(center):
                    candidates.append((visible.area, name, visible.representative_point()))
    except Exception:
        logger.warning("Country labels unavailable", exc_info=True)
        return

    for _, name, point in sorted(candidates, key=lambda entry: entry[0], reverse=True)[:4]:
        if not west + (east - west) * 0.07 < point.x < east - (east - west) * 0.07:
            continue
        if not south + (north - south) * 0.08 < point.y < north - (north - south) * 0.08:
            continue
        ax.text(point.x, point.y, " ".join(name.upper()), transform=projection,
                color="#a6b6c5" if dark else "#687074", ha="center", va="center",
                size=8 * scale, clip_on=True, zorder=8)


def _legacy_samples(points, variable):
    samples = []
    for point in points:
        try:
            value = point.get("values", {}).get(variable) if isinstance(point.get("values"), dict) else None
            if value is None:
                value = point.get(variable)
            if value is None and variable in (point.get("summary") or {}):
                value = point["summary"][variable].get("mean")
            if value is None and variable in (point.get("daily") or {}):
                observations = [item for item in point["daily"][variable] if item is not None]
                value = np.mean(observations) if observations else None
            if value is None:
                value = point.get("value", point.get("val"))
            sample = (float(point["lon"]), float(point["lat"]), float(value))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(sample).all():
            samples.append(sample)
    return samples


def _draw_legacy_surface(ax, projection, geometry, samples, cmap, norm, fixed_scale):
    lon, lat, values = np.asarray(samples).T
    west, south, east, north = geometry.bounds
    grid_lon, grid_lat = np.meshgrid(np.linspace(west, east, 120), np.linspace(south, north, 120))
    try:
        surface = Rbf(lon, lat, values, function="multiquadric", smooth=0.1)(grid_lon, grid_lat)
    except (ValueError, np.linalg.LinAlgError):
        try:
            surface = griddata((lon, lat), values, (grid_lon, grid_lat), method="linear")
        except (ValueError, RuntimeError):
            surface = np.full_like(grid_lon, np.nan)
        missing = np.isnan(surface)
        if missing.any():
            surface[missing] = griddata((lon, lat), values, (grid_lon[missing], grid_lat[missing]), method="nearest")
    masked = np.ma.masked_where(~contains_xy(geometry, grid_lon, grid_lat), gaussian_filter(surface, sigma=1.0))
    artist = ax.contourf(
        grid_lon, grid_lat, masked, cmap=cmap, norm=norm,
        levels=np.linspace(norm.vmin, norm.vmax, 256 if fixed_scale else 25),
        extend="both", transform=projection, zorder=2,
    )
    return artist, (grid_lon[0], grid_lat[:, 0], masked, geometry.bounds)


def _draw_scale(fig, cmap, norm, unit, map_color_scale, theme, dark, scale, legacy):
    card = FancyBboxPatch(
        LEGEND_PANEL[:2], *LEGEND_PANEL[2:], transform=fig.transFigure,
        boxstyle="round,pad=0,rounding_size=0.013", facecolor="#141d2b" if dark else "#f1f1ed",
        edgecolor=theme["border_color"] if dark else "#e5e5df", linewidth=0.7,
    )
    fig.add_artist(card)
    cax = fig.add_axes((0.901, 0.175, 0.020, 0.530), zorder=2)
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both" if legacy else "neither")
    cbar.outline.set_edgecolor(theme["dim_color"])
    cbar.outline.set_linewidth(0.55)
    cax.set_title(unit, fontsize=14 * scale, color=theme["text_color"], pad=10 * scale, weight="bold")
    cax.tick_params(axis="y", colors=theme["text_color"], labelsize=9.5 * scale,
                    length=3 * scale, width=0.6, pad=3 * scale)
    if map_color_scale:
        ticks = [stop for stop in map_color_scale.stops if stop.show_tick]
        if ticks:
            cbar.set_ticks([stop.value for stop in ticks], labels=[stop.label or f"{stop.value:g}" for stop in ticks])
    else:
        cbar.locator = mpl.ticker.MaxNLocator(nbins=6)
        cbar.update_ticks()


def plot_spatial_climate_map(
    boundary_geojson: dict,
    climate_grid: list[dict] | None = None,
    variable: str = "temperature_2m_mean",
    region_name: str = "Region",
    time_label: str = "Historical Period",
    admin_level: int = 0,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
    show_adm1_lines: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    map_color_scale: MapColorScale | None = None,
    map_surface: MapSurface | None = None,
    aggregation_mode: str = "mean",
    prepared_map_geometry: PreparedMapGeometry | None = None,
) -> plt.Figure:
    figsize, dpi, font_scale = get_preset_figsize(preset)
    scale = min(font_scale, figsize[0] / 9, figsize[1] / 5.3)
    theme = get_theme(theme_name)
    dark = theme_name == "dark_modern"
    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor=theme["bg_color"] if dark else "#faf8f3")
    proj = ccrs.PlateCarree()
    if prepared_map_geometry is None:
        geometry = boundary_geometry(boundary_geojson)
        view = mainland_view(geometry)
    else:
        geometry = prepared_map_geometry.geometry
        view = prepared_map_geometry.view

    if geometry.is_empty:
        ax = fig.add_subplot()
        ax.text(0.5, 0.5, "No valid boundary polygon available", ha="center", va="center")
        return fig

    samples = _legacy_samples(climate_grid or [], variable)
    is_mainland = view is not geometry
    focus = view if is_mainland else _focus_geometry(geometry, samples)
    aspect = figsize[0] * MAP_PANEL[2] / (figsize[1] * MAP_PANEL[3])
    extent = _fit_extent(focus.bounds, aspect)
    ax = fig.add_axes(MAP_PANEL, projection=proj, facecolor="#182938" if dark else "#e4edf0")
    ax.set_extent(extent, crs=proj)
    rounded = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.012")
    ax.set_boundary(BboxTransformTo(ax.viewLim).transform_path(rounded.get_path()))
    ax.spines["geo"].set_edgecolor(theme["border_color"] if dark else "#d8dad4")
    ax.spines["geo"].set_linewidth(0.85)

    land_color = "#23313b" if dark else "#f3f0e8"
    ax.add_feature(cfeature.LAND, facecolor=land_color, zorder=1)
    context_edge = "#627282" if dark else "#a8aeae"
    ax.add_feature(cfeature.COASTLINE, linewidth=0.43, edgecolor=context_edge, zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.47, edgecolor=context_edge, zorder=3)
    if show_adm1_lines and admin_level <= 1:
        adm1 = cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none")
        ax.add_feature(adm1, edgecolor=context_edge, linewidth=0.38, alpha=0.6, linestyle=":", zorder=4)

    var_info = get_variable_info(variable)
    cmap = plt.get_cmap(var_info["cmap"])
    if map_color_scale:
        stops = map_color_scale.stops
        norm = mpl.colors.Normalize(stops[0].value, stops[-1].value, clip=True)
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            "interactive_map", [(float(norm(stop.value)), stop.color) for stop in stops], N=1024,
        )
    else:
        low, high = var_info["default_range"]
        if samples:
            low, high = np.percentile(np.asarray(samples)[:, 2], [2, 98])
        vmin, vmax = vmin if vmin is not None else low, vmax if vmax is not None else high
        if vmin >= vmax:
            vmin, vmax = vmin - 1, vmin + 1
        norm = mpl.colors.Normalize(vmin, vmax)

    clip_path = shapely_to_path(orient_polygons(view))
    if map_surface is not None and map_surface.source == "gee_tiles":
        west, south, east, north = map_surface.bounds
        artist = ax.imshow(map_surface.values, origin="upper", extent=(west, east, south, north),
                           transform=proj, interpolation="nearest", cmap=cmap, norm=norm, zorder=2)
        height, width = map_surface.values.shape
        longitudes = west + (np.arange(width) + 0.5) * (east - west) / width
        latitudes = north - (np.arange(height) + 0.5) * (north - south) / height
        grid = (longitudes, latitudes, map_surface.values, map_surface.bounds)
    elif map_surface is not None:
        # The canvas already provides geographic axes. Draw them directly in
        # Plate Carree data coordinates so Cartopy cannot wrap the mesh at 180°.
        west, south, east, north = map_surface.bounds
        artist = NonUniformImage(ax, extent=(west, east, south, north), cmap=cmap, norm=norm,
                                 interpolation="bilinear", zorder=2)
        artist.set_data(map_surface.longitudes, map_surface.latitudes[::-1], map_surface.values[::-1])
        ax.add_image(artist)
        grid = (map_surface.longitudes, map_surface.latitudes, map_surface.values, map_surface.bounds)
    elif len(samples) >= 3:
        artist, grid = _draw_legacy_surface(ax, proj, focus, samples, cmap, norm, map_color_scale is not None)
    else:
        artist = None
        ax.text(0.5, 0.5, "Climate data unavailable", transform=ax.transAxes, color=theme["text_color"],
                ha="center", va="center", fontsize=10 * scale, zorder=10)
    if artist is not None:
        artist.set_clip_box(ax.bbox)
        artist.set_clip_path(clip_path, ax.transData)

    ax.add_geometries([view], crs=proj, facecolor="none", edgecolor="#f8fafc" if dark else "#172a38",
                      linewidth=1.05 * max(0.6, scale), zorder=6)
    gl = ax.gridlines(crs=proj, draw_labels=True, linewidth=0.42, color="#748392" if dark else "#aab6ba",
                      alpha=0.37, linestyle=":", zorder=5, x_inline=False, y_inline=False)
    gl.top_labels = gl.right_labels = False
    gl.xpadding = gl.ypadding = -6 * scale
    gl.xlabel_style = gl.ylabel_style = {"size": 9 * scale, "color": theme["text_color"]}
    gl.xlocator = mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
    gl.ylocator = mpl.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])

    layer = (artist, grid) if artist is not None else None
    _add_place_labels(ax, proj, extent, focus, region_name, admin_level, scale, dark, layer, land_color)
    location = f"{region_name} (mainland view)" if is_mainland else region_name
    _draw_header(fig, var_info["title"], location, time_label, aggregation_mode, theme, scale, dark)
    _draw_scale(fig, cmap, norm, map_color_scale.unit if map_color_scale else var_info["unit"],
                map_color_scale, theme, dark, scale, legacy=map_surface is None)
    format_footer_banner(fig, data_source="ERA5 Reanalysis", projection="WGS84 (EPSG:4326)",
                         theme=theme, font_scale=font_scale, show_projection=True)
    return fig
