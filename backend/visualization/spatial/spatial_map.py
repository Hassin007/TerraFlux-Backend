"""
Universal publication-grade spatial map generation module using Matplotlib, Cartopy, and GeoPandas.
Renders high-resolution vector and raster maps with dynamic variable styling, colorbar legend,
and automatic ADM1 internal boundary line overlays for country-level maps.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from shapely.geometry import shape, MultiPolygon, Polygon
from shapely.ops import unary_union
from scipy.interpolate import griddata
from typing import Dict, Any, Optional, List, Tuple
import os

from ..common.theme import apply_figure_theme, get_theme
from ..common.labels import get_variable_info, format_header_banner, format_footer_banner
from ..common.presets import get_preset_figsize
from ..common.frame import draw_inner_card


def plot_spatial_climate_map(
    boundary_geojson: Dict[str, Any],
    climate_grid: Optional[List[Dict[str, Any]]] = None,
    variable: str = "temperature_2m_mean",
    region_name: str = "Region",
    time_label: str = "Historical Period",
    admin_level: int = 0,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
    show_adm1_lines: bool = True,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> plt.Figure:
    """
    Renders a publication-grade spatial map matching the exact layout requirements.
    
    Layout features:
      - Variable — Region Header with Date subtitle
      - Clipped boundary raster / interpolated climate surface
      - ADM1 internal division lines for country level (admin_level=0)
      - Side colorbar with units (°C, mm, km/h, etc.)
      - Metadata footer (Data: ERA5, Source: ECMWF, Projection: WGS84, Generated Date)
    """
    figsize, dpi, font_scale = get_preset_figsize(preset)
    
    # Projection: PlateCarree (WGS84)
    proj = ccrs.PlateCarree()
    
    # Create Figure with custom grid layout: [Map Area (0.75)] | [Colorbar Area (0.05)]
    fig = plt.figure(figsize=figsize, dpi=dpi)
    
    # Calculate bounds from GeoJSON
    geoms = []
    if "features" in boundary_geojson:
        for f in boundary_geojson["features"]:
            g = shape(f["geometry"])
            if g.is_valid and not g.is_empty:
                geoms.append(g)
    elif "geometry" in boundary_geojson:
        g = shape(boundary_geojson["geometry"])
        if g.is_valid:
            geoms.append(g)
            
    if not geoms:
        # Fallback empty figure
        ax = fig.add_subplot(1, 1, 1)
        ax.text(0.5, 0.5, "No valid boundary polygon available", ha="center", va="center")
        return fig

    poly_union = unary_union(geoms)
    min_lon, min_lat, max_lon, max_lat = poly_union.bounds
    
    # Add buffer around region for cartographic breathing room
    lon_span = max(0.1, max_lon - min_lon)
    lat_span = max(0.1, max_lat - min_lat)
    pad_lon = lon_span * 0.12
    pad_lat = lat_span * 0.12
    extent = [min_lon - pad_lon, max_lon + pad_lon, min_lat - pad_lat, max_lat + pad_lat]

    theme = get_theme(theme_name)
    # Inner Viewport Card container
    draw_inner_card(fig, rect=(0.05, 0.080, 0.90, 0.725), theme=theme)

    # Map Axes position inside inner card (elevated bottom margin for East longitude coordinate labels)
    ax_map = fig.add_axes([0.075, 0.135, 0.745, 0.640], projection=proj, zorder=1)
    apply_figure_theme(fig, ax_map, theme_name=theme_name, font_scale=font_scale)
    ax_map.patch.set_alpha(0)
    if hasattr(ax_map, "spines") and "geo" in ax_map.spines:
        ax_map.spines["geo"].set_visible(False)
    var_info = get_variable_info(variable)

    ax_map.set_extent(extent, crs=proj)

    # 1. Base Geographic Features
    ocean_fill = theme.get("card_fill", "#f0f7ff") if theme_name != "dark_modern" else "#0f172a"
    land_fill = "#f8fafc" if theme_name != "dark_modern" else "#1e293b"
    ax_map.add_feature(cfeature.LAND, facecolor=land_fill, zorder=1)
    ax_map.add_feature(cfeature.OCEAN, facecolor=ocean_fill, zorder=1)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#64748b", zorder=4)
    ax_map.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor="#475569", linestyle=":", zorder=4)

    # 2. Climate Grid Interpolation & Rendering
    mesh_contour = None
    data_min, data_max = None, None
    
    if climate_grid and len(climate_grid) >= 3:
        try:
            pts_lats = []
            pts_lons = []
            pts_vals = []
            for pt in climate_grid:
                lat = pt.get("lat")
                lon = pt.get("lon")
                # Look for variable in point dict, values subdict, summary, daily, or flat value
                val = None
                if "values" in pt and isinstance(pt["values"], dict) and variable in pt["values"]:
                    val = pt["values"][variable]
                elif variable in pt and pt[variable] is not None:
                    val = pt[variable]
                elif "summary" in pt and isinstance(pt["summary"], dict) and variable in pt["summary"]:
                    val = pt["summary"][variable].get("mean")
                elif "daily" in pt and isinstance(pt["daily"], dict) and variable in pt["daily"]:
                    nums = [v for v in pt["daily"][variable] if v is not None]
                    if nums:
                        val = np.mean(nums)
                elif "value" in pt and pt["value"] is not None:
                    val = pt["value"]
                elif "val" in pt and pt["val"] is not None:
                    val = pt["val"]
                
                if val is not None and not np.isnan(val) and lat is not None and lon is not None:
                    pts_lats.append(lat)
                    pts_lons.append(lon)
                    pts_vals.append(float(val))

            if len(pts_vals) >= 3:
                pts_lats = np.array(pts_lats)
                pts_lons = np.array(pts_lons)
                pts_vals = np.array(pts_vals)
                
                data_min = np.min(pts_vals)
                data_max = np.max(pts_vals)

                # High-res regular grid over bounding box
                grid_res = 120
                grid_lon = np.linspace(min_lon, max_lon, grid_res)
                grid_lat = np.linspace(min_lat, max_lat, grid_res)
                glon_2d, glat_2d = np.meshgrid(grid_lon, grid_lat)

                # RBF (Radial Basis Function) continuous interpolation for natural gradients
                try:
                    from scipy.interpolate import Rbf
                    rbf = Rbf(pts_lons, pts_lats, pts_vals, function="multiquadric", smooth=0.1)
                    grid_vals = rbf(glon_2d, glat_2d)
                except Exception:
                    grid_vals = griddata((pts_lons, pts_lats), pts_vals, (glon_2d, glat_2d), method="linear")
                    nan_mask = np.isnan(grid_vals)
                    if np.any(nan_mask):
                        grid_vals_nn = griddata((pts_lons, pts_lats), pts_vals, (glon_2d, glat_2d), method="nearest")
                        grid_vals[nan_mask] = grid_vals_nn[nan_mask]

                # Apply subtle Gaussian smoothing for polished contour lines
                from scipy.ndimage import gaussian_filter
                grid_vals = gaussian_filter(grid_vals, sigma=1.0)

                # Mask outside boundary polygon
                from matplotlib.path import Path as MplPath
                mask_2d = np.zeros(glon_2d.shape, dtype=bool)
                
                # Build compound path for polygon union
                def geom_to_path(geom):
                    if geom.geom_type == "Polygon":
                        return MplPath(np.asarray(geom.exterior.coords))
                    elif geom.geom_type == "MultiPolygon":
                        paths = [MplPath(np.asarray(p.exterior.coords)) for p in geom.geoms]
                        return paths
                    return None

                flat_points = np.column_stack((glon_2d.ravel(), glat_2d.ravel()))
                poly_path = geom_to_path(poly_union)
                
                if isinstance(poly_path, list):
                    inside = np.zeros(len(flat_points), dtype=bool)
                    for p in poly_path:
                        inside |= p.contains_points(flat_points)
                elif poly_path is not None:
                    inside = poly_path.contains_points(flat_points)
                else:
                    inside = np.ones(len(flat_points), dtype=bool)

                mask_2d = ~inside.reshape(glon_2d.shape)
                masked_grid = np.ma.masked_array(grid_vals, mask=mask_2d)

                # Color scale parameters
                c_min = vmin if vmin is not None else np.nanpercentile(pts_vals, 2)
                c_max = vmax if vmax is not None else np.nanpercentile(pts_vals, 98)
                if c_min == c_max:
                    c_min -= 1.0
                    c_max += 1.0
                    
                cmap = var_info["cmap"]
                levels = np.linspace(c_min, c_max, 25)

                mesh_contour = ax_map.contourf(
                    glon_2d, glat_2d, masked_grid,
                    levels=levels,
                    cmap=cmap,
                    extend="both",
                    transform=proj,
                    zorder=2,
                    alpha=0.92
                )
        except Exception as e:
            print(f"[spatial_map] Interpolation warning: {e}")

    # 3. ADM1 (State/Province) Division Lines for Country-Level (admin_level=0)
    if show_adm1_lines and admin_level <= 1:
        try:
            states_provinces = cfeature.NaturalEarthFeature(
                category="cultural",
                name="admin_1_states_provinces_lines",
                scale="10m",
                facecolor="none"
            )
            ax_map.add_feature(
                states_provinces,
                edgecolor="#475569" if theme_name != "dark_modern" else "#94a3b8",
                linewidth=0.65,
                linestyle="--",
                alpha=0.8,
                zorder=4
            )
        except Exception:
            pass

    # 4. Luminous Glowing Boundary Polygon Outline
    if poly_union.geom_type == "Polygon":
        polys = [poly_union]
    elif poly_union.geom_type == "MultiPolygon":
        polys = list(poly_union.geoms)
    else:
        polys = []

    is_dark = (theme_name == "dark_modern")
    glow_color_outer = "#38bdf8" if is_dark else "#0284c7"
    glow_color_mid   = "#0ea5e9" if is_dark else "#0369a1"
    core_color       = "#ffffff" if is_dark else "#0f172a"

    for p in polys:
        coords = np.asarray(p.exterior.coords)
        xs, ys = coords[:, 0], coords[:, 1]
        # Layer 1: Outer soft luminous halo
        ax_map.plot(xs, ys, color=glow_color_outer, linewidth=5.5, alpha=0.18, transform=proj, zorder=5)
        # Layer 2: Mid-level luminous glow
        ax_map.plot(xs, ys, color=glow_color_mid, linewidth=3.2, alpha=0.38, transform=proj, zorder=6)
        # Layer 3: Sharp crisp boundary core line
        ax_map.plot(xs, ys, color=core_color, linewidth=1.5, alpha=0.95, transform=proj, zorder=7)

    # 5. Gridlines with Coordinate Labels
    gl = ax_map.gridlines(
        crs=proj,
        draw_labels=True,
        linewidth=0.5,
        color=theme["grid_color"],
        alpha=0.6,
        linestyle="--"
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xpadding = 7
    gl.ypadding = 7
    gl.xlabel_style = {"size": int(8 * font_scale), "color": theme["dim_color"]}
    gl.ylabel_style = {"size": int(8 * font_scale), "color": theme["dim_color"]}

    # 6. Right-Side Colorbar Legend Matching Schematic
    if mesh_contour is not None:
        cax = fig.add_axes([0.845, 0.155, 0.020, 0.600])
        cbar = fig.colorbar(mesh_contour, cax=cax, orientation="vertical", extend="both")
        cbar.set_label(
            f"{var_info['title']} ({var_info['unit']})",
            fontsize=int(9.5 * font_scale),
            color=theme["text_color"],
            labelpad=10
        )
        cbar.ax.tick_params(colors=theme["dim_color"], labelsize=int(8.5 * font_scale))
        # Unit title above colorbar
        cax.set_title(var_info["unit"], fontsize=int(9.5 * font_scale), color=theme["text_color"], pad=8, fontweight="bold")
    else:
        # Visual notification on map that data layer was not present
        ax_map.text(
            0.5, 0.5,
            "Notice: Climate data layer unavailable for this query",
            transform=ax_map.transAxes,
            ha="center", va="center",
            fontsize=int(10 * font_scale),
            fontweight="bold",
            color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#fef2f2", edgecolor="#f87171", alpha=0.95),
            zorder=10
        )
        # Generic colorbar if no grid points
        cmap = plt.get_cmap(var_info["cmap"])
        norm = mpl.colors.Normalize(vmin=var_info["default_range"][0], vmax=var_info["default_range"][1])
        cax = fig.add_axes([0.845, 0.155, 0.020, 0.600])
        cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="vertical", extend="both")
        cbar.set_label(
            f"{var_info['title']} ({var_info['unit']})",
            fontsize=int(9.5 * font_scale),
            color=theme["text_color"],
            labelpad=10
        )
        cbar.ax.tick_params(colors=theme["dim_color"], labelsize=int(8.5 * font_scale))
        cax.set_title(var_info["unit"], fontsize=int(9.5 * font_scale), color=theme["text_color"], pad=8, fontweight="bold")


    # 7. Header and Footer Banners
    title = f"{var_info['title']} – {region_name}"
    subtitle = f"{time_label}"
    format_header_banner(fig, title, subtitle, theme, font_scale=font_scale)
    format_footer_banner(
        fig,
        data_source="ERA5 Reanalysis",
        projection="WGS84 (EPSG:4326)",
        theme=theme,
        font_scale=font_scale,
        show_projection=True
    )

    return fig
