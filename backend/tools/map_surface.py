"""Boundary geometry and numerical surfaces for exporting an active climate layer."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely.geometry import box, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


@dataclass(frozen=True)
class PreparedMapGeometry:
    geometry: BaseGeometry
    view: BaseGeometry


@dataclass(frozen=True)
class MapSurface:
    values: np.ma.MaskedArray
    bounds: tuple[float, float, float, float]  # west, south, east, north
    source: Literal["gee_tiles", "canvas_sampling"]
    longitudes: np.ndarray | None = None
    latitudes: np.ndarray | None = None


def boundary_geometry(geojson: dict):
    features = geojson.get("features", [geojson])
    polygons = [shape(feature["geometry"]) for feature in features if feature.get("geometry")]
    return unary_union([geom for geom in polygons if geom.is_valid and geom.geom_type in {"Polygon", "MultiPolygon"}])


def mainland_view(geometry):
    """Focus countries with a large mainland and distant overseas territories."""
    if geometry.geom_type != "MultiPolygon" or geometry.bounds[2] - geometry.bounds[0] <= 180:
        return geometry
    mainland = max(geometry.geoms, key=lambda part: part.area)
    west, south, east, north = mainland.bounds
    if east - west < 25 or mainland.area < geometry.area * 2 / 3:
        return geometry
    window = box(west - 5, south - 5, east + 5, north + 5)
    return unary_union([part for part in geometry.geoms if part.intersects(window)])


def interpolate_canvas_samples(boundary, points: list[dict]) -> MapSurface:
    """Mirror the WebGIS canvas grid and inverse-distance weights in colormaps.ts."""
    west, south, east, north = boundary.bounds
    pad_x = max(0.01, (east - west) * 0.015)
    pad_y = max(0.01, (north - south) * 0.015)
    bounds = (west - pad_x, max(-85.0, south - pad_y), east + pad_x, min(85.0, north + pad_y))
    if not bounds[1] < bounds[3]:
        raise ValueError("Canvas bounds are outside Web Mercator.")

    samples = []
    for point in points:
        try:
            sample = tuple(float(point[key]) for key in ("lon", "lat", "value"))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(sample).all():
            samples.append(sample)
    if len(samples) < 2:
        raise ValueError("At least two usable grid samples are required.")

    longitudes = np.linspace(bounds[0], bounds[2], 200)
    mercator_south, mercator_north = np.log(np.tan(np.pi / 4 + np.radians([bounds[1], bounds[3]]) / 2))
    mercator_rows = np.linspace(mercator_north, mercator_south, 200)
    latitudes = np.degrees(2 * np.arctan(np.exp(mercator_rows)) - np.pi / 2)
    lon, lat = np.meshgrid(longitudes, latitudes)
    numerator = np.zeros_like(lon)
    denominator = np.zeros_like(lon)
    exact = np.full_like(lon, np.nan)
    for point_lon, point_lat, value in samples:
        distance = ((lon - point_lon) * np.cos(np.radians((lat + point_lat) / 2))) ** 2 + (lat - point_lat) ** 2
        exact[(distance < 1e-7) & np.isnan(exact)] = value
        weight = 1 / (distance + 0.015) ** 1.05
        numerator += value * weight
        denominator += weight

    values = np.ma.masked_invalid(np.where(np.isnan(exact), numerator / denominator, exact))
    return MapSurface(values, bounds, "canvas_sampling", longitudes, latitudes)
