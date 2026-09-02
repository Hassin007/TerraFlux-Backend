"""
Precipitation-specific spatial map visualization wrapper.
"""

from typing import Dict, Any, Optional, List
import matplotlib.pyplot as plt
from .spatial_map import plot_spatial_climate_map


def plot_precipitation_map(
    boundary_geojson: Dict[str, Any],
    climate_grid: Optional[List[Dict[str, Any]]] = None,
    region_name: str = "Region",
    time_label: str = "Historical Period",
    admin_level: int = 0,
    preset: str = "presentation_16_9",
    theme_name: str = "publication_light",
    show_adm1_lines: bool = True,
) -> plt.Figure:
    return plot_spatial_climate_map(
        boundary_geojson=boundary_geojson,
        climate_grid=climate_grid,
        variable="precipitation_sum",
        region_name=region_name,
        time_label=time_label,
        admin_level=admin_level,
        preset=preset,
        theme_name=theme_name,
        show_adm1_lines=show_adm1_lines,
    )
