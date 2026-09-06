"""
Feature 3: Figure Rendering Tool for the TerraFlux Agent.

Wraps the existing visualization subsystem (backend/visualization/) as an
agent-callable function. Resolves a region internally via resolve_region(),
loads historical climate data via the visualization data pipeline, renders
the requested figure type, exports to a file, and returns a FigureResult.

This tool does NOT depend on Feature 2 (get_climate_stats). Both tools
independently call resolve_region() and use separate data paths:
  - Feature 2 uses the Climate Sampling Engine (grid-sampled aggregates)
  - Feature 3 uses visualization/data.py (point-based historical series)
"""

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from backend.config import settings
from backend.models.agent import (
    RegionResolution,
    RegionNotFoundError,
    InvalidVariableError,
    InvalidFigureTypeError,
    FigureRenderError,
    FigureResult,
)
from backend.models.intent import canonicalize_climate_variable
from .resolve_region import resolve_region
from backend.tools.boundary_tool import get_centroid
from backend.tools.openmeteo_client import clamp_historical_date
from backend.visualization.registry import FIGURE_CATALOG, render_figure_by_type
from backend.visualization.common.labels import VARIABLE_METADATA
from backend.visualization.common.export import export_figure_to_buffer, MATPLOTLIB_RENDER_LOCK

logger = logging.getLogger("agent.render_figure")

# ── Constants ────────────────────────────────────────────────────────────────

# The six in-scope chart types (spatial_map is explicitly excluded per SDD)
SUPPORTED_FIGURE_TYPES = {"trend", "anomaly", "climatology", "precipitation", "distribution", "heatmap"}

ALLOWED_OUTPUT_FORMATS = {"png", "svg", "pdf"}
ALLOWED_DPI_VALUES = {150, 300, 600}

# Scratch output directory (treated as disposable per NFR-4)
FIGURES_OUTPUT_DIR = Path(settings.CACHE_DIR).parent / "figures_output"


def render_figure(
    figure_type: str,
    region_name: str,
    variable: str,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    country_code: str = "WLD",
    admin_level: int = 1,
    baseline_period: str = "1991-2020",
    theme: str = "publication_light",
    preset: str = "presentation_16_9",
    output_format: str = "png",
    dpi: int = 300,
    output_dir: Optional[Union[Path, str]] = None,
) -> FigureResult:
    """
    Resolves the named region (internally, via resolve_region), loads
    its historical climate series, renders the requested figure type,
    and saves the result to the scratch output directory.

    Raises:
        RegionNotFoundError       — same exception as Features 1 and 2, bubbled up unchanged
        InvalidFigureTypeError    — figure_type not in the six-type catalog
        InvalidVariableError      — same exception type as Feature 2, reused as-is
        FigureRenderError         — the underlying matplotlib generator failed
    """
    # ── Step 0: Resolve year defaults (rolling 1-year window) ────────────
    now_year = datetime.now().year
    if start_year is None:
        start_year = now_year - 1
    if end_year is None:
        end_year = now_year

    logger.info(
        f"render_figure invoked: type='{figure_type}', region='{region_name}', "
        f"variable='{variable}', years={start_year}-{end_year}"
    )

    # ── Step 1: Validate figure_type ─────────────────────────────────────
    fig_type = figure_type.lower().strip()
    if fig_type == "spatial_map":
        raise InvalidFigureTypeError(
            "Map-style spatial figures are not supported yet by this tool. "
            f"Supported figure types are: {sorted(SUPPORTED_FIGURE_TYPES)}"
        )
    if fig_type not in SUPPORTED_FIGURE_TYPES:
        raise InvalidFigureTypeError(
            f"Invalid figure type '{figure_type}'. "
            f"Supported figure types are: {sorted(SUPPORTED_FIGURE_TYPES)}"
        )

    # ── Step 2: Canonicalize and Validate variable ───────────────────────
    canonical_var = canonicalize_climate_variable(variable)
    if canonical_var:
        variable = canonical_var

    if variable not in VARIABLE_METADATA:
        valid_vars = sorted(VARIABLE_METADATA.keys())
        raise InvalidVariableError(
            f"Invalid climate variable '{variable}'. "
            f"Supported variables for figure rendering are: {valid_vars}"
        )

    # ── Step 3: Validate output_format and dpi ───────────────────────────
    fmt = output_format.lower().strip()
    if fmt not in ALLOWED_OUTPUT_FORMATS:
        fmt = "png"
        logger.warning(f"Invalid output_format '{output_format}', defaulting to 'png'")

    if dpi not in ALLOWED_DPI_VALUES:
        logger.warning(f"Invalid dpi '{dpi}', clamping to closest allowed value")
        dpi = min(ALLOWED_DPI_VALUES, key=lambda x: abs(x - dpi))

    # ── Step 4: Resolve region boundary ──────────────────────────────────
    try:
        region_resolution = resolve_region(
            region_name=region_name,
            country_code=country_code,
            admin_level=admin_level,
        )
    except RegionNotFoundError:
        raise
    except Exception as e:
        logger.error(f"render_figure encountered unexpected error in resolve_region: {e}")
        raise RegionNotFoundError(f"Error resolving region '{region_name}': {str(e)}") from e

    # ── Step 5: Extract centroid from boundary ───────────────────────────
    boundary_geojson = region_resolution.geojson
    try:
        lat, lon = get_centroid(boundary_geojson)
    except Exception as e:
        logger.error(f"Failed to extract centroid from boundary: {e}")
        raise FigureRenderError(f"Could not determine coordinates for '{region_name}': {e}") from e

    # ── Step 6: Compute year-range clamping ──────────────────────────────
    start_date_str = f"{start_year}-01-01"
    end_date_str = f"{end_year}-12-31"
    clamped_start, clamped_end = clamp_historical_date(start_date_str, end_date_str)

    # Extract actual covered years from clamped dates
    covered_start_year = int(clamped_start[:4])
    covered_end_year = int(clamped_end[:4])

    coverage_adjusted = (covered_start_year != start_year) or (covered_end_year != end_year)
    coverage_notice = None
    if coverage_adjusted:
        notices = []
        if covered_start_year != start_year:
            notices.append(
                f"Data starts at {covered_start_year} (requested {start_year}); "
                "ERA5 archive begins in 1940."
            )
        if covered_end_year != end_year:
            notices.append(
                f"Data ends at {covered_end_year} (requested {end_year}); "
                "archive may not extend to the requested year."
            )
        coverage_notice = " ".join(notices)

    # ── Step 7 & 8: Thread-Safe Render & Export via Visualization Subsystem ──
    target_output_dir = Path(output_dir or FIGURES_OUTPUT_DIR)
    target_output_dir.mkdir(parents=True, exist_ok=True)

    safe_region = re.sub(r"[^\w\-]", "_", region_resolution.region_name.lower())
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_region}_{variable}_{fig_type}_{covered_start_year}_{covered_end_year}_{timestamp}.{fmt}"
    file_path = target_output_dir / filename

    with MATPLOTLIB_RENDER_LOCK:
        fig = None
        try:
            fig = render_figure_by_type(
                figure_type=fig_type,
                region_name=region_resolution.region_name,
                latitude=lat,
                longitude=lon,
                variable=variable,
                start_year=covered_start_year,
                end_year=covered_end_year,
                baseline_period=baseline_period,
                preset=preset,
                theme=theme,
            )
            buf = export_figure_to_buffer(fig, format_type=fmt, dpi=dpi)
            file_path.write_bytes(buf.getvalue())
        except FigureRenderError:
            raise
        except Exception as e:
            logger.error(f"Figure render/export failed: {e}", exc_info=True)
            raise FigureRenderError(
                f"Figure rendering/export failed for '{fig_type}' ({variable}, "
                f"{region_resolution.region_name}): {str(e)}"
            ) from e
        finally:
            if fig is not None:
                import matplotlib.pyplot as plt
                plt.close(fig)

    logger.info(
        f"render_figure succeeded: type='{fig_type}', region='{region_resolution.region_name}', "
        f"file='{file_path}', coverage_adjusted={coverage_adjusted}"
    )

    # ── Step 9: Return result ────────────────────────────────────────────
    return FigureResult(
        figure_type=fig_type,
        region_name=region_resolution.region_name,
        country_code=region_resolution.country_code,
        variable=variable,
        file_path=str(file_path),
        output_format=fmt,
        dpi=dpi,
        years_requested=(start_year, end_year),
        years_covered=(covered_start_year, covered_end_year),
        coverage_adjusted=coverage_adjusted,
        coverage_notice=coverage_notice,
        region_fallback_used=region_resolution.fallback_used,
        region_notice=region_resolution.notice,
    )
