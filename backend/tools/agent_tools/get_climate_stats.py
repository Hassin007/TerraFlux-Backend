import logging
from typing import List, Optional, Tuple

from backend.config import settings

from backend.models.agent import (
    RegionResolution,
    RegionNotFoundError,
    InvalidVariableError,
    ClimateDataUnavailableError,
    VariableStats,
    ClimateStatsResult
)
from .resolve_region import resolve_region
from backend.tools.climate_tool import sample_climate_grid
from backend.tools.openmeteo_client import clamp_historical_date
from backend.models.intent import ClimateVariable, canonicalize_climate_variable

logger = logging.getLogger("agent.get_climate_stats")


def get_climate_stats(
    region_name: str,
    variables: List[str],
    start_date: str,
    end_date: str,
    country_code: str = "WLD",
    admin_level: int = 1,
    grid_size: int = 4,
    aggregation_mode: str = "mean",
) -> ClimateStatsResult:
    """
    Retrieves climate statistics (mean, min, max, std_dev) for one or more climate variables over a date range for a named region.
    The region boundary is resolved internally — you do NOT need to call resolve_region first.

    Args:
        region_name: Name of the region to sample (e.g. "Gaza", "Sindh", "France").
        variables: One or more climate variables from the catalog (e.g. ["temperature_2m_mean"], ["precipitation_sum"]).
        start_date: Start date formatted as YYYY-MM-DD (e.g. "2023-01-01").
        end_date: End date formatted as YYYY-MM-DD (e.g. "2023-12-31").
        country_code: 3-letter ISO code if known (default "WLD").
        admin_level: Admin level (1 for state/province, 2 for district/county).
        grid_size: Spatial grid density (default 4).
        aggregation_mode: Temporal reducer for state variables ('mean', 'max', or 'min').
            - 'mean' (Default): Computes the time-average (e.g. typical daily mean temperature, mean daily high/low).
            - 'max' (Peak Extreme): Computes the absolute maximum peak reached during the time window (use when asked about heatwaves, hottest days, peak records, or all-time highs).
            - 'min' (Lowest Extreme): Computes the absolute minimum lowest value reached during the time window (use when asked about freezes, cold snaps, coldest nights, or all-time lows).
            Note: For cumulative variables like precipitation_sum, the cumulative total sum is always computed.

    Raises:
        RegionNotFoundError         — boundary resolution failed for the named region
        InvalidVariableError        — a requested variable isn't in the supported catalog
        ClimateDataUnavailableError — data fetch failed after all internal retries
    """
    # Canonicalize and validate variables against the supported ClimateVariable enum
    variables = [canonicalize_climate_variable(v) or v for v in variables]
    valid_variables = {var.value for var in ClimateVariable}
    invalid_vars = [var for var in variables if var not in valid_variables]
    if invalid_vars:
        valid_list = sorted(list(valid_variables))
        raise InvalidVariableError(
            f"Invalid climate variable(s): {invalid_vars}. "
            f"Supported variables are: {valid_list}"
        )

    # Validate that at least one variable is specified
    if not variables:
        raise InvalidVariableError("At least one climate variable must be specified")

    logger.info(f"get_climate_stats invoked for region='{region_name}', "
                f"variables={variables}, date_range={start_date} to {end_date}, mode={aggregation_mode}")

    # Check if date range needs clamping (using the same logic as the climate engine)
    clamped_start_date, clamped_end_date = clamp_historical_date(start_date, end_date)
    date_range_adjusted = (clamped_start_date != start_date) or (clamped_end_date != end_date)
    date_range_notice = None
    if date_range_adjusted:
        if clamped_start_date != start_date and start_date < "1940-01-01":
            date_range_notice = "requested start date was before 1940-01-01; results are for the earliest available date"
        elif clamped_end_date != end_date:
            date_range_notice = "requested end date was in the future; results are for the closest available date"
        elif clamped_start_date != start_date:
            date_range_notice = "requested start date was before 1940-01-01; results are for the earliest available date"

    # Step 1: Resolve the region boundary (internal function call, not tool call)
    try:
        region_resolution = resolve_region(
            region_name=region_name,
            country_code=country_code,
            admin_level=admin_level,
        )
    except RegionNotFoundError:
        # Re-raise the same exception - don't catch and hide it
        raise
    except Exception as e:
        logger.error(f"get_climate_stats encountered unexpected error in resolve_region: {e}")
        raise RegionNotFoundError(f"Error resolving region '{region_name}': {str(e)}") from e

    # Step 2: Extract boundary geojson from the resolution result
    boundary_geojson = region_resolution.geojson

    # Step 3: Clamp grid size to configured limits
    clamped_grid_size = max(1, min(grid_size, settings.CLIMATE_GRID_SIZE_MAX))

    # Step 4: Call the climate engine router to sample and aggregate data
    # Use the clamped dates that were actually sent to the API
    try:
        from backend.tools.climate_router import route_spatial_grid, get_routing_decision
        decision = get_routing_decision(clamped_start_date, clamped_end_date, variables)
        if decision.get("engine") == "unsupported":
            raise InvalidVariableError(decision.get("reason", "Variable unsupported for multi-decadal query."))

        climate_result = route_spatial_grid(
            boundary_geojson=boundary_geojson,
            variables=variables,
            start_date=clamped_start_date,
            end_date=clamped_end_date,
            grid_size=clamped_grid_size,
            region_id=region_name.lower().replace(" ", "_"),
            aggregation_mode=aggregation_mode,
        )
    except InvalidVariableError:
        raise
    except Exception as e:
        logger.error(f"get_climate_stats encountered error in route_spatial_grid: {e}")
        raise ClimateDataUnavailableError(f"Climate data fetch failed: {str(e)}") from e

    # Step 5: Check if climate data fetch returned an error status
    if climate_result.get("status") == "error":
        error_msg = climate_result.get("message", "Unknown error in climate data fetch")
        logger.error(f"Climate data fetch returned error status: {error_msg}")
        raise ClimateDataUnavailableError(error_msg)

    # Step 6: Extract aggregated statistics for each requested variable
    aggregated_data = climate_result.get("aggregated", {})
    variable_stats_list = []

    for variable in variables:
        if variable in aggregated_data:
            stats = aggregated_data[variable]
            # Handle case where stats might be None or missing fields
            if (
                stats
                and all(stats.get(key) is not None for key in ["mean", "min", "max", "std"])
            ):
                variable_stat = VariableStats(
                    variable=variable,
                    unit=stats.get("unit", ""),
                    mean=float(stats["mean"]),
                    minimum=float(stats["min"]),
                    maximum=float(stats["max"]),
                    std_dev=float(stats["std"]),
                    aggregation_mode=aggregation_mode,
                )
                variable_stats_list.append(variable_stat)
            else:
                # If data is missing for this variable, create empty stats
                logger.warning(f"Missing or incomplete data for variable '{variable}'")
                variable_stat = VariableStats(
                    variable=variable,
                    unit="",
                    mean=0.0,
                    minimum=0.0,
                    maximum=0.0,
                    std_dev=0.0,
                    aggregation_mode=aggregation_mode,
                )
                variable_stats_list.append(variable_stat)
        else:
            # Variable not found in aggregated data
            logger.warning(f"Variable '{variable}' not found in climate result")
            variable_stat = VariableStats(
                variable=variable,
                unit="",
                mean=0.0,
                minimum=0.0,
                maximum=0.0,
                std_dev=0.0,
                aggregation_mode=aggregation_mode,
            )
            variable_stats_list.append(variable_stat)

    # Step 7: Determine sampling method from climate result
    status = climate_result.get("status", "error")
    if status == "fallback_centroid":
        sampling_method = "centroid_fallback"
    elif status == "success":
        sampling_method = "grid"
    else:
        # Default to grid if status is unclear but we got this far
        sampling_method = "grid"
        logger.warning(f"Unclear climate result status '{status}', defaulting to grid sampling")

    # Step 8: Prepare the final result
    result = ClimateStatsResult(
        region_name=region_resolution.region_name,
        country_code=region_resolution.country_code,
        admin_level=region_resolution.admin_level,
        start_date=start_date,  # Return original requested dates
        end_date=end_date,      # Return original requested dates
        variables=variable_stats_list,
        aggregation_mode=aggregation_mode,
        sampling_method=sampling_method,
        valid_sample_points=climate_result.get("points_sampled", 0),
        region_fallback_used=region_resolution.fallback_used,
        region_notice=region_resolution.notice,
        date_range_adjusted=date_range_adjusted,
        date_range_notice=date_range_notice,
    )

    logger.info(
        f"get_climate_stats succeeded for '{region_name}': "
        f"sampled {climate_result.get('points_sampled', 0)} points, "
        f"method={sampling_method}, region_fallback={region_resolution.fallback_used}, "
        f"date_range_adjusted={date_range_adjusted}"
    )

    return result