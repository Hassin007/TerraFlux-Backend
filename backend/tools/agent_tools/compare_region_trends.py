"""
Feature 4: Multi-Region Climate Trend Comparison Tool for the TerraFlux Agent.

Computes OLS trend slopes, 95% confidence intervals, and statistical significance
across multiple regions in deterministic Python code.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from backend.config import settings
from backend.models.agent import (
    RegionTrend,
    CompareRegionTrendsResult,
    InvalidVariableError,
    InsufficientDataForTrendError,
    RegionNotFoundError,
)
from backend.models.intent import canonicalize_climate_variable
from backend.tools.agent_tools.resolve_region import resolve_region
from backend.tools.boundary_tool import get_centroid
from backend.tools.openmeteo_client import clamp_historical_date
from backend.visualization.data import fetch_historical_climate_series, build_climate_dataframe
from backend.visualization.common.labels import VARIABLE_METADATA
from backend.tools.trend_math import compute_ols_trend

logger = logging.getLogger("agent.compare_region_trends")


def _process_single_region(
    name: str,
    country_code: str,
    admin_level: int,
    clamped_start: str,
    clamped_end: str,
    variable: str,
    agg_type: str,
    unit: str,
    covered_start_year: int,
    covered_end_year: int,
) -> Tuple[bool, str, Optional[RegionTrend], Optional[str]]:
    """
    Worker task to resolve, fetch, and calculate the OLS trend for a single region.
    Returns (success: bool, region_name: str, trend_record: Optional[RegionTrend], error_msg: Optional[str]).
    """
    try:
        logger.info(f"Processing trend for region: '{name}'")
        # Step A: Resolve region boundary
        region_res = resolve_region(
            region_name=name,
            country_code=country_code,
            admin_level=admin_level,
        )

        # Step B: Get centroid coordinates
        lat, lon = get_centroid(region_res.geojson)

        # Step C: Fetch historical series (dispatched via Intelligent Climate Router to GEE/Open-Meteo)
        raw_data = fetch_historical_climate_series(
            latitude=lat,
            longitude=lon,
            start_date=clamped_start,
            end_date=clamped_end,
            variables=[variable],
        )
        df_daily = build_climate_dataframe(raw_data.get("daily", {}))

        if df_daily.empty or variable not in df_daily.columns:
            raise InsufficientDataForTrendError(
                f"No climate observations returned for region '{name}' ({variable})."
            )

        # Step D: Aggregate to monthly series (matches trend chart data path)
        agg_func = "sum" if agg_type == "sum" or "precipitation" in variable or "radiation" in variable else "mean"
        df_monthly = df_daily.groupby(pd.Grouper(key="time", freq="MS"))[variable].agg(agg_func).reset_index()
        y_vals = df_monthly[variable].values

        # Step E: Compute OLS slope, SE, 95% CI and significance
        ols = compute_ols_trend(
            y_vals=y_vals,
            steps_per_decade=120.0,  # 12 months/yr * 10 yrs = 120 steps/decade
            min_valid_points=2,
        )

        trend_record = RegionTrend(
            region_name=region_res.region_name,
            variable=variable,
            slope_per_decade=round(ols["slope_per_decade"], 4),
            unit=unit,
            confidence_interval=(
                round(ols["confidence_interval"][0], 4),
                round(ols["confidence_interval"][1], 4),
            ),
            significant=ols["significant"],
            years_covered=(covered_start_year, covered_end_year),
            region_fallback_used=region_res.fallback_used,
        )
        logger.info(
            f"Successfully computed trend for '{region_res.region_name}': "
            f"slope={trend_record.slope_per_decade} {unit}/decade, significant={trend_record.significant}"
        )
        return True, name, trend_record, None

    except Exception as e:
        logger.warning(f"Failed to compute trend for region '{name}': {e}")
        return False, name, None, str(e)


def compare_region_trends(
    region_names: List[str],
    variable: str,
    start_year: int,
    end_year: int,
    country_code: str = "WLD",
    admin_level: int = 1,
) -> CompareRegionTrendsResult:
    """
    For each region: resolves it internally, loads its historical series,
    fits an OLS trend line, and computes whether the trend is statistically
    significant (95% CI excludes zero). Regions that fail to resolve or
    have insufficient data are skipped and reported in failed_regions rather
    than aborting the call.

    Raises:
        InvalidVariableError: If variable is not supported.
        ValueError: If region_names is empty or start_year > end_year.
    """
    # 1. Input validation & Canonicalization (FR-9, Section 5.3)
    if not region_names:
        raise ValueError("region_names must not be empty.")
    if start_year > end_year:
        raise ValueError(f"start_year ({start_year}) cannot be after end_year ({end_year}).")

    canonical_var = canonicalize_climate_variable(variable)
    if canonical_var:
        variable = canonical_var

    var_meta = VARIABLE_METADATA.get(variable)
    if not var_meta:
        valid_vars = sorted(list(VARIABLE_METADATA.keys()))
        raise InvalidVariableError(
            f"Invalid climate variable '{variable}'. "
            f"Supported variables for comparison are: {valid_vars}"
        )

    unit = var_meta.get("unit", "")
    agg_type = var_meta.get("agg_type", "mean")

    # 2. Date range clamping & multi-decadal compatibility
    start_date_str = f"{start_year}-01-01"
    end_date_str = f"{end_year}-12-31"
    clamped_start, clamped_end = clamp_historical_date(start_date_str, end_date_str)
    covered_start_year = int(clamped_start[:4])
    covered_end_year = int(clamped_end[:4])

    from backend.tools.climate_router import get_routing_decision
    decision = get_routing_decision(clamped_start, clamped_end, [variable])
    if decision.get("engine") == "unsupported":
        raise InvalidVariableError(decision.get("reason", "Variable unsupported for multi-decadal query."))

    results: List[RegionTrend] = []
    failed_regions: List[str] = []

    # 3. Process regions concurrently with bounded worker pool (NFR-2)
    max_workers = min(len(region_names), getattr(settings, "COMPARE_REGIONS_MAX_WORKERS", 5))
    if max_workers <= 1:
        for name in region_names:
            success, orig_name, record, _ = _process_single_region(
                name=name,
                country_code=country_code,
                admin_level=admin_level,
                clamped_start=clamped_start,
                clamped_end=clamped_end,
                variable=variable,
                agg_type=agg_type,
                unit=unit,
                covered_start_year=covered_start_year,
                covered_end_year=covered_end_year,
            )
            if success and record:
                results.append(record)
            else:
                failed_regions.append(orig_name)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_name = {
                executor.submit(
                    _process_single_region,
                    name=name,
                    country_code=country_code,
                    admin_level=admin_level,
                    clamped_start=clamped_start,
                    clamped_end=clamped_end,
                    variable=variable,
                    agg_type=agg_type,
                    unit=unit,
                    covered_start_year=covered_start_year,
                    covered_end_year=covered_end_year,
                ): name
                for name in region_names
            }
            for future in as_completed(future_to_name):
                success, orig_name, record, _ = future.result()
                if success and record:
                    results.append(record)
                else:
                    failed_regions.append(orig_name)

    # 4. Sort by slope_per_decade descending (FR-8)
    results.sort(key=lambda r: r.slope_per_decade, reverse=True)

    significant_count = sum(1 for r in results if r.significant)

    return CompareRegionTrendsResult(
        variable=variable,
        start_year=covered_start_year,
        end_year=covered_end_year,
        regions=results,
        failed_regions=failed_regions,
        significant_count=significant_count,
    )
