"""
Shared ordinary least squares (OLS) climate trend calculation and statistical
significance testing (±1.96 SE for 95% confidence intervals).

Reused across both visualization/climate/trend.py and agent_tools/compare_region_trends.py.
"""

from typing import Dict, Any, Optional, Union, Sequence
import numpy as np
import pandas as pd

from backend.models.agent import InsufficientDataForTrendError


def compute_ols_trend(
    y_vals: Union[np.ndarray, pd.Series, Sequence[float]],
    x_numeric: Optional[Union[np.ndarray, pd.Series, Sequence[float]]] = None,
    steps_per_decade: float = 120.0,
    min_valid_points: int = 2,
) -> Dict[str, Any]:
    """
    Fits an Ordinary Least Squares (OLS) linear trendline to a time series
    and calculates uncertainty (SE and 95% CI) and statistical significance.

    Parameters:
        y_vals: Array-like of observation values (e.g. monthly temperatures or precipitation sums).
        x_numeric: Optional array-like of time indices. If None, defaults to 0..N-1.
        steps_per_decade: Multiplier to scale the per-step slope to per-decade units.
                          Default 120.0 assumes monthly data (12 months/year * 10 years).
        min_valid_points: Minimum non-NaN points required to compute a valid trend (default 2).

    Returns:
        Dict containing:
            - slope (float): slope per step
            - intercept (float): intercept
            - slope_per_decade (float): slope scaled to per-decade units
            - se_slope (float): standard error of the slope per step
            - se_per_decade (float): standard error of the slope per decade
            - confidence_interval (tuple[float, float]): (ci_low, ci_high) at 95% confidence
            - significant (bool): True if 95% CI excludes zero
            - n_points (int): count of valid non-NaN observations used
            - total_change (float): change over the full series (trend_y[-1] - trend_y[0])

    Raises:
        InsufficientDataForTrendError: If valid non-NaN points < min_valid_points.
    """
    y_arr = np.asarray(y_vals, dtype=float)
    if x_numeric is None:
        x_arr = np.arange(len(y_arr), dtype=float)
    else:
        x_arr = np.asarray(x_numeric, dtype=float)

    if len(y_arr) != len(x_arr):
        raise ValueError(f"Length mismatch: y_vals has {len(y_arr)} points, x_numeric has {len(x_arr)}")

    valid_mask = ~np.isnan(y_arr) & ~np.isnan(x_arr)
    n_valid = int(np.sum(valid_mask))

    if n_valid < min_valid_points:
        raise InsufficientDataForTrendError(
            f"Insufficient data for trend fit: found {n_valid} valid points, "
            f"minimum required is {min_valid_points}."
        )

    x_valid = x_arr[valid_mask]
    y_valid = y_arr[valid_mask]

    # OLS linear regression: y = slope * x + intercept
    slope, intercept = np.polyfit(x_valid, y_valid, 1)
    slope = float(slope)
    intercept = float(intercept)

    # Calculate residuals and standard error of the slope
    residuals = y_valid - (slope * x_valid + intercept)
    dof = n_valid - 2

    if dof > 0:
        s_err = np.sqrt(np.sum(residuals**2) / dof)
        ss_x = np.sum((x_valid - np.mean(x_valid))**2)
        if ss_x > 0:
            se_slope = float(s_err / np.sqrt(ss_x))
        else:
            se_slope = 0.0
    else:
        se_slope = 0.0

    slope_per_decade = float(slope * steps_per_decade)
    se_per_decade = float(se_slope * steps_per_decade)

    # 95% Confidence Interval (±1.96 SE)
    ci_low = float(slope_per_decade - 1.96 * se_per_decade)
    ci_high = float(slope_per_decade + 1.96 * se_per_decade)

    # Significance rule: CI excludes zero (both bounds strictly positive or strictly negative)
    significant = bool((ci_low > 0 and ci_high > 0) or (ci_low < 0 and ci_high < 0))

    # Total change across the whole input range
    trend_start = slope * x_arr[0] + intercept
    trend_end = slope * x_arr[-1] + intercept
    total_change = float(trend_end - trend_start)

    return {
        "slope": slope,
        "intercept": intercept,
        "slope_per_decade": slope_per_decade,
        "se_slope": se_slope,
        "se_per_decade": se_per_decade,
        "confidence_interval": (ci_low, ci_high),
        "significant": significant,
        "n_points": n_valid,
        "total_change": total_change,
    }
