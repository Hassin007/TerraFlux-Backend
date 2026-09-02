"""
Data retrieval, multi-decadal historical climate sampling (ERA5), disk caching,
and baseline calculations for TerraFlux Figure Builder.
"""

import requests
import json
import os
import time
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import diskcache

try:
    from config import settings
except ImportError:
    from backend.config import settings

CACHE_DIR = Path(settings.CACHE_DIR) / "figures"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
_cache = diskcache.Cache(str(CACHE_DIR))


def fetch_historical_climate_series(
    latitude: float,
    longitude: float,
    start_date: str = "1980-01-01",
    end_date: str = "2026-12-31",
    variables: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Fetches multi-decadal historical daily climate records from Open-Meteo Archive API (ERA5/ERA5-Land)
    using binary FlatBuffers serialization with persistent SQLite caching.
    """
    if variables is None:
        variables = ["temperature_2m_mean"]

    try:
        from tools.openmeteo_client import clamp_historical_date
    except ImportError:
        from backend.tools.openmeteo_client import clamp_historical_date

    start_date, end_date = clamp_historical_date(start_date, end_date)

    try:
        from tools.climate_router import route_historical_series
    except ImportError:
        from backend.tools.climate_router import route_historical_series

    try:
        result = route_historical_series(
            latitude=latitude,
            longitude=longitude,
            variables=variables,
            start_date=start_date,
            end_date=end_date,
        )
        if result and result.get("daily"):
            return result
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        print(f"[data.py] Climate router fallback: {e}")

    # Fallback to HTTP JSON if FlatBuffers encounters unexpected error
    cache_key = f"series_{latitude:.4f}_{longitude:.4f}_{start_date}_{end_date}_{'_'.join(sorted(variables))}"
    cached = _cache.get(cache_key)
    if cached:
        return cached

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = [
        ("latitude", latitude),
        ("longitude", longitude),
        ("start_date", start_date),
        ("end_date", end_date),
        ("timezone", "auto"),
    ] + [("daily", v) for v in variables]

    headers = {"User-Agent": "TerraFlux/2.0 (Climate Research Platform)"}

    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=45)
            resp.raise_for_status()
            data = resp.json()
            daily = data.get("daily", {})
            units = data.get("daily_units", {})
            
            result = {
                "latitude": latitude,
                "longitude": longitude,
                "start_date": start_date,
                "end_date": end_date,
                "daily": daily,
                "units": units,
            }
            # Cache for 30 days
            _cache.set(cache_key, result, expire=30 * 24 * 3600)
            return result
        except Exception as e:
            print(f"[data.py] Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)

    return {"daily": {}, "units": {}}


def build_climate_dataframe(daily_dict: Dict[str, Any]) -> pd.DataFrame:
    """Converts Open-Meteo daily dictionary to pandas DataFrame with datetime index."""
    if not daily_dict or "time" not in daily_dict:
        return pd.DataFrame()

    df = pd.DataFrame(daily_dict)
    df["time"] = pd.to_datetime(df["time"])
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["day"] = df["time"].dt.day
    return df


def parse_baseline_years(baseline_str: str) -> Tuple[int, int]:
    """Parses '1991-2020' or '1981-2010' into (1991, 2020)."""
    try:
        parts = baseline_str.split("-")
        return int(parts[0]), int(parts[1])
    except Exception:
        return 1991, 2020


def compute_annual_anomalies(
    df: pd.DataFrame,
    variable: str = "temperature_2m_mean",
    baseline_str: str = "1991-2020",
) -> Tuple[pd.DataFrame, float]:
    """
    Computes annual anomalies relative to a baseline period.
    Returns (df_anomalies, baseline_mean).
    """
    if df.empty or variable not in df.columns:
        return pd.DataFrame(), 0.0

    b_start, b_end = parse_baseline_years(baseline_str)
    
    # Baseline mask
    base_mask = (df["year"] >= b_start) & (df["year"] <= b_end)
    base_data = df.loc[base_mask, variable].dropna()
    
    if len(base_data) > 0:
        baseline_mean = float(base_data.mean())
    else:
        baseline_mean = float(df[variable].dropna().mean()) if not df[variable].dropna().empty else 0.0

    # Group by year
    annual_df = df.groupby("year")[variable].agg(["mean", "std", "min", "max", "count"]).reset_index()
    annual_df["anomaly"] = annual_df["mean"] - baseline_mean
    
    # 5-year running average
    annual_df["smoothed"] = annual_df["anomaly"].rolling(window=5, center=True, min_periods=1).mean()
    
    # Bounds for uncertainty shading (e.g. ±1 std error or running std)
    annual_df["upper_bound"] = annual_df["anomaly"] + (annual_df["std"] / np.sqrt(np.maximum(1, annual_df["count"]))) * 1.96
    annual_df["lower_bound"] = annual_df["anomaly"] - (annual_df["std"] / np.sqrt(np.maximum(1, annual_df["count"]))) * 1.96

    return annual_df, baseline_mean


def compute_climatology_climograph(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculates 12-month climatology for climograph:
      - 'month' (1..12)
      - 'precipitation_sum' (mean monthly precipitation total)
      - 'temperature_2m_mean' (mean monthly temperature)
    """
    if df.empty:
        return pd.DataFrame()

    # Calculate monthly totals for each year first
    agg_dict = {}
    if "temperature_2m_mean" in df.columns:
        agg_dict["temperature_2m_mean"] = "mean"
    if "precipitation_sum" in df.columns:
        agg_dict["precipitation_sum"] = "sum"

    monthly_by_year = df.groupby(["year", "month"]).agg(agg_dict).reset_index()

    # Now average across years for each of the 12 months
    clim = monthly_by_year.groupby("month").agg(
        {col: "mean" for col in agg_dict.keys()}
    ).reset_index()

    return clim


def compute_year_month_matrix(
    df: pd.DataFrame,
    variable: str = "temperature_2m_mean",
    is_anomaly: bool = False,
    baseline_str: str = "1991-2020",
) -> pd.DataFrame:
    """
    Calculates monthly values or anomalies for each (Year, Month) pair.
    """
    if df.empty or variable not in df.columns:
        return pd.DataFrame()

    agg_func = "sum" if "precipitation" in variable or "radiation" in variable else "mean"
    monthly_df = df.groupby(["year", "month"])[variable].agg(agg_func).reset_index()
    monthly_df.rename(columns={variable: "value"}, inplace=True)

    if is_anomaly:
        b_start, b_end = parse_baseline_years(baseline_str)
        # Compute baseline mean for each month (1..12)
        base_mask = (monthly_df["year"] >= b_start) & (monthly_df["year"] <= b_end)
        month_normals = monthly_df.loc[base_mask].groupby("month")["value"].mean().to_dict()
        
        # Fallback if baseline range is out of bounds
        if not month_normals:
            month_normals = monthly_df.groupby("month")["value"].mean().to_dict()

        monthly_df["value"] = monthly_df.apply(
            lambda row: row["value"] - month_normals.get(row["month"], 0.0), axis=1
        )

    return monthly_df
