"""
backend/tools/timeline_cache.py

Smart Interval-Aware Overlapping Timeline Cache Engine for TerraFlux.

Provides fine-grained, contiguous date-range caching for multi-decadal historical climate time-series.
Features:
  - Smart Interval Arithmetic: Automatically determines missing prefix, suffix, and gap intervals.
  - Zero Redundant API Calls: Slices overlapping subsets directly from cache (<1ms).
  - Delta Expansion: On range extensions, fetches only the missing deltas and seamlessly merges into the master timeline.
  - Per-Variable Slicing: Multi-variable queries fetch only the missing dates per variable.
  - Persistent DiskCache: Thread-safe, atomic disk-persisted cache in data/cache/timelines/.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, Any, List, Optional, Tuple, Union

import diskcache
import numpy as np
import pandas as pd

try:
    from config import settings
except ImportError:
    from backend.config import settings

logger = logging.getLogger("tools.timeline_cache")

CACHE_DIR = Path(getattr(settings, "CACHE_DIR", "data/cache")) / "timelines"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
_timeline_disk_cache = diskcache.Cache(str(CACHE_DIR))


@dataclass(frozen=True)
class DateInterval:
    start_date: str  # YYYY-MM-DD
    end_date: str    # YYYY-MM-DD

    def __post_init__(self):
        d1 = datetime.strptime(self.start_date, "%Y-%m-%d")
        d2 = datetime.strptime(self.end_date, "%Y-%m-%d")
        if d1 > d2:
            raise ValueError(f"Invalid DateInterval: start_date {self.start_date} > end_date {self.end_date}")

    @property
    def start_dt(self) -> datetime:
        return datetime.strptime(self.start_date, "%Y-%m-%d")

    @property
    def end_dt(self) -> datetime:
        return datetime.strptime(self.end_date, "%Y-%m-%d")

    @property
    def days_count(self) -> int:
        return (self.end_dt - self.start_dt).days + 1


def compute_missing_intervals(
    query_interval: DateInterval,
    cached_intervals: List[DateInterval],
) -> List[DateInterval]:
    """
    Computes disjoint missing date sub-intervals that must be queried from external APIs.
    If query is completely covered by cached intervals, returns [].
    """
    if not cached_intervals:
        return [query_interval]

    # Normalize and sort cached intervals
    sorted_cached = sorted(cached_intervals, key=lambda iv: iv.start_dt)
    
    # Merge contiguous or overlapping cached intervals
    merged_cached: List[DateInterval] = []
    for iv in sorted_cached:
        if not merged_cached:
            merged_cached.append(iv)
        else:
            last = merged_cached[-1]
            if iv.start_dt <= last.end_dt + timedelta(days=1):
                # Overlapping or adjacent -> merge
                new_end = max(last.end_dt, iv.end_dt)
                merged_cached[-1] = DateInterval(last.start_date, new_end.strftime("%Y-%m-%d"))
            else:
                merged_cached.append(iv)

    missing: List[DateInterval] = []
    curr_start = query_interval.start_dt
    query_end = query_interval.end_dt

    for civ in merged_cached:
        if curr_start > query_end:
            break
        if civ.end_dt < curr_start:
            continue
        if civ.start_dt > curr_start:
            # Missing interval before this cached interval
            gap_end = min(query_end, civ.start_dt - timedelta(days=1))
            if curr_start <= gap_end:
                missing.append(DateInterval(curr_start.strftime("%Y-%m-%d"), gap_end.strftime("%Y-%m-%d")))
        # Advance current pointer past this cached interval
        curr_start = max(curr_start, civ.end_dt + timedelta(days=1))

    if curr_start <= query_end:
        missing.append(DateInterval(curr_start.strftime("%Y-%m-%d"), query_end.strftime("%Y-%m-%d")))

    return missing


import bisect

def slice_daily_records(
    timeseries_dict: Dict[str, Any],
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    """
    Slices a standard time-series dictionary containing 'time' array and variable arrays.
    Returns the exact date range slice [start_date, end_date] in sub-millisecond O(log N) time.
    """
    dates = timeseries_dict.get("time", [])
    if not dates:
        return timeseries_dict

    # Binary search for instant sub-millisecond slicing across decades of daily dates
    start_idx = bisect.bisect_left(dates, start_date)
    end_idx = bisect.bisect_right(dates, end_date)

    if start_idx >= len(dates) or start_idx >= end_idx:
        return {k: [] if isinstance(v, list) else v for k, v in timeseries_dict.items()}

    sliced_dict: Dict[str, Any] = {}
    for k, v in timeseries_dict.items():
        if isinstance(v, list) and len(v) == len(dates):
            sliced_dict[k] = v[start_idx:end_idx]
        else:
            sliced_dict[k] = v

    return sliced_dict


def merge_daily_records(
    base_dict: Dict[str, Any],
    delta_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Merges two time-series dictionaries with date deduplication and chronological ordering.
    """
    if not base_dict or not base_dict.get("time"):
        return delta_dict
    if not delta_dict or not delta_dict.get("time"):
        return base_dict

    dates_base = base_dict["time"]
    dates_delta = delta_dict["time"]

    # Combine into a pandas DataFrame for fast indexed merging
    df_base = pd.DataFrame({k: v for k, v in base_dict.items() if isinstance(v, list) and len(v) == len(dates_base)})
    df_delta = pd.DataFrame({k: v for k, v in delta_dict.items() if isinstance(v, list) and len(v) == len(dates_delta)})

    if "time" in df_base.columns:
        df_base = df_base.set_index("time")
    if "time" in df_delta.columns:
        df_delta = df_delta.set_index("time")

    # Combine first, prioritizing newer non-null values
    df_combined = df_delta.combine_first(df_base)
    # Sort chronologically
    df_combined = df_combined.sort_index()

    result_dict: Dict[str, Any] = {"time": list(df_combined.index)}
    for col in df_combined.columns:
        result_dict[col] = [None if pd.isna(x) else float(x) if isinstance(x, (int, float, np.number)) else x for x in df_combined[col]]

    # Retain metadata keys (units, latitude, etc.)
    for k, v in base_dict.items():
        if k not in result_dict and not (isinstance(v, list) and len(v) == len(dates_base)):
            result_dict[k] = v
    for k, v in delta_dict.items():
        if k not in result_dict and not (isinstance(v, list) and len(v) == len(dates_delta)):
            result_dict[k] = v

    return result_dict


class SmartTimelineCache:
    """
    Singleton Manager for interval-aware timeline querying, slicing, and merging.
    """

    def __init__(self, cache_instance: Optional[diskcache.Cache] = None):
        self.cache = cache_instance if cache_instance is not None else _timeline_disk_cache

    def _meta_key(self, entity_id: str, variable: str) -> str:
        return f"tl_meta:{entity_id}:{variable}"

    def _data_key(self, entity_id: str, variable: str) -> str:
        return f"tl_data:{entity_id}:{variable}"

    def get_cached_intervals(self, entity_id: str, variable: str) -> List[DateInterval]:
        meta = self.cache.get(self._meta_key(entity_id, variable))
        if not meta or not isinstance(meta, list):
            return []
        return [DateInterval(s, e) for s, e in meta]

    def get_timeline(
        self,
        entity_id: str,
        variable: str,
        start_date: str,
        end_date: str,
        fetch_missing_fn: Callable[[str, str, str], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Retrieves time-series data for [start_date, end_date]:
        1. Checks if all or part of the date range is already cached.
        2. Slices overlapping segments with 0 API overhead.
        3. Calls fetch_missing_fn(variable, sub_start, sub_end) ONLY for missing deltas.
        4. Merges deltas into the master timeline, updates cache, and returns the requested slice.
        """
        query_iv = DateInterval(start_date, end_date)
        cached_ivs = self.get_cached_intervals(entity_id, variable)
        missing_ivs = compute_missing_intervals(query_iv, cached_ivs)

        data_key = self._data_key(entity_id, variable)
        cached_data: Dict[str, Any] = self.cache.get(data_key) or {}

        if not missing_ivs:
            # 100% Cache HIT - Slicing directly from memory/disk
            logger.debug(f"[SmartTimelineCache] Exact/Subset HIT for {entity_id}:{variable} [{start_date} to {end_date}]")
            return slice_daily_records(cached_data, start_date, end_date)

        logger.info(
            f"[SmartTimelineCache] Partial/Miss for {entity_id}:{variable} [{start_date} to {end_date}]. "
            f"Fetching {len(missing_ivs)} missing interval(s): {[f'{m.start_date}->{m.end_date}' for m in missing_ivs]}"
        )

        # Fetch only missing delta intervals from the external provider
        updated_data = cached_data
        for m_iv in missing_ivs:
            delta_chunk = fetch_missing_fn(variable, m_iv.start_date, m_iv.end_date)
            if delta_chunk and delta_chunk.get("time"):
                updated_data = merge_daily_records(updated_data, delta_chunk)

        # Update cache metadata with new contiguous bounds
        if updated_data and updated_data.get("time"):
            all_dates = updated_data["time"]
            master_iv = [DateInterval(all_dates[0], all_dates[-1])]
            # Store updated master timeline
            self.cache.set(data_key, updated_data, expire=None)
            self.cache.set(
                self._meta_key(entity_id, variable),
                [(iv.start_date, iv.end_date) for iv in master_iv],
                expire=None,
            )

        return slice_daily_records(updated_data, start_date, end_date)


# Global Singleton Instance
timeline_cache = SmartTimelineCache()
