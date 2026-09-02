"""
Feature 4: Child Region Enumeration Tool for the TerraFlux Agent.

Enables the agent to discover the sub-regions (e.g. provinces of a country)
beneath a parent region before executing batch comparisons.
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional, List, Dict

from backend.config import settings
from backend.models.agent import (
    ChildRegion,
    ChildRegionListResult,
    RegionNotFoundError,
    TooManyChildRegionsError,
)
from backend.tools.agent_tools.resolve_region import resolve_region
from backend.agent.guardrails import MAX_CHILD_REGIONS

logger = logging.getLogger("agent.list_child_regions")


def _get_country_iso3(parent_res) -> Optional[str]:
    """Extracts 3-letter ISO country code from RegionResolution object or GeoJSON properties."""
    if parent_res.country_code and parent_res.country_code != "WLD":
        return parent_res.country_code.upper()

    geojson = parent_res.geojson or {}
    features = geojson.get("features", [])
    if features:
        props = features[0].get("properties", {})
        iso = (
            props.get("shapeGroup")
            or props.get("ISO_A3")
            or props.get("ADM0_A3")
            or props.get("country_code")
            or props.get("ISO3")
        )
        if iso and isinstance(iso, str):
            return iso.upper()

    return None


def list_child_regions(
    parent_region_name: str,
    child_admin_level: int,
    country_code: str = "WLD",
) -> ChildRegionListResult:
    """
    Resolves the parent region internally, then enumerates all regions
    at child_admin_level within it.

    Raises:
        RegionNotFoundError       — parent can't be resolved
        TooManyChildRegionsError   — child count exceeds MAX_CHILD_REGIONS
    """
    logger.info(
        f"list_child_regions invoked for parent='{parent_region_name}', "
        f"child_admin_level={child_admin_level}, country_code='{country_code}'"
    )

    # 1. Resolve parent region
    parent_admin_level = max(0, child_admin_level - 1)
    try:
        parent_res = resolve_region(
            region_name=parent_region_name,
            country_code=country_code,
            admin_level=parent_admin_level,
        )
    except RegionNotFoundError:
        raise
    except Exception as e:
        logger.error(f"list_child_regions failed to resolve parent '{parent_region_name}': {e}")
        raise RegionNotFoundError(f"Error resolving parent region '{parent_region_name}': {str(e)}") from e

    iso3 = _get_country_iso3(parent_res) or (country_code if country_code != "WLD" else None)
    if not iso3:
        # Fallback: if parent name matches a country, try to look up ISO in ADM0 index
        adm0_dir = settings.LOCAL_DATASET_DIRS.get(0)
        if adm0_dir:
            adm0_index_path = os.path.join(adm0_dir, "_index.json")
            if os.path.exists(adm0_index_path):
                try:
                    with open(adm0_index_path, "r", encoding="utf-8") as f:
                        adm0_idx = json.load(f)
                    for k in adm0_idx.keys():
                        if "|" in k and k.split("|")[0].lower() == parent_region_name.lower():
                            iso3 = k.split("|")[1].upper()
                            break
                except Exception as e:
                    logger.warning(f"Error searching ADM0 index for ISO code: {e}")

    # 2. Enumerate child regions from local index
    child_dir = settings.LOCAL_DATASET_DIRS.get(child_admin_level)
    if not child_dir or not os.path.exists(child_dir):
        raise RegionNotFoundError(f"No boundary dataset available for admin level {child_admin_level}.")

    index_path = os.path.join(child_dir, "_index.json")
    if not os.path.exists(index_path):
        raise RegionNotFoundError(f"No index found for admin level {child_admin_level}.")

    try:
        with open(index_path, "r", encoding="utf-8") as f:
            index_data: Dict[str, str] = json.load(f)
    except Exception as e:
        logger.error(f"Failed to read index at {index_path}: {e}")
        raise RegionNotFoundError(f"Failed to read dataset index for admin level {child_admin_level}: {e}") from e

    children: List[ChildRegion] = []
    seen_names = set()

    # Filter keys matching the parent's ISO code
    if iso3:
        target_suffix = f"|{iso3.upper()}"
        matching_entries = [
            (k, v) for k, v in index_data.items()
            if k.upper().endswith(target_suffix)
        ]
    else:
        # If no ISO3 found, try matching by parent name or all entries if small
        matching_entries = []

    for key, filename in matching_entries:
        filepath = os.path.join(child_dir, filename)
        region_display_name = None

        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    feature_data = json.load(f)
                props = feature_data.get("properties", {}) if isinstance(feature_data, dict) else {}
                if not props and "features" in feature_data and feature_data["features"]:
                    props = feature_data["features"][0].get("properties", {})

                region_display_name = (
                    props.get("shapeName")
                    or props.get("name")
                    or props.get("NAME_1")
                    or props.get("NAME_2")
                )
            except Exception as e:
                logger.debug(f"Could not read shapeName from {filepath}: {e}")

        if not region_display_name:
            raw_name = key.split("|")[0]
            region_display_name = raw_name.title()

        if region_display_name.lower() not in seen_names:
            seen_names.add(region_display_name.lower())
            children.append(
                ChildRegion(
                    region_name=region_display_name,
                    admin_level=child_admin_level,
                    country_code=iso3,
                )
            )

    total_count = len(children)
    logger.info(f"list_child_regions found {total_count} child regions for '{parent_region_name}'")

    # 3. Check hard cap
    if total_count > MAX_CHILD_REGIONS:
        raise TooManyChildRegionsError(
            f"Found {total_count} child regions at admin level {child_admin_level} for "
            f"'{parent_res.region_name}', which exceeds the safety limit of {MAX_CHILD_REGIONS}. "
            f"Please narrow your request to a specific sub-region or province."
        )

    if total_count == 0:
        logger.warning(f"No child regions found for '{parent_region_name}' at level {child_admin_level}")
        raise RegionNotFoundError(
            f"No child regions found at admin level {child_admin_level} for '{parent_region_name}'."
        )

    return ChildRegionListResult(
        parent_region_name=parent_res.region_name,
        child_admin_level=child_admin_level,
        children=children,
        count=total_count,
        truncated=False,
        source="local_index",
    )
