import logging
from typing import Optional
from backend.models.agent import RegionResolution, RegionNotFoundError
from backend.tools.boundary_tool import get_boundary

logger = logging.getLogger("agent.resolve_region")


def resolve_region(
    region_name: str,
    country_code: str = "WLD",
    admin_level: int = 1,
    osm_id: Optional[str] = None,
    osm_type: Optional[str] = None,
    parent_chain: Optional[list[str]] = None,
) -> RegionResolution:
    """
    Thin adapter over tools.boundary_tool.get_boundary().
    Does NOT call map_builder — the agent needs geometry + metadata,
    not a rendered Folium map, at this step.
    Raises RegionNotFoundError if all 7 strategies + hierarchy climb fail.
    """
    call_args = {
        "region_name": region_name,
        "country_code": country_code,
        "admin_level": admin_level,
        "osm_id": osm_id,
        "osm_type": osm_type,
        "parent_chain": parent_chain,
    }
    logger.info(f"resolve_region invoked with args: {call_args}")

    try:
        geojson, notice, strategy = get_boundary(
            region_name=region_name,
            country_code=country_code,
            admin_level=admin_level,
            osm_id=osm_id,
            osm_type=osm_type,
            parent_chain=parent_chain or [],
            return_strategy=True,
        )
    except Exception as e:
        logger.error(f"resolve_region encountered raw exception for {call_args}: {e}", exc_info=True)
        raise RegionNotFoundError(f"Error resolving region '{region_name}': {str(e)}") from e

    features = geojson.get("features", []) if isinstance(geojson, dict) else []
    if not geojson or not features:
        error_msg = notice or f"No boundary polygon found for '{region_name}'."
        logger.warning(f"resolve_region failed for {call_args}: {error_msg}")
        raise RegionNotFoundError(error_msg)

    # Strategy identification
    strategy_used = strategy or geojson.get("_strategy_used") or "local_index"
    fallback_used = (strategy_used != "local_index")

    # Extract resolved name from geometry properties if available
    props = features[0].get("properties", {}) if features else {}
    resolved_name = (
        props.get("shapeName")
        or props.get("name")
        or props.get("NAME_1")
        or props.get("NAME_2")
        or props.get("NAME_0")
        or region_name
    )
    if isinstance(resolved_name, str):
        resolved_name = resolved_name.strip()

    resolved_country = (
        props.get("country_code_3")
        or props.get("ISO_A3")
        or props.get("GID_0")
        or props.get("adm0_a3")
        or props.get("country_code")
        or country_code
    )
    if isinstance(resolved_country, str) and resolved_country.strip():
        resolved_country = resolved_country.strip().upper()
    else:
        resolved_country = country_code

    result = RegionResolution(
        region_name=resolved_name,
        country_code=resolved_country,
        admin_level=admin_level,
        geojson=geojson,
        strategy_used=strategy_used,
        fallback_used=fallback_used,
        notice=notice,
    )
    logger.info(
        f"resolve_region succeeded for '{region_name}': "
        f"resolved_name='{resolved_name}', country='{resolved_country}', strategy='{strategy_used}', fallback={fallback_used}"
    )
    return result
