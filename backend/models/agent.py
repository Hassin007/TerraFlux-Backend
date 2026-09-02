from pydantic import BaseModel
from typing import Optional, List


class RegionResolution(BaseModel):
    region_name: str                 # as resolved, not as input
    country_code: Optional[str] = None
    admin_level: int
    geojson: dict                    # the polygon/multipolygon feature
    strategy_used: str               # "local_index" | "osm_id" | "nominatim" | "geoboundaries" | "gadm" | "natural_earth" | "overpass" | "parent_climb"
    fallback_used: bool              # True if strategy_used != "local_index"
    notice: Optional[str] = None     # mirrors X-Boundary-Notice, surfaced to the agent


class RegionNotFoundError(Exception):
    """Raised when all 7 boundary resolution strategies and hierarchy climb fail to resolve a region."""
    pass


class InvalidVariableError(Exception):
    """Raised when a requested climate variable is not in the supported catalog."""
    pass


class ClimateDataUnavailableError(Exception):
    """Raised when Open-Meteo fails to provide data after all internal retries are exhausted."""
    pass


class VariableStats(BaseModel):
    variable: str                 # e.g. "precipitation_sum"
    unit: str                     # e.g. "mm"
    mean: float
    minimum: float
    maximum: float
    std_dev: float
    aggregation_mode: Optional[str] = "mean"


class ClimateStatsResult(BaseModel):
    region_name: str
    country_code: Optional[str]
    admin_level: int
    start_date: str
    end_date: str
    variables: list[VariableStats]
    aggregation_mode: Optional[str] = "mean"
    sampling_method: str          # "grid" or "centroid_fallback"
    valid_sample_points: int
    region_fallback_used: bool    # carried over from resolve_region
    region_notice: Optional[str]  # carried over from resolve_region
    date_range_adjusted: bool     # True if requested dates were clamped
    date_range_notice: Optional[str]


class FigureResult(BaseModel):
    figure_type: str
    region_name: str
    country_code: Optional[str] = None
    variable: str
    file_path: str
    output_format: str
    dpi: int
    years_requested: tuple[int, int]
    years_covered: tuple[int, int]        # what the data actually spans
    coverage_adjusted: bool               # True if years_covered != years_requested
    coverage_notice: Optional[str] = None
    region_fallback_used: bool            # carried over from resolve_region
    region_notice: Optional[str] = None


class InvalidFigureTypeError(Exception):
    """Raised when the requested figure type is not in the supported catalog."""
    pass


class FigureRenderError(Exception):
    """Raised when the underlying matplotlib rendering fails."""
    pass


class TooManyChildRegionsError(Exception):
    """Raised when the number of child regions exceeds MAX_CHILD_REGIONS."""
    pass


class InsufficientDataForTrendError(Exception):
    """Raised when there are fewer data points/years than needed for a meaningful trend fit."""
    pass


class ChildRegion(BaseModel):
    region_name: str
    admin_level: int
    country_code: Optional[str] = None


class ChildRegionListResult(BaseModel):
    parent_region_name: str
    child_admin_level: int
    children: list[ChildRegion]
    count: int
    truncated: bool          # True only if the cap changed the result — see FR-3
    source: str               # "local_index" or "network_fallback"


class RegionTrend(BaseModel):
    region_name: str
    variable: str
    slope_per_decade: float
    unit: str
    confidence_interval: tuple[float, float]   # 95% CI on the slope
    significant: bool                          # True if CI excludes zero
    years_covered: tuple[int, int]
    region_fallback_used: bool                 # carried over from resolve_region


class CompareRegionTrendsResult(BaseModel):
    variable: str
    start_year: int
    end_year: int
    regions: list[RegionTrend]     # sorted by slope_per_decade, descending
    failed_regions: list[str]      # names that could not be resolved — see FR-7
    significant_count: int


class ToolTimeoutError(Exception):
    """Raised when a tool execution exceeds its allotted timeout."""
    pass


class ToolCallLogEntry(BaseModel):
    timestamp: str
    tool_name: str              # one of the 5 domain tools, OR "topic_check_nemo"
    arguments_summary: dict
    duration_ms: int
    outcome: str                 # "success" | "error" | "timeout" | "capped" | "blocked"
    error_message: Optional[str] = None


class DailyUsageCounters(BaseModel):
    date: str
    gemini_llm_calls: int
    gemini_llm_call_limit: int
    warning_triggered: bool
    nim_topic_calls: int         # tracked, no warning threshold yet — see Section 8


class TopicCheckResult(BaseModel):
    allowed: bool
    checked_by: str = "nemo_topic_control"
    raw_verdict: Optional[str] = None


