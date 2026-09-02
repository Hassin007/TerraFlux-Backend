from backend.agent.guardrails import (
    MAX_ITERATIONS,
    MAX_CHILD_REGIONS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    COMPARE_TRENDS_TIMEOUT_SECONDS,
    TOPIC_CHECK_TIMEOUT_SECONDS,
    TOPIC_CHECK_FAIL_OPEN,
    LLM_RPM_LIMIT,
    LLM_RPD_WARNING_THRESHOLD,
    BLOCK_MESSAGE,
)
from backend.agent.rate_limiter import RateLimiter, gemini_rate_limiter
from backend.agent.tool_logging import ToolCallGuard, DailyUsageTracker, tool_call_guard, usage_tracker
from backend.agent.topic_guard import check_topic


def __getattr__(name: str):
    if name in ("create_agent_graph", "run_agent", "AgentState", "AGENT_GRAPH"):
        from backend.agent.graph import create_agent_graph, run_agent, AgentState, AGENT_GRAPH

        globals()["create_agent_graph"] = create_agent_graph
        globals()["run_agent"] = run_agent
        globals()["AgentState"] = AgentState
        globals()["AGENT_GRAPH"] = AGENT_GRAPH
        return globals()[name]
    elif name == "run_agent_streaming":
        from backend.agent.streaming import run_agent_streaming

        globals()["run_agent_streaming"] = run_agent_streaming
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "create_agent_graph",
    "run_agent",
    "run_agent_streaming",
    "AGENT_GRAPH",
    "AgentState",
    "MAX_ITERATIONS",
    "MAX_CHILD_REGIONS",
    "DEFAULT_TOOL_TIMEOUT_SECONDS",
    "COMPARE_TRENDS_TIMEOUT_SECONDS",
    "TOPIC_CHECK_TIMEOUT_SECONDS",
    "TOPIC_CHECK_FAIL_OPEN",
    "LLM_RPM_LIMIT",
    "LLM_RPD_WARNING_THRESHOLD",
    "BLOCK_MESSAGE",
    "RateLimiter",
    "gemini_rate_limiter",
    "ToolCallGuard",
    "DailyUsageTracker",
    "tool_call_guard",
    "usage_tracker",
    "check_topic",
]
