import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from typing import List, NotRequired, TypedDict, Optional, Any
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

from backend.config import settings
from backend.agent.prompts import SYSTEM_PROMPT, get_system_prompt
from backend.agent.guardrails import (
    MAX_ITERATIONS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    COMPARE_TRENDS_TIMEOUT_SECONDS,
    BLOCK_MESSAGE,
)
from backend.agent.rate_limiter import gemini_rate_limiter
from backend.agent.tool_logging import tool_call_guard
from backend.agent.topic_guard import check_topic
from backend.agent.token_estimator import estimate_messages_tokens, get_total_tokens_or_fallback
from backend.tools.agent_tools.resolve_region import resolve_region
from backend.tools.agent_tools.get_climate_stats import get_climate_stats
from backend.tools.agent_tools.render_figure import render_figure
from backend.tools.agent_tools.list_child_regions import list_child_regions
from backend.tools.agent_tools.compare_region_trends import compare_region_trends
from backend.tools.agent_tools.render_interactive_map import render_interactive_map
from backend.tools.agent_tools.get_weather_forecast import get_weather_forecast
from backend.models.agent import (
    RegionNotFoundError,
    InvalidVariableError,
    ClimateDataUnavailableError,
    InvalidFigureTypeError,
    FigureRenderError,
    TooManyChildRegionsError,
    InsufficientDataForTrendError,
    ToolTimeoutError,
)

logger = logging.getLogger("agent.graph")


class AgentState(TypedDict):
    messages: List[BaseMessage]
    iterations: int
    stopped_max_iterations: bool
    remaining_tokens: NotRequired[Callable[[], int]]
    record_usage: NotRequired[Callable[[int], Awaitable[None]]]


# Explicit Gemini content safety settings (FR-9)
GEMINI_SAFETY_SETTINGS = {
    "HARM_CATEGORY_HARASSMENT": "BLOCK_MEDIUM_AND_ABOVE",
    "HARM_CATEGORY_HATE_SPEECH": "BLOCK_MEDIUM_AND_ABOVE",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_MEDIUM_AND_ABOVE",
    "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_MEDIUM_AND_ABOVE",
}


def get_llm():
    """Builds and returns the ChatGoogleGenerativeAI instance with explicit safety settings, thinking config, and tool bindings."""
    api_key = settings.GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY", "")
    model_name = settings.AGENT_MODEL or os.getenv("AGENT_MODEL", "gemini-3.5-flash-lite")

    thinking_config = None
    if getattr(settings, "AGENT_THINKING_ENABLED", True):
        thinking_config = {
            "include_thoughts": True,
            "thinking_level": getattr(settings, "AGENT_THINKING_LEVEL", "medium"),
        }

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.0,
        max_retries=10,
        safety_settings=GEMINI_SAFETY_SETTINGS,
        thinking_config=thinking_config,
    )
    return llm.bind_tools([
        resolve_region,
        get_climate_stats,
        render_figure,
        list_child_regions,
        compare_region_trends,
        render_interactive_map,
        get_weather_forecast,
    ])


async def agent_node(state: AgentState) -> dict:
    """Executes an async LLM invocation with tool bindings guarded by rate limiting."""
    current_iterations = state.get("iterations", 0)
    messages = list(state.get("messages", []))

    # Enforce hard iteration cap (FR-2)
    if current_iterations >= MAX_ITERATIONS:
        logger.warning(f"Agent reached hard iteration cap ({MAX_ITERATIONS}). Forcing stop.")
        stop_msg = AIMessage(content="[Stopped after reaching maximum iterations limit]")
        return {
            "messages": messages + [stop_msg],
            "iterations": current_iterations + 1,
            "stopped_max_iterations": True,
        }

    # Ensure dynamic system prompt is at index 0 with current runtime temporal context
    prompt_text = get_system_prompt()
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=prompt_text)] + messages
    else:
        messages[0] = SystemMessage(content=prompt_text)

    await asyncio.to_thread(gemini_rate_limiter.acquire)

    invocation_options = {}
    remaining = state.get("remaining_tokens")
    if remaining is not None:
        output_allowance = remaining() - estimate_messages_tokens(messages) - 2_000
        if output_allowance <= 0:
            return {
                "messages": state["messages"] + [AIMessage(
                    content="The remaining daily allowance is too small for this reply. Try again after midnight UTC."
                )],
                "iterations": MAX_ITERATIONS,
                "stopped_max_iterations": False,
            }
        invocation_options["max_output_tokens"] = min(output_allowance, 8_192)

    response = await get_llm().ainvoke(messages, **invocation_options)
    record_usage = state.get("record_usage")
    if record_usage is not None:
        await record_usage(get_total_tokens_or_fallback(response, [*messages, response]))

    return {
        "messages": list(state.get("messages", [])) + [response],
        "iterations": current_iterations + 1,
        "stopped_max_iterations": False,
    }


def tool_node(state: AgentState) -> dict:
    """Executes any requested tool calls guarded by timeout and structured logging (FR-4, FR-8)."""
    messages = list(state.get("messages", []))
    if not messages:
        return {"messages": messages}

    last_message = messages[-1]
    tool_calls = getattr(last_message, "tool_calls", []) or []

    new_tool_messages: List[BaseMessage] = []
    for tool_call in tool_calls:
        name = tool_call.get("name")
        args = tool_call.get("args", {})
        call_id = tool_call.get("id")

        logger.info(f"Executing tool call '{name}' with args: {args}")

        if name == "resolve_region":
            try:
                res = tool_call_guard.run(
                    resolve_region,
                    tool_name="resolve_region",
                    timeout_seconds=DEFAULT_TOOL_TIMEOUT_SECONDS,
                    **args,
                )
                features = res.geojson.get("features", []) if isinstance(res.geojson, dict) else []
                summary = {
                    "status": "success",
                    "region_name": res.region_name,
                    "country_code": res.country_code,
                    "admin_level": res.admin_level,
                    "strategy_used": res.strategy_used,
                    "fallback_used": res.fallback_used,
                    "notice": res.notice,
                    "geometry_type": res.geojson.get("type") if isinstance(res.geojson, dict) else "FeatureCollection",
                    "features_count": len(features),
                }
                tool_output = json.dumps(summary)
            except ToolTimeoutError as e:
                tool_output = json.dumps({"error": "ToolTimeoutError", "detail": str(e)})
            except RegionNotFoundError as e:
                tool_output = json.dumps({"error": "RegionNotFoundError", "detail": str(e)})
            except Exception as e:
                tool_output = json.dumps({"error": type(e).__name__, "detail": str(e)})
        elif name == "get_climate_stats":
            try:
                res = tool_call_guard.run(
                    get_climate_stats,
                    tool_name="get_climate_stats",
                    timeout_seconds=DEFAULT_TOOL_TIMEOUT_SECONDS,
                    **args,
                )
                tool_output = json.dumps(res.model_dump())
            except ToolTimeoutError as e:
                tool_output = json.dumps({"error": "ToolTimeoutError", "detail": str(e)})
            except RegionNotFoundError as e:
                tool_output = json.dumps({"error": "RegionNotFoundError", "detail": str(e)})
            except InvalidVariableError as e:
                tool_output = json.dumps({"error": "InvalidVariableError", "detail": str(e)})
            except ClimateDataUnavailableError as e:
                tool_output = json.dumps({"error": "ClimateDataUnavailableError", "detail": str(e)})
            except Exception as e:
                tool_output = json.dumps({"error": type(e).__name__, "detail": str(e)})
        elif name == "render_figure":
            try:
                res = tool_call_guard.run(
                    render_figure,
                    tool_name="render_figure",
                    timeout_seconds=DEFAULT_TOOL_TIMEOUT_SECONDS,
                    **args,
                )
                tool_output = json.dumps(res.model_dump())
            except ToolTimeoutError as e:
                tool_output = json.dumps({"error": "ToolTimeoutError", "detail": str(e)})
            except RegionNotFoundError as e:
                tool_output = json.dumps({"error": "RegionNotFoundError", "detail": str(e)})
            except InvalidFigureTypeError as e:
                tool_output = json.dumps({"error": "InvalidFigureTypeError", "detail": str(e)})
            except InvalidVariableError as e:
                tool_output = json.dumps({"error": "InvalidVariableError", "detail": str(e)})
            except FigureRenderError as e:
                tool_output = json.dumps({"error": "FigureRenderError", "detail": str(e)})
            except Exception as e:
                tool_output = json.dumps({"error": type(e).__name__, "detail": str(e)})
        elif name == "list_child_regions":
            try:
                res = tool_call_guard.run(
                    list_child_regions,
                    tool_name="list_child_regions",
                    timeout_seconds=DEFAULT_TOOL_TIMEOUT_SECONDS,
                    **args,
                )
                tool_output = json.dumps(res.model_dump())
            except ToolTimeoutError as e:
                tool_output = json.dumps({"error": "ToolTimeoutError", "detail": str(e)})
            except RegionNotFoundError as e:
                tool_output = json.dumps({"error": "RegionNotFoundError", "detail": str(e)})
            except TooManyChildRegionsError as e:
                tool_output = json.dumps({"error": "TooManyChildRegionsError", "detail": str(e)})
            except Exception as e:
                tool_output = json.dumps({"error": type(e).__name__, "detail": str(e)})
        elif name == "compare_region_trends":
            try:
                res = tool_call_guard.run(
                    compare_region_trends,
                    tool_name="compare_region_trends",
                    timeout_seconds=COMPARE_TRENDS_TIMEOUT_SECONDS,
                    **args,
                )
                tool_output = json.dumps(res.model_dump())
            except ToolTimeoutError as e:
                tool_output = json.dumps({"error": "ToolTimeoutError", "detail": str(e)})
            except InvalidVariableError as e:
                tool_output = json.dumps({"error": "InvalidVariableError", "detail": str(e)})
            except InsufficientDataForTrendError as e:
                tool_output = json.dumps({"error": "InsufficientDataForTrendError", "detail": str(e)})
            except Exception as e:
                tool_output = json.dumps({"error": type(e).__name__, "detail": str(e)})
        elif name == "render_interactive_map":
            try:
                res = tool_call_guard.run(
                    render_interactive_map,
                    tool_name="render_interactive_map",
                    timeout_seconds=DEFAULT_TOOL_TIMEOUT_SECONDS,
                    **args,
                )
                tool_output = json.dumps(res)
            except ToolTimeoutError as e:
                tool_output = json.dumps({"error": "ToolTimeoutError", "detail": str(e)})
            except Exception as e:
                tool_output = json.dumps({"error": type(e).__name__, "detail": str(e)})
        elif name == "get_weather_forecast":
            try:
                res = tool_call_guard.run(
                    get_weather_forecast,
                    tool_name="get_weather_forecast",
                    timeout_seconds=DEFAULT_TOOL_TIMEOUT_SECONDS,
                    **args,
                )
                tool_output = json.dumps(res)
            except ToolTimeoutError as e:
                tool_output = json.dumps({"error": "ToolTimeoutError", "detail": str(e)})
            except Exception as e:
                tool_output = json.dumps({"error": type(e).__name__, "detail": str(e)})
        else:
            tool_output = json.dumps({"error": f"Unknown tool: '{name}'"})

        new_tool_messages.append(
            ToolMessage(
                content=tool_output,
                name=name,
                tool_call_id=call_id,
            )
        )

    return {
        "messages": messages + new_tool_messages,
    }


def should_continue(state: AgentState) -> str:
    """Routing logic: checks if tool calls exist or if we should stop."""
    if state.get("stopped_max_iterations", False):
        return END

    if state.get("iterations", 0) >= MAX_ITERATIONS:
        return END

    messages = state.get("messages", [])
    if not messages:
        return END

    last_message = messages[-1]
    tool_calls = getattr(last_message, "tool_calls", [])
    if tool_calls:
        return "tool_node"

    return END


def create_agent_graph():
    """Builds and compiles the hand-written LangGraph StateGraph."""
    builder = StateGraph(AgentState)
    builder.add_node("agent_node", agent_node)
    builder.add_node("tool_node", tool_node)

    builder.add_edge(START, "agent_node")
    builder.add_conditional_edges(
        "agent_node",
        should_continue,
        {
            "tool_node": "tool_node",
            END: END,
        },
    )
    builder.add_edge("tool_node", "agent_node")

    return builder.compile()


# ── Compiled Agent Graph Singleton (FR-3, NFR-1) ──────────────────────────────
# Built once at module load time. Shared across all synchronous (/chat) and
# streaming (/analyze) requests.
AGENT_GRAPH = create_agent_graph()


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict) and "text" in c:
                parts.append(c["text"])
            elif isinstance(c, str):
                parts.append(c)
            elif hasattr(c, "text"):
                parts.append(getattr(c, "text"))
        return "\n".join(parts)
    return str(content)


def _extract_thought_content(content: Any) -> list[str]:
    """Extracts all thinking blocks from an AIMessage content structure."""
    thoughts: list[str] = []
    if isinstance(content, list):
        for c in content:
            if isinstance(c, dict) and c.get("type") == "thinking":
                thought_str = c.get("thinking", "").strip()
                if thought_str:
                    thoughts.append(thought_str)
    return thoughts


def run_agent(query: str, max_iterations: int = MAX_ITERATIONS) -> dict:
    """
    Convenience function to run a single user query through the agent.
    Pre-screens the query with topic guard (FR-5, FR-6, FR-7).
    If off-topic, returns the uniform block message without invoking LLM or tools.

    Returns a dict with:
      - messages: full conversation list
      - final_answer: str
      - tool_calls: list of executed tool calls
      - iterations: int
      - hit_cap: bool
      - topic_blocked: bool
      - topic_check_result: dict
    """
    # ── Pre-agent Topic Guard check ──────────────────────────────────────────
    topic_result = check_topic(query)
    if not topic_result.allowed:
        logger.info(f"Query blocked by topic guard: '{query[:60]}'")
        return {
            "messages": [HumanMessage(content=query), AIMessage(content=BLOCK_MESSAGE)],
            "final_answer": BLOCK_MESSAGE,
            "tool_calls": [],
            "iterations": 0,
            "hit_cap": False,
            "topic_blocked": True,
            "topic_check_result": topic_result.model_dump(),
        }

    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "iterations": 0,
        "stopped_max_iterations": False,
    }

    final_state = AGENT_GRAPH.invoke(initial_state)
    messages = final_state.get("messages", [])

    final_answer = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            final_answer = _extract_text_content(msg.content)
            break

    tool_calls = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tool_calls.append(tc)

    return {
        "messages": messages,
        "final_answer": final_answer,
        "tool_calls": tool_calls,
        "iterations": final_state.get("iterations", 0),
        "hit_cap": final_state.get("stopped_max_iterations", False),
        "topic_blocked": False,
        "topic_check_result": topic_result.model_dump(),
    }
