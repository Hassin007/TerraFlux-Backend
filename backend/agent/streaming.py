"""
SSE streaming execution engine for the TerraFlux agent (FR-1, FR-3, FR-4, FR-5).
Reuses the compiled AGENT_GRAPH singleton via .astream() and yields grounded
status events and a structured final result.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, AsyncGenerator, Dict, List, Optional
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage

from backend.agent.graph import AGENT_GRAPH, AgentState, _extract_text_content, _extract_thought_content
from backend.agent.guardrails import BLOCK_MESSAGE
from backend.agent.figure_storage import save_generated_figure
from backend.agent.topic_guard import check_topic

logger = logging.getLogger("agent.streaming")

# Status message templates grounded in tool arguments (FR-4, SDD Section 5.4)
STATUS_TEMPLATES = {
    "resolve_region": "Resolving geographic boundary and coordinates for {region_name}",
    "get_climate_stats": "Extracting historical climate observations for {region_name}",
    "render_figure": "Generating scientific {figure_type} figure for {region_name}",
    "list_child_regions": "Discovering administrative sub-regions within {parent_region_name}",
    "compare_region_trends": "Analyzing comparative climate trends across {region_count} regions",
    "render_interactive_map": "Configuring interactive WebGIS climate layer for {region_name}",
    "get_weather_forecast": "Retrieving high-resolution weather forecast for {region_name}",
}


def _format_status_message(tool_name: str, args: Dict[str, Any]) -> str:
    """Formats a concrete, human-readable status message for a tool completion."""
    if tool_name == "resolve_region":
        return STATUS_TEMPLATES["resolve_region"].format(
            region_name=args.get("region_name") or "region"
        )
    elif tool_name == "get_climate_stats":
        return STATUS_TEMPLATES["get_climate_stats"].format(
            region_name=args.get("region_name") or "region"
        )
    elif tool_name == "render_figure":
        fig_type = (args.get("figure_type") or "climate").replace("_", " ").title()
        return STATUS_TEMPLATES["render_figure"].format(
            figure_type=fig_type,
            region_name=args.get("region_name") or "region",
        )
    elif tool_name == "list_child_regions":
        return STATUS_TEMPLATES["list_child_regions"].format(
            parent_region_name=args.get("parent_region_name") or "region"
        )
    elif tool_name == "compare_region_trends":
        region_names = args.get("region_names") or []
        return STATUS_TEMPLATES["compare_region_trends"].format(
            region_count=len(region_names)
        )
    elif tool_name == "render_interactive_map":
        return STATUS_TEMPLATES["render_interactive_map"].format(
            region_name=args.get("region_name") or "region"
        )
    elif tool_name == "get_weather_forecast":
        return STATUS_TEMPLATES["get_weather_forecast"].format(
            region_name=args.get("region_name") or "region"
        )
    return f"Processing analysis task"


def _collect_warnings_from_tool_payload(
    tool_name: str, payload: Dict[str, Any], warnings_list: List[str]
) -> None:
    """Extracts and collects transparency notices from tool outputs."""
    if not isinstance(payload, dict):
        return

    # Check for region fallback notices
    notice = payload.get("notice") or payload.get("region_notice")
    if notice and notice not in warnings_list:
        warnings_list.append(notice)

    # Check for date / coverage adjustments
    coverage_notice = payload.get("coverage_notice") or payload.get("date_range_notice")
    if coverage_notice and coverage_notice not in warnings_list:
        warnings_list.append(coverage_notice)

    # Check for centroid fallback
    if payload.get("sampling_method") == "centroid_fallback":
        msg = f"Climate stats for '{payload.get('region_name', 'region')}' sampled using centroid fallback."
        if msg not in warnings_list:
            warnings_list.append(msg)

    # Check for child region list truncation
    if payload.get("truncated"):
        msg = f"Child region list capped at {payload.get('count', 40)} regions."
        if msg not in warnings_list:
            warnings_list.append(msg)

    # Check for failed regions in trend comparison
    failed_regions = payload.get("failed_regions")
    if failed_regions and isinstance(failed_regions, list) and len(failed_regions) > 0:
        msg = f"Could not resolve trend for: {', '.join(failed_regions)}"
        if msg not in warnings_list:
            warnings_list.append(msg)


async def _save_figure(
    payload: dict,
    tool_args: dict,
    figures: list[dict[str, str]],
    store_figure: Callable[[str, str, str, str], Awaitable[str]] | None,
) -> None:
    file_path = payload.get("file_path")
    if not file_path:
        return
    region = payload.get("region_name") or tool_args.get("region_name", "region")
    variable = payload.get("variable") or tool_args.get("variable", "climate")
    figure_type = payload.get("figure_type") or tool_args.get("figure_type", "trend")
    try:
        if store_figure is None:
            filename = await asyncio.to_thread(save_generated_figure, file_path, region, variable, figure_type)
        else:
            filename = await store_figure(file_path, region, variable, figure_type)
    except Exception:
        logger.exception("Could not store a generated figure")
        return
    figures.append({
        "figure_type": figure_type,
        "region_name": region,
        "url": f"/api/agent/files/{filename}",
    })


async def _get_graph_stream(graph: Any, initial_state: dict):
    """
    Support the production graph and simple test doubles without rerunning paid work.
    """
    import inspect

    parameters = inspect.signature(graph.astream).parameters
    if "stream_mode" in parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        async for chunk in graph.astream(initial_state, stream_mode=["messages", "updates"]):
            yield chunk
    else:
        async for chunk in graph.astream(initial_state):
            yield chunk


async def run_agent_streaming(
    query: str,
    seed_messages: list[BaseMessage],
    record_usage: Callable[[int], Awaitable[None]],
    remaining_tokens: Callable[[], int],
    *,
    legacy_response: bool = False,
    store_figure: Callable[[str, str, str, str], Awaitable[str]] | None = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    previous_turn = None
    if len(seed_messages) >= 3:
        question, answer = seed_messages[-3:-1]
        if isinstance(question, HumanMessage) and isinstance(answer, AIMessage):
            if isinstance(question.content, str) and isinstance(answer.content, str):
                previous_turn = (question.content, answer.content)
    topic_result = await asyncio.to_thread(check_topic, query, previous_turn=previous_turn)
    legacy_details = {"topic_check_result": topic_result.model_dump()} if legacy_response else {}
    if not topic_result.allowed:
        yield {"type": "blocked", "message": BLOCK_MESSAGE, **legacy_details}
        return

    initial_state: AgentState = {
        "messages": seed_messages,
        "iterations": 0,
        "stopped_max_iterations": False,
        "remaining_tokens": remaining_tokens,
        "record_usage": record_usage,
    }

    figures: List[Dict[str, str]] = []
    warnings: List[str] = []
    map_action: Optional[Dict[str, Any]] = None
    forecast_data: Optional[Dict[str, Any]] = None
    accumulated_thoughts: List[str] = []
    processed_tool_ids = set()
    processed_ai_ids = set()
    iterations = 0
    hit_cap = False
    last_aimessage: Optional[AIMessage] = None
    call_id_to_tool_call: Dict[str, Dict[str, Any]] = {}

    try:
        # ── Step 4: Stream graph tokens & updates (Multi-tier fallback) ───────
        stream_iter = _get_graph_stream(AGENT_GRAPH, initial_state)

        async for chunk in stream_iter:
            # Case A: Real-time token stream chunk ('messages' | 'updates' | 'values', payload)
            if isinstance(chunk, tuple) and len(chunk) == 2:
                mode, payload = chunk
                if mode == "messages":
                    msg_chunk = payload[0] if isinstance(payload, tuple) and len(payload) > 0 else payload
                    if isinstance(msg_chunk, AIMessageChunk):
                        content = getattr(msg_chunk, "content", "")
                        if isinstance(content, list):
                            for part in content:
                                if isinstance(part, dict):
                                    ptype = part.get("type", "")
                                    if ptype in ("thinking", "thought"):
                                        t = part.get("thinking") or part.get("thought") or part.get("text", "")
                                        if t:
                                            accumulated_thoughts.append(t)
                                            yield {
                                                "type": "thought_delta",
                                                "delta": t,
                                            }
                                    elif ptype == "text":
                                        txt = part.get("text", "")
                                        if txt:
                                            yield {
                                                "type": "content_delta",
                                                "delta": txt,
                                            }
                                elif hasattr(part, "text"):
                                    txt = getattr(part, "text", "")
                                    if txt:
                                        yield {
                                            "type": "content_delta",
                                            "delta": txt,
                                        }
                        elif isinstance(content, str) and content:
                            yield {
                                "type": "content_delta",
                                "delta": content,
                            }

                        # Check additional_kwargs for thinking tokens
                        add_kw = getattr(msg_chunk, "additional_kwargs", {}) or {}
                        if "thinking" in add_kw or "thought" in add_kw:
                            th_chunk = add_kw.get("thinking") or add_kw.get("thought")
                            if isinstance(th_chunk, str) and th_chunk:
                                accumulated_thoughts.append(th_chunk)
                                yield {
                                    "type": "thought_delta",
                                    "delta": th_chunk,
                                }
                    continue
                elif mode in ("updates", "values"):
                    chunk = payload

            # Case B: Node updates or state dicts (from stream_mode='updates' | 'values' or mock dict generators)
            if isinstance(chunk, dict):
                # Subcase B1: Standard node updates dict with node names
                if "agent_node" in chunk or "tool_node" in chunk:
                    if "agent_node" in chunk:
                        node_data = chunk["agent_node"]
                        if isinstance(node_data, dict):
                            iterations = node_data.get("iterations", iterations)
                            hit_cap = node_data.get("stopped_max_iterations", False)
                            if hit_cap:
                                warn_msg = "Agent reached maximum iteration limit."
                                if warn_msg not in warnings:
                                    warnings.append(warn_msg)
                            messages = node_data.get("messages", []) if isinstance(node_data.get("messages"), list) else []
                            if messages:
                                last_msg = messages[-1]
                                if isinstance(last_msg, AIMessage):
                                    last_aimessage = last_msg
                                    msg_id = getattr(last_msg, "id", None) or id(last_msg)
                                    if msg_id not in processed_ai_ids:
                                        processed_ai_ids.add(msg_id)
                                        # Extract thoughts if not streamed as deltas
                                        new_thoughts = _extract_thought_content(last_msg.content)
                                        for t in new_thoughts:
                                            if t not in accumulated_thoughts:
                                                accumulated_thoughts.append(t)

                                    for tc in getattr(last_msg, "tool_calls", []) or []:
                                        tc_id = tc.get("id")
                                        if tc_id:
                                            call_id_to_tool_call[tc_id] = tc

                    if "tool_node" in chunk:
                        node_data = chunk["tool_node"]
                        if isinstance(node_data, dict):
                            messages = node_data.get("messages", []) if isinstance(node_data.get("messages"), list) else []
                            for msg in messages:
                                if isinstance(msg, ToolMessage):
                                    tool_id = getattr(msg, "tool_call_id", None)
                                    if tool_id and tool_id not in processed_tool_ids:
                                        processed_tool_ids.add(tool_id)
                                        tool_name = getattr(msg, "name", "")
                                        raw_content = getattr(msg, "content", "")
                                        try:
                                            parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
                                        except Exception:
                                            parsed = {}

                                        tc_info = call_id_to_tool_call.get(tool_id, {})
                                        tool_args = tc_info.get("args", {})
                                        if not tool_args and last_aimessage and hasattr(last_aimessage, "tool_calls") and last_aimessage.tool_calls:
                                            for tc in last_aimessage.tool_calls:
                                                if tc.get("id") == tool_id:
                                                    tool_args = tc.get("args", {})

                                        # 1. Yield grounded status event (FR-4)
                                        status_msg = _format_status_message(tool_name, tool_args)
                                        yield {
                                            "type": "status",
                                            "message": status_msg,
                                            "tool": tool_name,
                                        }

                                        if isinstance(parsed, dict):
                                            _collect_warnings_from_tool_payload(tool_name, parsed, warnings)

                                            if tool_name == "render_figure" and "error" not in parsed:
                                                await _save_figure(parsed, tool_args, figures, store_figure)

                                            # If interactive map dispatched, capture map_action payload
                                            if tool_name == "render_interactive_map" and parsed.get("status") == "ok":
                                                map_action = parsed

                                            # If weather forecast fetched, capture forecast_data payload
                                            if tool_name == "get_weather_forecast" and parsed.get("action") == "weather_forecast":
                                                forecast_data = parsed

                # Subcase B2: Direct graph state dict (e.g. from stream_mode="values" or direct mock state returns)
                elif "messages" in chunk:
                    messages = chunk.get("messages", []) if isinstance(chunk.get("messages"), list) else []
                    for msg in messages:
                        if isinstance(msg, AIMessage):
                            last_aimessage = msg
                            msg_id = getattr(msg, "id", None) or id(msg)
                            if msg_id not in processed_ai_ids:
                                processed_ai_ids.add(msg_id)
                                new_thoughts = _extract_thought_content(msg.content)
                                for t in new_thoughts:
                                    if t not in accumulated_thoughts:
                                        accumulated_thoughts.append(t)

                            for tc in getattr(msg, "tool_calls", []) or []:
                                tc_id = tc.get("id")
                                if tc_id:
                                    call_id_to_tool_call[tc_id] = tc

                        elif isinstance(msg, ToolMessage):
                            tool_id = getattr(msg, "tool_call_id", None)
                            if tool_id and tool_id not in processed_tool_ids:
                                processed_tool_ids.add(tool_id)
                                tool_name = getattr(msg, "name", "")
                                raw_content = getattr(msg, "content", "")
                                try:
                                    parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
                                except Exception:
                                    parsed = {}

                                tc_info = call_id_to_tool_call.get(tool_id, {})
                                tool_args = tc_info.get("args", {})
                                if not tool_args and last_aimessage and hasattr(last_aimessage, "tool_calls") and last_aimessage.tool_calls:
                                    for tc in last_aimessage.tool_calls:
                                        if tc.get("id") == tool_id:
                                            tool_args = tc.get("args", {})

                                status_msg = _format_status_message(tool_name, tool_args)
                                yield {
                                    "type": "status",
                                    "message": status_msg,
                                    "tool": tool_name,
                                }

                                if isinstance(parsed, dict):
                                    _collect_warnings_from_tool_payload(tool_name, parsed, warnings)
                                    if tool_name == "render_figure" and "error" not in parsed:
                                        await _save_figure(parsed, tool_args, figures, store_figure)

                                    if tool_name == "render_interactive_map" and parsed.get("status") == "ok":
                                        map_action = parsed

                                    if tool_name == "get_weather_forecast" and parsed.get("action") == "weather_forecast":
                                        forecast_data = parsed

        # ── Step 5: Extract final answer and record turn in server state (FR-5) ─
        final_answer = ""
        if last_aimessage and last_aimessage.content:
            final_answer = _extract_text_content(last_aimessage.content)

        if legacy_response:
            legacy_details.update({
                "iterations": iterations,
                "hit_cap": hit_cap,
                "tool_calls_made": list(call_id_to_tool_call.values()),
            })
        yield {
            "type": "result",
            "answer": final_answer,
            "map_action": map_action,
            "forecast": forecast_data,
            "thoughts": accumulated_thoughts,
            "figures": figures,
            "warnings": warnings,
            **legacy_details,
        }

    except Exception:
        logger.exception("Unexpected error in run_agent_streaming")
        yield {
            "type": "error",
            "message": "Something went wrong processing this request. Please try again.",
        }

