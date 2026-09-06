"""
SSE streaming execution engine for the TerraFlux agent (FR-1, FR-3, FR-4, FR-5).
Reuses the compiled AGENT_GRAPH singleton via .astream() and yields grounded
status events and a structured final result.
"""

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from fastapi import Request
from backend.agent.graph import AGENT_GRAPH, AgentState, _extract_text_content, _extract_thought_content
from backend.agent.guardrails import (
    BLOCK_MESSAGE,
    CONVERSATION_TOKEN_LIMIT,
    CONVERSATION_TOKEN_SAFETY_MARGIN,
    DAILY_USER_TOKEN_LIMIT,
)
from backend.agent.figure_storage import save_generated_figure
from backend.agent.topic_guard import check_topic
from backend.agent.conversation import (
    get_conversation,
    create_conversation,
    touch_conversation,
    record_turn,
    end_conversation,
    build_seed_messages,
    record_user_tokens,
    is_session_expired,
)
from backend.agent.token_estimator import get_total_tokens_or_fallback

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


async def _get_graph_stream(graph: Any, initial_state: dict):
    """
    Progressively attempts multiple stream modes for compatibility with different
    LangGraph versions, test mocks, and runtime graph wrappers.
    Hierarchy:
      1. stream_mode=["messages", "updates"] (LangGraph 0.2+ dual stream)
      2. stream_mode="updates" (LangGraph 0.1+ node update stream)
      3. Parameterless astream(initial_state) (generic / custom mock signature)
    """
    # Tier 1: Dual stream mode
    try:
        async for chunk in graph.astream(initial_state, stream_mode=["messages", "updates"]):
            yield chunk
        return
    except (TypeError, ValueError):
        pass

    # Tier 2: Updates mode string
    try:
        async for chunk in graph.astream(initial_state, stream_mode="updates"):
            yield chunk
        return
    except (TypeError, ValueError):
        pass

    # Tier 3: Parameterless astream invocation
    async for chunk in graph.astream(initial_state):
        yield chunk


async def run_agent_streaming(
    query: str,
    conversation_id: Optional[str] = None,
    client_ip: str = "127.0.0.1",
    user_key: Optional[str] = None,
    was_inactivity_evicted: bool = False,
    request: Optional[Request] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Executes the agent loop in streaming mode over the AGENT_GRAPH singleton with conversational memory (TF-SDD-F07 v4).
    - Streams token-by-token deltas for thoughts and response text in real-time.
    - Yields grounded status events upon tool completions and captures figures.
    - Emits a structured terminal result event with tokens, figures, and warnings.
    """
    effective_user_key = user_key or f"{client_ip}:anonymous"

    # ── Step 0: Resolve or create conversation state ──────────────────────────
    conv_state = None
    if conversation_id:
        conv_state = get_conversation(conversation_id)

    if conv_state is None:
        logger.debug(
            f"run_agent_streaming: conversation_id '{conversation_id}' not found; initializing new conversation for user '{effective_user_key}'"
        )
        conv_state = create_conversation(client_ip, user_key=effective_user_key)
        conversation_id = conv_state.conversation_id

    # If the user was using an expired session, gently notify them upfront
    if was_inactivity_evicted:
        yield {
            "type": "session_expired_notice",
            "message": "Your previous conversation session concluded due to the 1-hour session limit. A new conversation thread has been started.",
            "conversation_id": conversation_id,
        }

    # ── Step 1a: Pre-run Session Duration check (1-hour window) ───────────────
    if is_session_expired(conv_state):
        logger.info(
            f"Conversation '{conversation_id}' reached 1-hour session duration limit."
        )
        end_conversation(conversation_id, reason="session_timeout")
        yield {
            "type": "conversation_ended",
            "reason": "session_timeout",
            "message": "Session duration expired (1-hour limit reached). Rate limited for 2 hours.",
            "tokens_used": conv_state.tokens_used,
            "token_limit": CONVERSATION_TOKEN_LIMIT,
        }
        return

    # ── Step 1b: Pre-run Token Cap check (FR-7, FR-8) ──────────────────────────
    if conv_state.tokens_used >= (CONVERSATION_TOKEN_LIMIT - CONVERSATION_TOKEN_SAFETY_MARGIN):
        logger.info(
            f"Conversation '{conversation_id}' at/over token limit ({conv_state.tokens_used}/{CONVERSATION_TOKEN_LIMIT})."
        )
        end_conversation(conversation_id, reason="token_limit")
        yield {
            "type": "conversation_ended",
            "reason": "token_limit",
            "message": "Conversation token limit reached. Rate limited for 2 hours.",
            "tokens_used": conv_state.tokens_used,
            "token_limit": CONVERSATION_TOKEN_LIMIT,
        }
        return

    # ── Step 2: Pre-agent Topic Guard check (FR-6, FR-13) ─────────────────────
    if request and await request.is_disconnected():
        logger.info(f"Client disconnected before topic check for user '{effective_user_key}'. Aborting.")
        return

    topic_result = check_topic(query)
    if not topic_result.allowed:
        logger.info(f"Streaming blocked by topic guard: '{query[:60]}'")
        touch_conversation(conversation_id)
        yield {
            "type": "blocked",
            "message": BLOCK_MESSAGE,
        }
        return

    # ── Step 3: Build seed messages from stored history (FR-3, Section 5.2) ───
    seed_messages = build_seed_messages(conv_state.messages, query)
    initial_state: AgentState = {
        "messages": seed_messages,
        "iterations": 0,
        "stopped_max_iterations": False,
    }

    figures: List[Dict[str, str]] = []
    warnings: List[str] = []
    map_action: Optional[Dict[str, Any]] = None
    forecast_data: Optional[Dict[str, Any]] = None
    accumulated_thoughts: List[str] = []
    processed_tool_ids = set()
    processed_ai_ids = set()
    last_aimessage: Optional[AIMessage] = None
    call_id_to_tool_call: Dict[str, Dict[str, Any]] = {}
    turn_tokens = 0

    try:
        # ── Step 4: Stream graph tokens & updates (Multi-tier fallback) ───────
        stream_iter = _get_graph_stream(AGENT_GRAPH, initial_state)

        async for chunk in stream_iter:
            # Actively poll for client disconnection to stop processing immediately
            if request and await request.is_disconnected():
                logger.info(f"Client disconnected during graph execution for user '{effective_user_key}'. Aborting.")
                return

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
                            if node_data.get("stopped_max_iterations"):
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
                                        # Extract token usage from metadata with heuristic fallback
                                        turn_tokens += get_total_tokens_or_fallback(last_msg, context_messages=messages)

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

                                            # If figure rendered, store in agent_generated and record URL (FR-6)
                                            if tool_name == "render_figure" and "error" not in parsed:
                                                file_path = parsed.get("file_path")
                                                region_name = parsed.get("region_name") or tool_args.get("region_name", "region")
                                                variable = parsed.get("variable") or tool_args.get("variable", "climate")
                                                fig_type = parsed.get("figure_type") or tool_args.get("figure_type", "trend")

                                                if file_path:
                                                    try:
                                                        saved_filename = save_generated_figure(
                                                            source_path=file_path,
                                                            region_name=region_name,
                                                            variable=variable,
                                                            figure_type=fig_type,
                                                        )
                                                        figures.append({
                                                            "figure_type": fig_type,
                                                            "region_name": region_name,
                                                            "url": f"/api/agent/files/{saved_filename}",
                                                        })
                                                    except Exception as e:
                                                        logger.error(f"Error saving generated figure {file_path}: {e}")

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
                                # Extract token usage from metadata with heuristic fallback
                                turn_tokens += get_total_tokens_or_fallback(msg, context_messages=messages)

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
                                        file_path = parsed.get("file_path")
                                        region_name = parsed.get("region_name") or tool_args.get("region_name", "region")
                                        variable = parsed.get("variable") or tool_args.get("variable", "climate")
                                        fig_type = parsed.get("figure_type") or tool_args.get("figure_type", "trend")
                                        if file_path:
                                            try:
                                                saved_filename = save_generated_figure(
                                                    source_path=file_path,
                                                    region_name=region_name,
                                                    variable=variable,
                                                    figure_type=fig_type,
                                                )
                                                figures.append({
                                                    "figure_type": fig_type,
                                                    "region_name": region_name,
                                                    "url": f"/api/agent/files/{saved_filename}",
                                                })
                                            except Exception as e:
                                                logger.error(f"Error saving generated figure {file_path}: {e}")

                                    if tool_name == "render_interactive_map" and parsed.get("status") == "ok":
                                        map_action = parsed

                                    if tool_name == "get_weather_forecast" and parsed.get("action") == "weather_forecast":
                                        forecast_data = parsed

        # ── Step 5: Extract final answer and record turn in server state (FR-5) ─
        final_answer = ""
        if last_aimessage and last_aimessage.content:
            final_answer = _extract_text_content(last_aimessage.content)

        record_turn(
            conversation_id=conversation_id,
            user_query=query,
            assistant_answer=final_answer,
            turn_tokens=turn_tokens,
        )

        # Record tokens against user's daily quota
        daily_total = record_user_tokens(effective_user_key, turn_tokens)
        current_tokens = conv_state.tokens_used

        # ── Step 6: Yield terminal result event (FR-2, FR-5, FR-9) ────────────
        yield {
            "type": "result",
            "answer": final_answer,
            "map_action": map_action,
            "forecast": forecast_data,
            "thoughts": accumulated_thoughts,
            "figures": figures,
            "warnings": warnings,
            "tokens_used": current_tokens,
            "token_limit": CONVERSATION_TOKEN_LIMIT,
            "daily_tokens_used": daily_total,
            "daily_token_limit": DAILY_USER_TOKEN_LIMIT,
            "conversation_id": conversation_id,
            "conversation_expired": was_inactivity_evicted,
        }

    except Exception as e:
        logger.exception(f"Unexpected error in run_agent_streaming: {e}")
        yield {
            "type": "error",
            "message": "Something went wrong processing this request. Please try again.",
        }

