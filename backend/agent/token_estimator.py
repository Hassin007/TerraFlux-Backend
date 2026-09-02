"""
Fallback Token Estimator for TerraFlux Agent.
Provides zero-dependency, heuristic-based token estimation when LLM usage_metadata
is missing, empty, or unpopulated.
"""

import json
import math
from typing import Any, List, Optional, Sequence
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage,
)


def estimate_text_tokens(text: Optional[str]) -> int:
    """
    Estimates token count for raw text using a standard character-heuristic
    (~4 characters per token on average for English / alphanumeric text and code),
    with a minimum of 1 token for non-empty content.
    """
    if not text:
        return 0
    clean = text.strip()
    if not clean:
        return 0
    # ~4 chars per token average in modern BPE tokenizers
    return max(1, math.ceil(len(clean) / 4.0))


def estimate_message_tokens(message: BaseMessage) -> int:
    """
    Estimates token count for a single LangChain BaseMessage instance,
    comprehensive of text content, structured thinking blocks, tool calls,
    and message framing overhead.
    """
    if not message:
        return 0

    tokens = 3  # Base per-message framing overhead (role, formatting tokens)

    # 1. Extract and estimate content
    content = getattr(message, "content", "")
    if isinstance(content, str):
        tokens += estimate_text_tokens(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                tokens += estimate_text_tokens(part)
            elif isinstance(part, dict):
                # Text block
                if "text" in part and part["text"]:
                    tokens += estimate_text_tokens(str(part["text"]))
                # Thinking / reasoning block
                elif "thinking" in part and part["thinking"]:
                    tokens += estimate_text_tokens(str(part["thinking"]))
                else:
                    # Generic dict block
                    tokens += estimate_text_tokens(json.dumps(part))
            elif hasattr(part, "text"):
                tokens += estimate_text_tokens(str(getattr(part, "text", "")))

    # 2. Extract and estimate tool calls on AIMessage
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls and isinstance(tool_calls, list):
        for tc in tool_calls:
            if isinstance(tc, dict):
                tokens += 8  # Tool invocation schema overhead
                name = tc.get("name", "")
                if name:
                    tokens += estimate_text_tokens(str(name))
                args = tc.get("args")
                if args is not None:
                    if isinstance(args, str):
                        tokens += estimate_text_tokens(args)
                    else:
                        tokens += estimate_text_tokens(json.dumps(args))

    # 3. Extract tool name from ToolMessage
    if isinstance(message, ToolMessage):
        tool_name = getattr(message, "name", None)
        if tool_name:
            tokens += estimate_text_tokens(str(tool_name))

    return tokens


def estimate_messages_tokens(messages: Sequence[BaseMessage]) -> int:
    """
    Estimates token count for an entire list/sequence of messages (representing
    the full prompt context plus output response in a reasoning turn).
    """
    if not messages:
        return 0
    total = 3  # Context initialization overhead
    for msg in messages:
        total += estimate_message_tokens(msg)
    return total


def get_total_tokens_or_fallback(
    message: AIMessage,
    context_messages: Optional[Sequence[BaseMessage]] = None,
) -> int:
    """
    Extracts total_tokens from message metadata if available and non-zero;
    otherwise computes a realistic fallback estimate using the heuristic estimator.

    Args:
        message: The AIMessage produced by the model.
        context_messages: Optional full list of messages (history + prompt + outputs)
                          for the current execution step. If provided, the fallback
                          estimates the full input+output context.

    Returns:
        int: Total token count (from metadata or estimated fallback).
    """
    # 1. Check primary LangChain standardized usage_metadata
    if hasattr(message, "usage_metadata") and isinstance(message.usage_metadata, dict):
        total = message.usage_metadata.get("total_tokens")
        if total is not None and isinstance(total, (int, float)) and total > 0:
            return int(total)

    # 2. Check response_metadata (provider-specific fields)
    if hasattr(message, "response_metadata") and isinstance(message.response_metadata, dict):
        meta = message.response_metadata
        usage = meta.get("usage_metadata") or meta.get("token_usage")
        if isinstance(usage, dict):
            total = usage.get("total_tokens") or usage.get("total_token_count")
            if total is not None and isinstance(total, (int, float)) and total > 0:
                return int(total)

    # 3. Fallback heuristic
    if context_messages:
        return estimate_messages_tokens(context_messages)
    return estimate_message_tokens(message)
