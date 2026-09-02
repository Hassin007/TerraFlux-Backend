"""
Agent HTTP endpoints (Feature 6: TF-SDD-F06 v2).
Exposes POST /api/agent/analyze with Server-Sent Events (SSE) streaming,
and provides backward-compatible deprecated POST /api/agent/chat.
"""

import json
import logging
import inspect
import asyncio
import ipaddress
from datetime import datetime, timezone
from typing import Optional, List
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.config import settings
from backend.agent.streaming import run_agent_streaming
from backend.agent.graph import run_agent
from backend.agent.conversation import (
    get_conversation,
    create_conversation,
    check_ip_cooldown,
    check_user_cooldown,
    sweep_inactive_conversations,
    check_user_daily_token_quota,
)

logger = logging.getLogger("routes.agent")

router = APIRouter(prefix="/api/agent", tags=["Agent"])


class AnalyzeRequest(BaseModel):
    query: str = Field(..., description="User query for geospatial and climate analysis")
    anonymous_id: Optional[str] = Field(None, description="Client-persisted unique anonymous ID")
    conversation_id: Optional[str] = Field(
        None, description="Optional conversation UUID to continue a prior conversation (FR-1)"
    )


class AgentChatRequest(BaseModel):
    message: str = Field(..., description="User query message")


class AgentChatResponse(BaseModel):
    reply: str
    topic_blocked: bool = False
    tool_calls_made: list[dict] = []
    iterations: int = 0
    hit_cap: bool = False
    topic_check_result: Optional[dict] = None


def _is_ip_trusted(ip_str: str, trusted_list: list) -> bool:
    """
    Checks if an IP address string is trusted:
    - Matches exact string names (e.g. 'testclient', 'localhost', '127.0.0.1', '::1')
    - Supports wildcard '*' (trusts all proxies)
    - Supports CIDR ranges (e.g. '10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '127.0.0.0/8')
    """
    clean_ip = (ip_str or "").strip()
    if not clean_ip:
        return False

    for item in trusted_list:
        raw_item = str(item or "").strip()
        if not raw_item:
            continue
        if raw_item == "*" or raw_item.lower() == clean_ip.lower():
            return True
        try:
            net = ipaddress.ip_network(raw_item, strict=False)
            addr = ipaddress.ip_address(clean_ip)
            if addr in net:
                return True
        except ValueError:
            continue

    return False


def get_client_ip(request: Request) -> str:
    """
    Extracts client IP safely:
    Only trusts X-Forwarded-For or X-Real-IP if the direct socket connection
    (request.client.host) originates from a configured trusted proxy, test environment,
    or matches a configured CIDR block / wildcard.
    Otherwise returns direct request.client.host.
    """
    direct_ip = request.client.host.strip() if request.client and request.client.host else "127.0.0.1"
    trusted_proxies = list(getattr(settings, "TRUSTED_PROXIES", ["127.0.0.1", "::1"]))
    trusted_proxies.extend(["127.0.0.1", "::1", "testclient", "localhost"])

    # If direct connection is from a trusted reverse proxy, inspect forwarding headers
    if _is_ip_trusted(direct_ip, trusted_proxies):
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if parts:
                return parts[0]

        real_ip = request.headers.get("x-real-ip")
        if real_ip and real_ip.strip():
            return real_ip.strip()

    return direct_ip


@router.post("/analyze")
async def analyze_stream(req: AnalyzeRequest, request: Request) -> Response:
    """
    Streams SSE events for the agent reasoning loop with conversational memory and daily quotas (TF-SDD-F07 v3).
    - Validates anonymous_id + IP fingerprint.
    - Enforces 200k daily token quota per user.
    - Runs lazy 30m inactivity sweep across conversations.
    - Streams SSE events ('status', 'result', 'blocked', 'session_expired_notice', 'conversation_ended', 'daily_quota_exceeded', 'error').
    """
    import uuid
    query = (req.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    anonymous_id = (req.anonymous_id or "").strip() or str(uuid.uuid4())

    # Extract client IP and user fingerprint
    client_ip = get_client_ip(request)
    user_key = f"{client_ip}:{anonymous_id}"

    # ── Step 0b: Check Daily User Token Quota (200,000 tokens/day)
    allowed_quota, tokens_used, reset_at = check_user_daily_token_quota(user_key)
    if not allowed_quota:
        now = datetime.now(timezone.utc)
        retry_after_sec = max(1, int((reset_at - now).total_seconds()))
        retry_iso = reset_at.isoformat().replace("+00:00", "Z")
        logger.info(f"User '{user_key}' exceeded daily token quota ({tokens_used}/{settings.DAILY_USER_TOKEN_LIMIT}). Rejected until {retry_iso}")
        return Response(
            content=json.dumps({
                "error": "daily_quota_exceeded",
                "message": f"You have reached your daily limit of {settings.DAILY_USER_TOKEN_LIMIT:,} tokens. Your quota resets at UTC midnight.",
                "retry_after": retry_iso,
                "tokens_used": tokens_used,
                "token_limit": settings.DAILY_USER_TOKEN_LIMIT,
            }),
            status_code=429,
            media_type="application/json",
            headers={"Retry-After": str(retry_after_sec)},
        )

    # Lazy cleanup of conversations inactive for > 30 minutes
    sweep_inactive_conversations()

    # ── Step 1: Check Conversation & User Cooldown (FR-1, FR-4, FR-10, FR-11, FR-12)
    provided_conv_id = (req.conversation_id or "").strip() or None
    target_conversation_id: Optional[str] = None
    was_inactivity_evicted = False
    if req.conversation_id:
        existing_state = get_conversation(req.conversation_id)
        if existing_state is not None:
            # Continuing an existing, active conversation -> allowed within 1-hour session window
            target_conversation_id = existing_state.conversation_id
        else:
            was_inactivity_evicted = True

    # If new conversation or prior conversation expired / ended
    if target_conversation_id is None:
        cooldown_ends = check_user_cooldown(user_key)
        if cooldown_ends is not None:
            now = datetime.now(timezone.utc)
            if cooldown_ends.tzinfo is None:
                cooldown_ends = cooldown_ends.replace(tzinfo=timezone.utc)
            retry_after_sec = max(1, int((cooldown_ends - now).total_seconds()))
            retry_iso = cooldown_ends.isoformat().replace("+00:00", "Z")

            logger.info(f"User '{user_key}' rejected under cooldown until {retry_iso} (Retry-After: {retry_after_sec}s)")
            return Response(
                content=json.dumps({
                    "error": "rate_limited",
                    "message": f"Rate limit cooldown active. Please try again after {retry_iso}.",
                    "retry_after": retry_iso,
                }),
                status_code=429,
                media_type="application/json",
                headers={"Retry-After": str(retry_after_sec)},
            )

        # Allowed to start new conversation
        new_conv = create_conversation(client_ip, user_key=user_key)
        target_conversation_id = new_conv.conversation_id

    # ── Step 2: Open SSE Stream (FR-1, FR-2, FR-3, FR-5) ──────────────────────
    async def sse_event_generator():
        queue: asyncio.Queue = asyncio.Queue()
        done_sentinel = object()

        async def worker():
            try:
                # Adaptively pass keyword arguments for backward compatibility with mocks
                sig = inspect.signature(run_agent_streaming)
                params = sig.parameters
                kwargs = {}
                if "conversation_id" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    kwargs["conversation_id"] = target_conversation_id
                if "client_ip" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    kwargs["client_ip"] = client_ip
                if "user_key" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    kwargs["user_key"] = user_key
                if "was_inactivity_evicted" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    kwargs["was_inactivity_evicted"] = was_inactivity_evicted
                if "request" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    kwargs["request"] = request

                async for event_dict in run_agent_streaming(query, **kwargs):
                    await queue.put(event_dict)
            except Exception as e:
                logger.exception(f"Unhandled error in analyze SSE stream generator worker: {e}")
                await queue.put(e)
            finally:
                await queue.put(done_sentinel)

        worker_task = asyncio.create_task(worker())

        try:
            while True:
                try:
                    # 15s keepalive heartbeat (Issue 1.4)
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    if item is done_sentinel:
                        break
                    if isinstance(item, Exception):
                        err_payload = json.dumps({
                            "type": "error",
                            "message": "Something went wrong processing this request. Please try again."
                        })
                        yield f"data: {err_payload}\n\n"
                        break
                    data_json = json.dumps(item)
                    yield f"data: {data_json}\n\n"
                except asyncio.TimeoutError:
                    if request and await request.is_disconnected():
                        logger.info(f"Client disconnected during keepalive wait for user '{user_key}'.")
                        break
                    # SSE comment keepalive
                    yield ": ping\n\n"
        finally:
            if not worker_task.done():
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )



@router.post("/chat", response_model=AgentChatResponse, deprecated=True)
async def agent_chat(req: AgentChatRequest, response: Response):
    """
    DEPRECATED: Synchronous blocking chat endpoint for TerraFlux geospatial agent (FR-10).
    Marked deprecated in favor of streaming POST /api/agent/analyze.
    Emits a deprecation warning and returns a Deprecation response header.
    """
    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    logger.warning(
        "⚠️ DEPRECATION WARNING: POST /api/agent/chat is deprecated. "
        "Please migrate to the streaming endpoint POST /api/agent/analyze."
    )
    response.headers["Deprecation"] = "true"

    result = await run_in_threadpool(run_agent, message)
    return AgentChatResponse(
        reply=result.get("final_answer", ""),
        topic_blocked=result.get("topic_blocked", False),
        tool_calls_made=result.get("tool_calls", []),
        iterations=result.get("iterations", 0),
        hit_cap=result.get("hit_cap", False),
        topic_check_result=result.get("topic_check_result"),
    )
