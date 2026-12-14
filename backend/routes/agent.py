"""Authenticated chat, streaming replies, and saved conversation endpoints."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
from typing import Annotated
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, StringConstraints
from pymongo.errors import PyMongoError

from backend.agent.guardrails import CONVERSATION_TOKEN_LIMIT, CONVERSATION_TOKEN_SAFETY_MARGIN
from backend.agent.history import ChatHistory, ChatRun, RUN_TIMEOUT_SECONDS, require_history
from backend.agent.prompts import get_system_prompt
from backend.agent.streaming import run_agent_streaming
from backend.agent.token_estimator import estimate_messages_tokens
from backend.auth import SignedInAccount
from backend.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agent", tags=["Agent"])
History = Annotated[ChatHistory, Depends(require_history)]


class AnalyzeRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12_000)
    prompt: str | None = Field(default=None, min_length=1, max_length=10_000)
    request_id: UUID
    conversation_id: UUID | None = None
    retry_turn_id: UUID | None = None


class AgentChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)


class RenameChatRequest(BaseModel):
    title: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=100, pattern=r"^[^\r\n\u2028\u2029]+$",
    )]


async def seed_messages(history: ChatHistory, run: ChatRun, query: str) -> list:
    prompt = HumanMessage(content=query)
    capacity = min(CONVERSATION_TOKEN_LIMIT, settings.DAILY_USER_TOKEN_LIMIT - run.tokens_used)
    remaining = capacity - CONVERSATION_TOKEN_SAFETY_MARGIN
    remaining -= estimate_messages_tokens([SystemMessage(content=get_system_prompt()), prompt])
    pairs = []
    for turn in await history.recent_turns(run):
        pair = (HumanMessage(content=turn["prompt"]), AIMessage(content=turn["answer"]))
        remaining -= estimate_messages_tokens(pair)
        if remaining <= 0:
            break
        pairs.append(pair)
    return [message for pair in reversed(pairs) for message in pair] + [prompt]


async def run_events(history: ChatHistory, run: ChatRun, *, legacy_response: bool = False) -> AsyncIterator[dict]:
    saved = False
    terminal_error = None
    used = run.tokens_used

    async def record_usage(tokens: int) -> None:
        nonlocal used
        used = await history.charge(run, tokens)

    async def store_figure(path: str, region: str, variable: str, figure_type: str) -> str:
        return await history.figures.save(path, region, variable, figure_type)

    try:
        yield {"type": "conversation_started", "conversation_id": run.conversation_id}
        async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
            seed = await seed_messages(history, run, run.query)
            async with aclosing(run_agent_streaming(
                run.query, seed, record_usage, lambda: settings.DAILY_USER_TOKEN_LIMIT - used,
                legacy_response=legacy_response, store_figure=store_figure,
            )) as events:
                async for event in events:
                    if event["type"] in ("result", "blocked"):
                        result = event if event["type"] == "result" else {"answer": event["message"], "blocked": True}
                        await history.complete(run, result)
                        saved = True
                        yield {
                            **event,
                            "conversation_id": run.conversation_id,
                            "daily_tokens_used": used,
                            "daily_token_limit": settings.DAILY_USER_TOKEN_LIMIT,
                        }
                        return
                    if event["type"] == "error":
                        terminal_error = event["message"]
                        break
                    yield event
    except TimeoutError:
        terminal_error = "The reply timed out. Reopen the chat to retry the saved message."
    except (PyMongoError, HTTPException):
        logger.error("Could not save the agent reply")
        terminal_error = "The reply could not be saved. Reopen the chat to check its status."
    finally:
        if not saved:
            with anyio.CancelScope(shield=True):
                try:
                    await history.interrupt(run)
                except PyMongoError:
                    logger.error("Could not mark the reply as interrupted; the lease will expire")
    if not saved:
        yield {"type": "error", "message": terminal_error or "The reply was interrupted."}


@router.post("/analyze")
async def analyze_stream(req: AnalyzeRequest, account: SignedInAccount, history: History) -> Response:
    query = req.query.strip()
    prompt = (req.prompt or query).strip()
    if not query or not prompt:
        raise HTTPException(422, "Enter a message to continue.")
    if req.retry_turn_id and not req.conversation_id:
        raise HTTPException(422, "An interrupted message needs a conversation ID.")
    run = await history.begin(account.uid, str(req.conversation_id) if req.conversation_id else None,
                              str(req.request_id), prompt, str(req.retry_turn_id) if req.retry_turn_id else None,
                              query=query)

    async def sse():
        queue: asyncio.Queue = asyncio.Queue(maxsize=64)
        finished = object()

        async def worker():
            try:
                async with aclosing(run_events(history, run)) as events:
                    async for event in events:
                        await queue.put(event)
            except Exception:
                logger.exception("Unhandled chat stream failure")
                await queue.put({"type": "error", "message": "The reply was interrupted. Reopen the chat to retry."})
            await queue.put(finished)

        task = asyncio.create_task(worker())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    yield ": ping\n\n"
                    continue
                if item is finished:
                    break
                yield f"data: {json.dumps(item)}\n\n"
        finally:
            with anyio.CancelScope(shield=True), suppress(asyncio.CancelledError):
                task.cancel()
                await task

    return StreamingResponse(sse(), media_type="text/event-stream", headers={
        "Cache-Control": "no-store", "X-Accel-Buffering": "no",
    })


@router.get("/conversations")
async def list_conversations(account: SignedInAccount, history: History, offset: int = Query(0, ge=0)):
    return await history.list_chats(account.uid, offset)


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: UUID, account: SignedInAccount, history: History,
                           offset: int = Query(0, ge=0)):
    return await history.load_chat(account.uid, str(conversation_id), offset)


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(conversation_id: UUID, req: RenameChatRequest, account: SignedInAccount, history: History):
    return await history.rename_chat(account.uid, str(conversation_id), req.title)


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: UUID, account: SignedInAccount, history: History):
    await history.delete_chat(account.uid, str(conversation_id))
    return Response(status_code=204)


@router.get("/usage")
async def get_usage(account: SignedInAccount, history: History):
    return await history.usage(account.uid)


@router.post("/chat", deprecated=True)
async def agent_chat(req: AgentChatRequest, account: SignedInAccount, history: History, response: Response):
    message = req.message.strip()
    if not message:
        raise HTTPException(422, "Enter a message to continue.")
    run = await history.begin(account.uid, None, str(uuid4()), message)
    response.headers["Deprecation"] = "true"
    async with aclosing(run_events(history, run, legacy_response=True)) as events:
        async for event in events:
            if event["type"] in ("blocked", "result"):
                blocked = event["type"] == "blocked"
                return {
                    "reply": event["message"] if blocked else event["answer"],
                    "topic_blocked": blocked,
                    "tool_calls_made": event.get("tool_calls_made", []),
                    "iterations": event.get("iterations", 0),
                    "hit_cap": event.get("hit_cap", False),
                    "topic_check_result": event.get("topic_check_result"),
                }
            if event["type"] == "error":
                raise HTTPException(503, event["message"])
    raise HTTPException(503, "The reply was interrupted.")
