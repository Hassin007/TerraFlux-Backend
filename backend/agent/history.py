"""MongoDB storage for private chat history and per-account usage."""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import HTTPException, Request
from pymongo import AsyncMongoClient, DESCENDING, ReturnDocument
from pymongo.errors import DuplicateKeyError

from backend.agent.figure_storage import SharedFigureStorage
from backend.config import settings


RUN_TIMEOUT_SECONDS = 600
LEASE_DURATION = timedelta(seconds=RUN_TIMEOUT_SECONDS + 30)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def quota_error(used: int, day: str) -> HTTPException:
    reset_at = datetime.fromisoformat(day).replace(tzinfo=timezone.utc) + timedelta(days=1)
    return HTTPException(429, {
        "error": "daily_quota_exceeded",
        "message": "Your daily AI token allowance resets at midnight UTC.",
        "tokens_used": used,
        "token_limit": settings.DAILY_USER_TOKEN_LIMIT,
        "retry_after": reset_at.isoformat(),
    }, headers={"Retry-After": str(max(1, int((reset_at - utc_now()).total_seconds())))})


@dataclass(frozen=True)
class ChatRun:
    uid: str
    conversation_id: str
    request_id: str
    lease_id: str
    day: str
    tokens_used: int
    query: str


class ChatHistory:
    def __init__(self, client: AsyncMongoClient):
        self.client = client
        db = client[settings.MONGODB_DB]
        self.chats = db.chat_conversations
        self.turns = db.chat_turns
        self.accounts = db.chat_usage
        self.figures = SharedFigureStorage(db)
        self._indexes_ready = False
        self._index_lock = asyncio.Lock()

    async def ensure_indexes(self) -> None:
        async with self._index_lock:
            if self._indexes_ready:
                return
            await self.chats.create_index([("uid", 1), ("updated_at", DESCENDING), ("_id", DESCENDING)])
            await self.turns.create_index([("uid", 1), ("request_id", 1)], unique=True)
            await self.turns.create_index([("uid", 1), ("conversation_id", 1), ("created_at", 1), ("_id", 1)])
            await self.turns.create_index([("uid", 1), ("figure_paths", 1)])
            await self.figures.ensure_indexes()
            self._indexes_ready = True

    async def begin(self, uid: str, conversation_id: str | None, request_id: str, prompt: str,
                    retry_turn_id: str | None = None, *, query: str | None = None) -> ChatRun:
        now = utc_now()
        day = now.date().isoformat()
        chosen_id = conversation_id or str(uuid4())
        lease_id = str(uuid4())
        expires_at = now + LEASE_DURATION

        async def start(session):
            chat_filter = {"_id": chosen_id, "uid": uid}
            if conversation_id and not await self.chats.find_one(chat_filter, session=session):
                raise HTTPException(404, "Chat not found.")
            if await self.turns.find_one({"uid": uid, "request_id": request_id}, session=session):
                raise HTTPException(409, "This message was already submitted. Reopen the chat to see its status.")

            account = await self.accounts.find_one({"_id": uid}, session=session)
            if account and account.get("lease_until", now) > now:
                raise HTTPException(409, "A reply is already in progress for this account.")
            used = account["used"] if account and account.get("day") == day else 0
            if used >= settings.DAILY_USER_TOKEN_LIMIT:
                raise quota_error(used, day)
            await self.accounts.update_one({"_id": uid}, {"$set": {
                "day": day, "used": used, "lease_id": lease_id, "lease_until": expires_at,
            }}, upsert=True, session=session)

            model_query = query or prompt
            if retry_turn_id:
                previous = await self.turns.find_one({
                    "uid": uid, "conversation_id": chosen_id, "request_id": retry_turn_id,
                    "$or": [{"status": "interrupted"}, {"status": "pending", "lease_until": {"$lte": now}}],
                }, session=session)
                if previous is None or previous["prompt"] != prompt:
                    raise HTTPException(409, "Only an interrupted message can be retried.")
                model_query = previous.get("query", previous["prompt"])
                await self.turns.update_one({"_id": previous["_id"]}, {
                    "$set": {"status": "superseded"}, "$unset": {"prompt": "", "query": ""},
                }, session=session)

            await self.chats.update_one(chat_filter, {
                "$setOnInsert": {"uid": uid, "created_at": now, "title": prompt[:100]},
                "$set": {"updated_at": now},
            }, upsert=not conversation_id, session=session)
            await self.turns.insert_one({
                "uid": uid, "conversation_id": chosen_id, "request_id": request_id,
                "prompt": prompt, "query": model_query, "status": "pending", "created_at": now, "lease_until": expires_at,
            }, session=session)
            return ChatRun(uid, chosen_id, request_id, lease_id, day, used, model_query)

        try:
            async with self.client.start_session() as session:
                return await session.with_transaction(start)
        except DuplicateKeyError:
            raise HTTPException(409, "Another request already started or saved this reply.") from None

    async def charge(self, run: ChatRun, tokens: int) -> int:
        account = await self.accounts.find_one_and_update(
            {"_id": run.uid, "lease_id": run.lease_id}, {"$inc": {"used": tokens}},
            return_document=ReturnDocument.AFTER,
        )
        if account is None:
            raise HTTPException(409, "This reply is no longer active.")
        return account["used"]

    async def recent_turns(self, run: ChatRun) -> list[dict]:
        cursor = self.turns.find({
            "uid": run.uid, "conversation_id": run.conversation_id, "status": "complete",
            "result.blocked": {"$ne": True},
        }, {"prompt": 1, "answer": 1}).sort([("created_at", DESCENDING), ("_id", DESCENDING)]).limit(100)
        return await cursor.to_list()

    async def complete(self, run: ChatRun, result: dict) -> None:
        now = utc_now()
        figure_paths = [figure["url"] for figure in result.get("figures", [])
                        if figure.get("url", "").startswith("/api/agent/files/")]

        async def save(session):
            account = await self.accounts.update_one(
                {"_id": run.uid, "lease_id": run.lease_id, "lease_until": {"$gt": now}},
                {"$unset": {"lease_id": "", "lease_until": ""}}, session=session,
            )
            if not account.matched_count:
                raise HTTPException(409, "This reply is no longer active.")
            await self.turns.update_one({"uid": run.uid, "request_id": run.request_id}, {"$set": {
                "status": "complete", "answer": result["answer"], "completed_at": now,
                "result": {key: result[key] for key in ("forecast", "map_action", "figures", "warnings", "blocked") if key in result},
                "figure_paths": figure_paths,
            }}, session=session)
            await self.chats.update_one({"_id": run.conversation_id, "uid": run.uid},
                                        {"$set": {"updated_at": now}}, session=session)

        async with self.client.start_session() as session:
            await session.with_transaction(save)

    async def interrupt(self, run: ChatRun) -> None:
        await self.turns.update_one({"uid": run.uid, "request_id": run.request_id, "status": "pending"},
                                    {"$set": {"status": "interrupted"}})
        await self.accounts.update_one({"_id": run.uid, "lease_id": run.lease_id},
                                       {"$unset": {"lease_id": "", "lease_until": ""}})

    async def list_chats(self, uid: str, offset: int) -> dict:
        chats = await self.chats.find({"uid": uid}, {"title": 1, "updated_at": 1}).sort([
            ("updated_at", DESCENDING), ("_id", DESCENDING),
        ]).skip(offset).limit(51).to_list()
        return {"chats": [chat_summary(chat) for chat in chats[:50]], "has_more": len(chats) > 50}

    async def load_chat(self, uid: str, conversation_id: str, offset: int) -> dict:
        chat = await self.chats.find_one({"_id": conversation_id, "uid": uid})
        if chat is None:
            raise HTTPException(404, "Chat not found.")
        cursor = self.turns.find({
            "uid": uid, "conversation_id": conversation_id, "status": {"$ne": "superseded"},
        }, {"_id": 0, "uid": 0, "query": 0})
        turns = await cursor.sort([("created_at", 1), ("_id", 1)]).skip(offset).limit(51).to_list()
        now = utc_now()
        for turn in turns:
            expires = turn.pop("lease_until", now)
            if turn["status"] == "pending" and expires <= now:
                turn["status"] = "interrupted"
            turn.pop("figure_paths", None)
            turn.pop("conversation_id", None)
        return {**chat_summary(chat), "turns": turns[:50], "has_more": len(turns) > 50}

    async def rename_chat(self, uid: str, conversation_id: str, title: str) -> dict:
        chat = await self.chats.find_one_and_update(
            {"_id": conversation_id, "uid": uid},
            {"$set": {"title": title}},
            return_document=ReturnDocument.AFTER,
        )
        if chat is None:
            raise HTTPException(404, "Chat not found.")
        return chat_summary(chat)

    async def delete_chat(self, uid: str, conversation_id: str) -> None:
        async def delete(session):
            chat_filter = {"_id": conversation_id, "uid": uid}
            if not await self.chats.find_one(chat_filter, session=session):
                raise HTTPException(404, "Chat not found.")
            result = await self.accounts.update_one(
                {"_id": uid, "$or": [{"lease_until": {"$exists": False}}, {"lease_until": {"$lte": utc_now()}}]},
                {"$unset": {"lease_id": "", "lease_until": ""}, "$inc": {"revision": 1}}, session=session,
            )
            if not result.matched_count:
                raise HTTPException(409, "Wait for the active reply to finish before deleting a chat.")
            await self.turns.delete_many({"uid": uid, "conversation_id": conversation_id}, session=session)
            await self.chats.delete_one(chat_filter, session=session)

        async with self.client.start_session() as session:
            await session.with_transaction(delete)

    async def owns_figure(self, uid: str, filename: str) -> bool:
        return await self.turns.find_one({"uid": uid, "figure_paths": f"/api/agent/files/{filename}"}, {"_id": 1}) is not None

    async def usage(self, uid: str) -> dict:
        now = utc_now()
        reset = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        today = await self.accounts.find_one({"_id": uid, "day": now.date().isoformat()}, {"used": 1})
        return {
            "tokens_used": today["used"] if today else 0,
            "token_limit": settings.DAILY_USER_TOKEN_LIMIT,
            "reset_at": reset.isoformat(),
        }


def chat_summary(chat: dict) -> dict:
    return {"id": chat["_id"], "title": chat["title"], "updated_at": chat["updated_at"]}


async def require_history(request: Request) -> ChatHistory:
    history = getattr(request.app.state, "chat_history", None)
    if history is None:
        raise HTTPException(503, "Saved chats are temporarily unavailable.")
    await history.ensure_indexes()
    return history
