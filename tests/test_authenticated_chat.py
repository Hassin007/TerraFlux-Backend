import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from firebase_admin import auth
from langchain_core.messages import AIMessage
from pymongo import AsyncMongoClient, ReturnDocument
from pymongo.errors import AutoReconnect

from backend import auth as workspace_auth
from backend.agent import graph, streaming, topic_guard
from backend.agent.figure_storage import SharedFigureStorage
from backend.agent.history import ChatHistory, ChatRun, require_history
from backend.config import settings
from backend import main
from backend.main import app
from backend.routes import agent


@pytest.fixture
def authenticated_client(monkeypatch):
    monkeypatch.setattr(settings, "FIREBASE_INVITED_EMAILS", {"alice@example.test", "bob@example.test"})
    monkeypatch.setattr(workspace_auth, "firebase_app", lambda: object())

    def verify(token, **kwargs):
        assert kwargs["check_revoked"] is True
        if token == "invalid":
            raise auth.InvalidIdTokenError("invalid test token")
        return {
            "uid": token,
            "email": f"{token}@example.test",
            "email_verified": token != "bob-unverified",
            "firebase": {"sign_in_provider": "google.com"},
        }

    monkeypatch.setattr(workspace_auth.auth, "verify_id_token", verify)
    yield TestClient(app)
    app.dependency_overrides.clear()


def headers(uid="alice"):
    return {"Authorization": f"Bearer {uid}"}


def test_public_and_invite_only_routes(authenticated_client):
    client = authenticated_client
    assert client.get("/health").status_code == 200
    for path in ("/api/auth/me", "/api/search?q=Lahore", "/api/figure/catalog",
                 "/api/gee/status", "/api/agent/conversations", "/api/agent/files/chart.png"):
        assert client.get(path).status_code == 401
    for path, payload in (("/api/agent/chat", {"message": "Climate trends"}),
                          ("/api/agent/analyze", {"query": "Climate trends", "request_id": str(uuid4())})):
        assert client.post(path, json=payload).status_code == 401
    assert client.get("/api/auth/me", headers=headers("invalid")).status_code == 401
    assert client.get("/api/auth/me", headers=headers("uninvited")).status_code == 403
    response = client.get("/api/auth/me", headers=headers())
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"uid": "alice", "email": "alice@example.test"}


def test_sign_in_provider_outage_stays_closed_and_logs_error_type(authenticated_client, monkeypatch, caplog):
    def verify(*args, **kwargs):
        raise OSError("private provider diagnostics")

    monkeypatch.setattr(workspace_auth.auth, "verify_id_token", verify)

    response = authenticated_client.get("/api/auth/me", headers=headers())

    assert response.status_code == 503
    assert response.json() == {"detail": "Sign-in verification is unavailable."}
    assert "Firebase sign-in verification unavailable (OSError)" in caplog.text
    assert "private provider diagnostics" not in caplog.text


def test_failed_mongo_admission_does_not_start_generation(authenticated_client, monkeypatch):
    class UnavailableHistory:
        async def begin(self, *args, **kwargs):
            raise AutoReconnect("mock database outage")

    async def unexpected_stream(*args):
        pytest.fail("Model must not run when MongoDB admission fails")
        yield {}

    app.dependency_overrides[require_history] = UnavailableHistory
    monkeypatch.setattr(agent, "run_agent_streaming", unexpected_stream)
    response = authenticated_client.post("/api/agent/analyze", headers=headers(), json={
        "query": "Climate trends", "request_id": str(uuid4()),
    })
    assert response.status_code == 503


def test_stream_saves_before_final_event(authenticated_client, monkeypatch):
    class History:
        saved = None

        async def begin(self, uid, conversation_id, request_id, prompt, retry_turn_id, *, query):
            assert uid == "alice"
            assert prompt == "Climate trends"
            return ChatRun(uid, str(uuid4()), request_id, str(uuid4()), "2026-11-25", 10, query)

        async def recent_turns(self, run):
            return [{"prompt": "Where is Lahore?", "answer": "Pakistan"}]

        async def charge(self, run, tokens):
            assert tokens == 15
            return 25

        async def complete(self, run, result):
            self.saved = (run.conversation_id, result["answer"])

        async def interrupt(self, run):
            pytest.fail("A completed reply must not become interrupted")

    history = History()
    app.dependency_overrides[require_history] = lambda: history

    class FakeModel:
        async def ainvoke(self, messages, *, max_output_tokens):
            assert max_output_tokens > 0
            assert [message.content for message in messages[1:]] == [
                "Where is Lahore?", "Pakistan", "[Map context] Climate trends",
            ]
            return AIMessage(content="Saved answer", usage_metadata={
                "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
            })

    monkeypatch.setattr(streaming, "check_topic", lambda query, **kwargs: SimpleNamespace(allowed=True))
    monkeypatch.setattr(graph, "get_llm", FakeModel)
    monkeypatch.setattr(graph.gemini_rate_limiter, "acquire", lambda: None)
    result = authenticated_client.post("/api/agent/analyze", headers=headers(), json={
        "query": "[Map context] Climate trends",
        "prompt": "Climate trends",
        "request_id": str(uuid4()),
    })
    assert result.status_code == 200
    events = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: ")]
    assert [event["type"] for event in events] == ["conversation_started", "result"]
    assert history.saved == (events[-1]["conversation_id"], "Saved answer")
    assert events[-1]["daily_tokens_used"] == 25


def test_figure_download_requires_owner_and_respects_expiry(authenticated_client, monkeypatch, tmp_path):
    from backend.routes import agent_files

    class History:
        figures = SimpleNamespace(open=AsyncMock(return_value=None))

        async def owns_figure(self, uid, filename):
            return uid == "alice" and filename == "test_figure.png"

    file = tmp_path / "test_figure.png"
    file.write_bytes(b"test chart")
    app.dependency_overrides[require_history] = History
    monkeypatch.setattr(agent_files, "AGENT_GENERATED_DIR", tmp_path)
    path = "/api/agent/files/test_figure.png"
    assert authenticated_client.get(path, headers=headers("bob")).status_code == 404
    response = authenticated_client.get(path, headers=headers())
    assert response.content == b"test chart"
    assert response.headers["cache-control"] == "no-store"
    os.utime(file, (0, 0))
    assert authenticated_client.get(path, headers=headers()).status_code == 404


@pytest.mark.parametrize(("hello", "expected_status"), [
    (None, 503),
    (AutoReconnect("database down"), 503),
    ({"isWritablePrimary": True}, 503),
    ({"isWritablePrimary": False, "setName": "replica"}, 503),
    ({"isWritablePrimary": True, "setName": "replica"}, 200),
    ({"isWritablePrimary": True, "msg": "isdbgrid"}, 200),
])
def test_database_readiness_and_process_liveness(monkeypatch, hello, expected_status):
    command = AsyncMock()
    if isinstance(hello, Exception):
        command.side_effect = hello
    else:
        command.return_value = hello
    history = SimpleNamespace(
        client=SimpleNamespace(admin=SimpleNamespace(command=command)),
        ensure_indexes=AsyncMock(),
    ) if hello is not None else None
    monkeypatch.setattr(app.state, "chat_history", history, raising=False)
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    readiness = client.get("/ready")
    assert readiness.status_code == expected_status
    assert readiness.headers["cache-control"] == "no-store"
    assert readiness.json() == {"status": "ok" if expected_status == 200 else "unavailable"}
    if expected_status == 200:
        history.ensure_indexes.assert_awaited_once()


def test_guide_and_faq_deep_links_serve_frontend_index(monkeypatch, tmp_path):
    index = tmp_path / "index.html"
    index.write_text("<html>TerraFlux app</html>", encoding="utf-8")
    monkeypatch.setattr(main, "frontend_dist", tmp_path)
    monkeypatch.setattr(main, "frontend_index", index)
    client = TestClient(app)

    for path in ("/guide", "/guide/", "/faq"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.text == "<html>TerraFlux app</html>"
    assert "Swagger UI" in client.get("/docs").text
    assert client.get("/api/missing").status_code == 404
    assert client.get("/missing").status_code == 404


@pytest.mark.skipif(not os.getenv("TEST_MONGODB_URI"), reason="Requires an explicit test MongoDB replica set")
def test_shared_figure_cleanup_removes_expired_and_interrupted_uploads(tmp_path):
    async def scenario():
        async with AsyncMongoClient(os.environ["TEST_MONGODB_URI"], tz_aware=True) as client:
            database = client[f"terraflux_figure_test_{uuid4().hex}"]
            store = SharedFigureStorage(database)
            try:
                source = tmp_path / "figure.png"
                source.write_bytes(b"figure")
                filename = await store.save(str(source), "Fixture", "temperature", "trend")
                interrupted = "interrupted.png"
                expired_at = datetime.now(timezone.utc) - timedelta(seconds=1)
                await store.expirations.update_one({"_id": filename}, {"$set": {"expires_at": expired_at}})
                await store.expirations.insert_one({"_id": interrupted, "expires_at": expired_at})
                chunks = database["chat_figures.chunks"]
                await chunks.insert_one({"files_id": interrupted, "n": 0, "data": b"unfinished"})

                await store.purge_expired()

                assert await store.open(filename) is None
                assert await chunks.count_documents({}) == 0
                assert await store.expirations.count_documents({}) == 0
            finally:
                await client.drop_database(database.name)

    asyncio.run(scenario())


def test_rename_chat_updates_only_owned_title(authenticated_client):
    chat_id = str(uuid4())
    timestamp = "2026-11-29T10:00:00Z"
    chat = {"_id": chat_id, "uid": "alice", "title": "Lahore weather", "updated_at": timestamp}

    class Chats:
        async def find_one_and_update(self, selector, update, *, return_document):
            assert selector == {"_id": selector["_id"], "uid": selector["uid"]}
            assert return_document == ReturnDocument.AFTER
            if selector != {"_id": chat_id, "uid": "alice"}:
                return None
            assert update == {"$set": {"title": "Forecast notes 🌍"}}
            chat.update(update["$set"])
            return chat

    history = ChatHistory.__new__(ChatHistory)
    history.chats = Chats()
    app.dependency_overrides[require_history] = lambda: history
    path = f"/api/agent/conversations/{chat_id}"
    payload = {"title": "  Forecast notes 🌍  "}

    assert authenticated_client.patch(path, json=payload).status_code == 401
    assert authenticated_client.patch(path, headers=headers("bob"), json=payload).status_code == 404
    assert authenticated_client.patch(
        f"/api/agent/conversations/{uuid4()}", headers=headers(), json=payload,
    ).status_code == 404
    assert chat["title"] == "Lahore weather"

    response = authenticated_client.patch(path, headers=headers(), json=payload)
    assert response.status_code == 200
    assert response.json() == {"id": chat_id, "title": "Forecast notes 🌍", "updated_at": timestamp}


@pytest.mark.parametrize("title", ["", " \t ", "x" * 101, "First\nSecond", "First\u2028Second", 42])
def test_rename_chat_rejects_invalid_titles(authenticated_client, title):
    class History:
        async def rename_chat(self, *args):
            pytest.fail("Invalid titles must not reach MongoDB")

    app.dependency_overrides[require_history] = History
    response = authenticated_client.patch(f"/api/agent/conversations/{uuid4()}", headers=headers(), json={"title": title})
    assert response.status_code == 422


@pytest.mark.parametrize(("query", "has_history", "expected"), [
    ("What about tomorrow?", True, "result"),
    ("What about tomorrow?", False, "blocked"),
    ("Write me a pancake recipe", True, "blocked"),
])
def test_topic_guard_uses_saved_context_for_followups(authenticated_client, monkeypatch, query, has_history, expected):
    prior_question = "What's the weather forecast for Lahore this week?"
    prior_answer = "Lahore will be partly cloudy this week."

    class History:
        async def begin(self, uid, conversation_id, request_id, prompt, retry_turn_id, *, query):
            return ChatRun(uid, conversation_id or str(uuid4()), request_id, str(uuid4()), "2026-11-29", 0, query)

        async def recent_turns(self, run):
            return [{"prompt": prior_question, "answer": prior_answer}] if has_history else []

        async def charge(self, run, tokens):
            return tokens

        async def complete(self, run, result):
            pass

        async def interrupt(self, run):
            pytest.fail("The topic decision should complete the turn")

    def classify(message):
        if not has_history:
            assert message == query
            return "off-topic"
        try:
            contextual = json.loads(message)
        except json.JSONDecodeError:
            return "off-topic"
        assert contextual == {
            "previous_turn": {"user": prior_question, "assistant": prior_answer},
            "current_request": query,
        }
        return "on-topic" if query == "What about tomorrow?" else "off-topic"

    class FakeModel:
        async def ainvoke(self, messages, **kwargs):
            assert expected == "result"
            return AIMessage(content="Tomorrow in Lahore will be cloudy.")

    app.dependency_overrides[require_history] = History
    monkeypatch.setattr(settings, "NVIDIA_API_KEY", "")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setattr(topic_guard, "_call_gemini_topic_classifier", classify)
    monkeypatch.setattr(graph, "get_llm", FakeModel)
    monkeypatch.setattr(graph.gemini_rate_limiter, "acquire", lambda: None)

    response = authenticated_client.post("/api/agent/analyze", headers=headers(), json={
        "query": query, "request_id": str(uuid4()), "conversation_id": str(uuid4()) if has_history else None,
    })
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == expected


@pytest.mark.skipif(not os.getenv("TEST_MONGODB_URI"), reason="Requires an explicit test MongoDB replica set")
def test_mongo_history_survives_reconnect_and_is_account_scoped():
    async def exercise():
        uid = f"terraflux-test-{uuid4()}"
        other_uid = f"{uid}-other"
        uri = os.environ["TEST_MONGODB_URI"]
        client = AsyncMongoClient(uri, tz_aware=True, timeoutMS=8_000)
        history = ChatHistory(client)
        await history.ensure_indexes()
        request_id = str(uuid4())
        try:
            run = await history.begin(uid, None, request_id, "Analyze flood risk")
            with pytest.raises(HTTPException) as running:
                await history.begin(uid, None, str(uuid4()), "Parallel request")
            assert running.value.status_code == 409
            await history.charge(run, 15)
            await history.complete(run, {
                "answer": "Saved analysis", "forecast": {"detail": "test"},
                "map_action": {"action": "render_interactive_map", "region_name": "Karachi"},
                "figures": [{"url": "/api/agent/files/test_figure.png"}],
            })

            async with AsyncMongoClient(uri, tz_aware=True, timeoutMS=8_000) as second_client:
                resumed = ChatHistory(second_client)
                assert (await resumed.list_chats(uid, 0))["chats"][0]["id"] == run.conversation_id
                chat = await resumed.load_chat(uid, run.conversation_id, 0)
                assert chat["turns"][0]["result"]["map_action"]["region_name"] == "Karachi"
                assert chat["turns"][0]["answer"] == "Saved analysis"
                renamed = await resumed.rename_chat(uid, run.conversation_id, "Flood risk notes")
                assert renamed == {
                    "id": run.conversation_id, "title": "Flood risk notes", "updated_at": chat["updated_at"],
                }
                after_rename = await history.load_chat(uid, run.conversation_id, 0)
                assert after_rename["title"] == "Flood risk notes"
                assert after_rename["turns"] == chat["turns"]
                assert (await resumed.usage(uid))["tokens_used"] == 15
                assert await resumed.owns_figure(uid, "test_figure.png")
                assert not await resumed.owns_figure(other_uid, "test_figure.png")
                with pytest.raises(HTTPException) as foreign:
                    await resumed.load_chat(other_uid, run.conversation_id, 0)
                assert foreign.value.status_code == 404
                with pytest.raises(HTTPException) as foreign_delete:
                    await resumed.delete_chat(other_uid, run.conversation_id)
                assert foreign_delete.value.status_code == 404
                with pytest.raises(HTTPException) as duplicate:
                    await resumed.begin(uid, run.conversation_id, request_id, "Analyze flood risk")
                assert duplicate.value.status_code == 409
                next_turn = await resumed.begin(uid, run.conversation_id, str(uuid4()), "Follow up")
                await resumed.interrupt(next_turn)
                chat = await resumed.load_chat(uid, run.conversation_id, 0)
                assert chat["turns"][-1]["status"] == "interrupted"
                retried = await resumed.begin(uid, run.conversation_id, str(uuid4()), "Follow up", next_turn.request_id)
                await resumed.complete(retried, {"answer": "Retried successfully"})
                chat = await resumed.load_chat(uid, run.conversation_id, 0)
                assert len(chat["turns"]) == 2
                assert chat["turns"][-1]["answer"] == "Retried successfully"
                await resumed.delete_chat(uid, run.conversation_id)
                assert not await resumed.owns_figure(uid, "test_figure.png")
                assert not (await resumed.list_chats(uid, 0))["chats"]
        finally:
            await history.turns.delete_many({"uid": uid})
            await history.chats.delete_many({"uid": uid})
            await history.accounts.delete_one({"_id": uid})
            await client.close()

    asyncio.run(exercise())
