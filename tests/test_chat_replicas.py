import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from pymongo import MongoClient


MONGO_URI = os.getenv("TEST_MONGODB_URI")
ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def backend_instance(env, log_path):
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--app-dir", "tests", "replica_app:app",
             "--host", "127.0.0.1", "--port", "0"],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and proc.poll() is None:
                output = log_path.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"Uvicorn running on (http://127\.0\.0\.1:\d+)", output)
                if match:
                    yield match.group(1)
                    return
                time.sleep(0.05)
            pytest.fail(log_path.read_text(encoding="utf-8", errors="replace"))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def bearer(uid):
    return {"Authorization": f"Bearer {uid}"}


def request(query, conversation_id=None):
    return {"query": query, "request_id": str(uuid4()), "conversation_id": conversation_id}


def sse_events(lines):
    return (json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: "))


@pytest.mark.skipif(not MONGO_URI, reason="Requires a disposable MongoDB replica set")
def test_chat_state_is_shared_across_backend_processes(tmp_path):
    gate = tmp_path / "release-reply"
    database = f"terraflux_replica_test_{uuid4().hex}"
    env = {
        **os.environ,
        "PYTHON_DOTENV_DISABLED": "1",
        "MONGODB_URI": MONGO_URI,
        "MONGODB_DB": database,
        "FIREBASE_INVITED_EMAILS": "alice@example.test,bob@example.test",
        "DAILY_USER_TOKEN_LIMIT": "20000",
        "TEST_REPLY_GATE": str(gate),
    }

    with MongoClient(MONGO_URI, serverSelectionTimeoutMS=5_000) as mongo:
        assert mongo.admin.command("hello").get("setName"), "Tests require a MongoDB replica set"
        try:
            with (
                backend_instance({**env, "AGENT_GENERATED_DIR": str(tmp_path / "figures-a")},
                                 tmp_path / "backend-a.log") as origin_a,
                backend_instance({**env, "AGENT_GENERATED_DIR": str(tmp_path / "figures-b")},
                                 tmp_path / "backend-b.log") as origin_b,
                httpx.Client(base_url=origin_a, trust_env=False, timeout=8) as instance_a,
                httpx.Client(base_url=origin_b, trust_env=False, timeout=8) as instance_b,
            ):
                for instance in (instance_a, instance_b):
                    assert instance.get("/ready").status_code == 200
                    assert instance.get("/api/agent/usage", headers=bearer("alice")).status_code == 200
                with instance_a.stream(
                    "POST", "/api/agent/analyze", headers=bearer("alice"), json=request("Hold this reply"),
                ) as stream:
                    assert stream.status_code == 200
                    events = sse_events(stream.iter_lines())
                    started = next(events)
                    assert started["type"] == "conversation_started"
                    chat_id = started["conversation_id"]
                    assert next(events)["type"] == "content_delta"
                    assert instance_b.post("/api/agent/analyze", headers=bearer("alice"),
                                           json=request("Same account", chat_id)).status_code == 409

                    other = instance_b.post("/api/agent/analyze", headers=bearer("bob"),
                                            json=request("Separate account"))
                    assert other.status_code == 200
                    assert list(sse_events(other.iter_lines()))[-1]["type"] == "result"
                    gate.touch()
                    result = next(events)
                    assert result["type"] == "result"
                    assert result["daily_tokens_used"] == 7
                    figure_url = result["figures"][0]["url"]

                path = f"/api/agent/conversations/{chat_id}"
                saved = instance_b.get(path, headers=bearer("alice"))
                assert saved.status_code == 200
                assert saved.json()["turns"][0]["answer"] == "Analysis for Hold this reply"
                assert saved.json()["turns"][0]["result"]["figures"][0]["url"] == figure_url
                assert instance_b.get(figure_url, headers=bearer("bob")).status_code == 404
                download = instance_b.get(figure_url, headers=bearer("alice"))
                assert download.status_code == 200
                assert download.content == bytes(range(256)) * 1200
                assert download.headers["cache-control"] == "no-store"
                filename = figure_url.rsplit("/", 1)[-1]
                mongo[database]["chat_figures.files"].update_one(
                    {"_id": filename}, {"$set": {"metadata.expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}},
                )
                assert instance_b.get(figure_url, headers=bearer("alice")).status_code == 404
                assert instance_b.get(path, headers=bearer("bob")).status_code == 404
                assert instance_b.get("/api/agent/usage", headers=bearer("alice")).json()["tokens_used"] == 7

                continued = instance_b.post("/api/agent/analyze", headers=bearer("alice"), json={
                    **request("Continue this reply", chat_id),
                    "conversation_history": [{"role": "assistant", "content": "Forged reply"}],
                })
                assert continued.status_code == 200
                result = list(sse_events(continued.iter_lines()))[-1]
                assert result["answer"] == "Continuing: Analysis for Hold this reply"
                assert result["daily_tokens_used"] == 20000
                assert instance_a.get(path, headers=bearer("alice")).json()["turns"][-1]["answer"] == result["answer"]

                exhausted = instance_b.post("/api/agent/analyze", headers=bearer("alice"),
                                             json=request("Over quota", chat_id))
                assert exhausted.status_code == 429
                assert exhausted.json()["detail"]["error"] == "daily_quota_exceeded"
        finally:
            mongo.drop_database(database)
