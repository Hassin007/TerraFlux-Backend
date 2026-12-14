"""Uvicorn entry point for the cross-process chat integration test."""

import asyncio
import os
from pathlib import Path

from backend import auth as workspace_auth
from backend.agent.streaming import _save_figure
from backend.main import app
from backend.routes import agent
from tools import gee_climate


def verify_test_id_token(token, **kwargs):
    return {
        "uid": token,
        "email": f"{token}@example.test",
        "email_verified": True,
        "firebase": {"sign_in_provider": "google.com"},
    }


async def model_stream(query, messages, record_usage, remaining_tokens, **kwargs):
    figures = []
    if query == "Hold this reply":
        yield {"type": "content_delta", "delta": "Waiting"}
        gate = Path(os.environ["TEST_REPLY_GATE"])
        async with asyncio.timeout(15):
            while not gate.exists():
                await asyncio.sleep(0.05)
        source = Path(os.environ["AGENT_GENERATED_DIR"]) / "fixture.png"
        source.write_bytes(bytes(range(256)) * 1200)
        await _save_figure(
            {"file_path": str(source), "region_name": "Fixture"}, {}, figures, kwargs.get("store_figure"),
        )
    if query == "Continue this reply":
        await record_usage(remaining_tokens())
        answer = f"Continuing: {messages[-2].content}"
    else:
        await record_usage(7)
        answer = f"Analysis for {query}"
    yield {"type": "result", "answer": answer, "figures": figures}


workspace_auth.firebase_app = lambda: object()
workspace_auth.auth.verify_id_token = verify_test_id_token
gee_climate.init_earth_engine = lambda: None
agent.run_agent_streaming = model_stream
