import asyncio
import json
from threading import Event
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from backend.agent import streaming
from backend.agent.figure_storage import save_generated_figure


@pytest.mark.parametrize("node_update", [False, True])
def test_slow_figure_save_does_not_pause_another_chat(monkeypatch, node_update):
    async def exercise():
        loop = asyncio.get_running_loop()
        saving = asyncio.Event()
        release = Event()

        def slow_save(*args):
            loop.call_soon_threadsafe(saving.set)
            assert release.wait(timeout=5), "Figure save blocked the event loop"
            return "stored.png"

        async def graph_stream(graph, state):
            messages = state["messages"]
            if messages == ["figure"]:
                tool = ToolMessage(
                    name="render_figure",
                    tool_call_id="draw",
                    content=json.dumps({"file_path": "pending.png"}),
                )
                yield {"tool_node": {"messages": [tool]}} if node_update else {"messages": [tool]}
            yield {"messages": [AIMessage(content="Completed analysis")]}

        async def collect(account):
            async def record_usage(tokens):
                return None

            return [
                event async for event in streaming.run_agent_streaming(
                    account, [account], record_usage, lambda: 1000,
                )
            ]

        monkeypatch.setattr(streaming, "check_topic", lambda *args, **kwargs: SimpleNamespace(allowed=True))
        monkeypatch.setattr(streaming, "_get_graph_stream", graph_stream)
        monkeypatch.setattr(streaming, "save_generated_figure", slow_save)

        first = asyncio.create_task(collect("figure"))
        try:
            await asyncio.wait_for(saving.wait(), timeout=6)
            second = await asyncio.wait_for(collect("other account"), timeout=2)
            assert second[-1]["answer"] == "Completed analysis"
            assert not first.done()
        finally:
            release.set()
            result = await first

        assert result[-1]["figures"][0]["url"] == "/api/agent/files/stored.png"

    asyncio.run(exercise())


def test_missing_figure_source_does_not_create_a_link(tmp_path):
    dest = tmp_path / "stored"
    with pytest.raises(FileNotFoundError):
        save_generated_figure(tmp_path / "missing.png", "region", "temperature", "trend", target_dir=dest)
    assert list(dest.iterdir()) == []
