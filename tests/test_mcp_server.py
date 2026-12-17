"""The MCP server, spoken to the way an AI client would."""
import io
import json
import os
import subprocess
import sys

import pytest

from engram.mcp_server import TOOLS, Server
from engram.mind import Mind

SRC = os.path.join(os.path.dirname(__file__), os.pardir, "src")


def rpc(server, method, params=None, mid=1):
    out = server.handle({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}})
    return out


def call(server, name, **args):
    res = rpc(server, "tools/call", {"name": name, "arguments": args})["result"]
    return res


@pytest.fixture
def server(tmp_path):
    return Server(Mind(tmp_path / "mem.engram"))


def test_initialize_and_list_tools(server):
    res = rpc(server, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                     "clientInfo": {"name": "t", "version": "0"}})["result"]
    assert res["protocolVersion"] == "2025-06-18"
    assert "briefing" in res["instructions"]
    assert rpc(server, "initialize", {"protocolVersion": "1999-01-01"})["result"][
        "protocolVersion"] == "2025-11-25"
    names = [t["name"] for t in rpc(server, "tools/list")["result"]["tools"]]
    assert names == ["briefing", "remember", "recall", "update", "forget", "pin", "unpin",
                     "history", "changes", "related", "repeats", "corrections", "fold_repeats",
                     "sleep", "focus", "export", "start_plan", "plan_changes", "merge_plan", "drop_plan"]
    assert all(t["inputSchema"]["type"] == "object" for t in TOOLS)
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert rpc(server, "nope")["error"]["code"] == -32601


def test_a_session_remembers_and_the_next_one_recalls(tmp_path):
    path = tmp_path / "mem.engram"
    s1 = Server(Mind(path))
    r = call(s1, "remember", text="Alex likes motion graphics", kind="preference")
    assert r["structuredContent"] == {"id": 1, "new": True, "may_correct": []}
    again = call(s1, "remember", text="Alex likes motion graphics", kind="preference")
    assert "stronger" in again["content"][0]["text"]
    task = call(s1, "remember", text="Comet needs its first beta users", subject="Comet",
                kind="task", status="open", tags=["beta"])["structuredContent"]["id"]
    s1.mind.close()

    s2 = Server(Mind(path))  # a later session
    brief = call(s2, "briefing", subject="Comet")["content"][0]["text"]
    assert "motion graphics" in brief and "Open tasks" in brief
    found = call(s2, "recall", query="beta users")
    assert found["structuredContent"]["notes"][0]["subject"] == "Comet"
    assert call(s2, "update", id=task, status="done")["content"][0]["text"] == f"Updated #{task}."
    hist = call(s2, "history", id=task)["content"][0]["text"]
    assert "'open' -> 'done'" in hist
    assert call(s2, "recall", status="open")["content"][0]["text"] == "No notes match."
    assert "Forgot #1" in call(s2, "forget", id=1)["content"][0]["text"]


def test_tool_errors_are_results_not_crashes(server):
    for name, args in [("remember", {}), ("forget", {"id": 42}), ("update", {"id": "x"}),
                       ("update", {"id": 1}), ("recall", {"as_of": "not a date"})]:
        res = call(server, name, **args)
        assert res["isError"] is True and res["content"][0]["text"].startswith("Error:")
    assert rpc(server, "tools/call", {"name": "fly"})["error"]["code"] == -32602


def test_stdio_loop(tmp_path):
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-11-25", "capabilities": {}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "remember", "arguments": {"text": "hello"}}},
    ]
    stdin = io.StringIO("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
    stdout = io.StringIO()
    Server(Mind(tmp_path / "m.engram")).serve(stdin, stdout)
    out = [json.loads(x) for x in stdout.getvalue().splitlines()]
    assert [o.get("id") for o in out] == [1, 2, None]
    assert out[2]["error"]["code"] == -32700


def test_runs_as_a_program(tmp_path):
    env = {**os.environ, "PYTHONPATH": os.path.abspath(SRC)}
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "remember", "arguments": {"text": "from a real process"}}},
    ]
    done = subprocess.run([sys.executable, "-m", "engram.mcp_server", "--store",
                           str(tmp_path / "p.engram")], input="\n".join(map(json.dumps, msgs)) + "\n",
                          capture_output=True, text=True, env=env, timeout=30)
    out = [json.loads(x) for x in done.stdout.splitlines()]
    assert out[1]["result"]["structuredContent"]["id"] == 1
    assert len(Mind(tmp_path / "p.engram")) == 1


def test_official_mcp_client(tmp_path):
    mcp = pytest.importorskip("mcp")
    anyio = pytest.importorskip("anyio")
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable, args=["-m", "engram.mcp_server", "--store", str(tmp_path / "c.engram")],
        env={**os.environ, "PYTHONPATH": os.path.abspath(SRC)})

    async def run():
        async with stdio_client(params) as (r, w):
            async with mcp.ClientSession(r, w) as s:
                await s.initialize()
                assert len((await s.list_tools()).tools) == 20
                await s.call_tool("remember", {"text": "Nova targets smartwatches", "subject": "Nova"})
                res = await s.call_tool("recall", {"query": "smartwatch"})
                return res.content[0].text

    assert "Nova targets smartwatches" in anyio.run(run)


def test_repeats_then_fold(server):
    for t in ["Sara is Comet's designer", "Sara is the designer on the Comet project",
              "Priya owns the payments code", "The logo uses the teal brand colour"]:
        call(server, "remember", text=t)
    res = call(server, "repeats")
    assert "1 group of repeats" in res["content"][0]["text"]
    assert res["structuredContent"]["total"] == 1
    assert len(server.mind) == 4
    res = call(server, "fold_repeats")
    assert res["structuredContent"]["removed"] == 1 and len(server.mind) == 3
    assert "No notes say" in call(server, "repeats")["content"][0]["text"]
