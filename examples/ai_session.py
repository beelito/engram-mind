"""Two pretend AI sessions sharing one Engram memory through the MCP server.

Run: python examples/ai_session.py
Each session starts the server as a separate program and talks to it the way
an AI client does (JSON-RPC over stdio). The second session knows nothing
except what the first one left in memory.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, os.pardir, "src")
STORE = os.path.join(tempfile.mkdtemp(), "memory.engram")


class Session:
    def __init__(self, name):
        self.name = name
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "engram.mcp_server", "--store", STORE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={**os.environ, "PYTHONPATH": os.path.abspath(SRC)})
        self.next_id = 0
        info = self.rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                       "clientInfo": {"name": name, "version": "1"}})
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        print(f"\n=== {name} connects to {info['serverInfo']['title']} ===")

    def rpc(self, method, params):
        self.next_id += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.next_id,
                                          "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())["result"]

    def tool(self, name, **args):
        shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
        text = self.rpc("tools/call", {"name": name, "arguments": args})["content"][0]["text"]
        print(f"\n> {name}({shown})\n{text}")
        return text

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


s1 = Session("Monday's session")
s1.tool("briefing")
s1.tool("remember", text="Alex wants replies short, with the answer first", kind="preference")
s1.tool("remember", text="Comet's beta is on GitHub and needs its first users",
        subject="Comet", tags=["beta"])
s1.tool("remember", text="Fix the preview lag on the OnePlus pad", kind="task",
        subject="Comet", status="open")
s1.tool("remember", text="Price Comet below Acme and Globex", kind="decision", subject="Comet")
s1.tool("remember", text="Alex wants replies short, with the answer first", kind="preference")
s1.close()

s2 = Session("Tuesday's session")
s2.tool("briefing", subject="Comet")
s2.tool("recall", query="what did we decide about pricing")
s2.tool("update", id=3, status="done")
s2.tool("update", id=4, text="Offer Comet as a yearly plan, still below Acme and Globex")
s2.tool("history", id=4)
s2.tool("recall", subject="Comet")
s2.close()
