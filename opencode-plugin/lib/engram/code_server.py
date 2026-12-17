"""MCP server for a repository's long-term memory (the Claude Code plugin's server).

Run it with ``python -m engram.code_server --project DIR``. It keeps one store
per git repository (inside ``.git/engram/``) and knows the current branch on
every call, so switching branches mid-session just works.

Tools: briefing, remember, recall, known_at, update, pin, unpin, forget, history.
"""
from __future__ import annotations

import argparse
import os
from typing import Any

from .code import KINDS, CodeMemory, Shown
from .mcp_server import Server, ToolError

INSTRUCTIONS = """\
This server is the long-term memory of the repository you are working in. It
keeps notes across sessions: one store per repository, kept inside its git
folder, so nothing is committed. Notes made on a branch other than the default
branch are seen only on that branch until it is merged.
- A briefing is added when a session starts; call `briefing` to see it again.
- Save with `remember`, one short self-contained sentence per note: decisions
  with their reason, gotchas, conventions, and work left open. Link the files a
  note is about with `files`. Leave out secrets and passing chatter.
- Before saying you don't know something about this codebase's history, call
  `recall`. `known_at` shows what was known at a commit.
- When a note stops being true, `update` it (status "outdated" or new text).
- When the user says a note must never be lost (a rare trap that costs a lot,
  like a deploy gotcha), `pin` it or pass `pinned` to `remember`. Pinned notes
  never fade and the briefing lists them. `unpin` only when the user asks.
"""

_FILES = {"type": "array", "items": {"type": "string"},
          "description": "Files the note is about (paths in the repository)"}
_KIND = {"type": "string", "description": ", ".join(KINDS[:-1]) +
         " (default fact). rule/convention: how code here is written; decision: a choice "
         "and its reason; gotcha: a trap and how to avoid it; task: work left open"}
_STATUS = {"type": "string", "description": "active, open (work not done), done or outdated"}
_TAGS = {"type": "array", "items": {"type": "string"}, "description": "Short labels"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "briefing", "title": "Repository memory briefing",
        "description": "What to know about this repository: rules and conventions, open "
                       "tasks, recent decisions, gotchas and the last sessions on this "
                       "branch.",
        "inputSchema": {"type": "object", "properties": {
            "budget": {"type": "integer", "minimum": 300, "maximum": 20000,
                       "description": "Most characters to return (default 3000)"}}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "remember", "title": "Remember a note about this repository",
        "description": "Keep one durable note. Remembering the same text again makes it "
                       "stronger instead of copying it. On a feature branch the note stays "
                       "with that branch unless scope is 'shared'.",
        "inputSchema": {"type": "object", "required": ["text"], "properties": {
            "text": {"type": "string", "description": "The note, one short sentence"},
            "kind": _KIND, "files": _FILES, "tags": _TAGS, "status": _STATUS,
            "subject": {"type": "string", "description": "Area of the code, e.g. 'sync'"},
            "scope": {"type": "string", "enum": ["branch", "shared"],
                      "description": "branch (default): seen on this branch until it is "
                                     "merged; shared: seen on every branch now"},
            "pinned": {"type": "boolean",
                       "description": "Pin it so it never fades (see pin). Default false"},
        }},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "recall", "title": "Recall notes",
        "description": "Find notes by words, kind, files or tags. Notes from other "
                       "branches are left out unless all_branches is true; outdated notes "
                       "unless status asks for them.",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "A few distinctive words"},
            "kind": {"type": "string"}, "files": _FILES, "tags": _TAGS, "status": _STATUS,
            "all_branches": {"type": "boolean"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
        }},
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "known_at", "title": "What was known at a commit",
        "description": "The notes as they stood when a commit was made, from that "
                       "commit's own history: how the memory looked at that point.",
        "inputSchema": {"type": "object", "required": ["commit"], "properties": {
            "commit": {"type": "string", "description": "A commit, tag or branch"},
            "query": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
        }},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "update", "title": "Update a note",
        "description": "Change a note's text, kind, status, files or tags. files and tags "
                       "replace the old ones. The old version stays in its history.",
        "inputSchema": {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "integer"}, "text": {"type": "string"}, "kind": {"type": "string"},
            "status": _STATUS, "subject": {"type": "string"}, "files": _FILES, "tags": _TAGS,
        }},
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "pin", "title": "Pin a note",
        "description": "Pin a note so it is never lost to disuse: its strength stops fading, "
                       "it is never forgotten for fading, and the briefing lists it after the "
                       "rules. For rare notes that cost a lot when missed. recall with tags "
                       "[\"pinned\"] lists pinned notes.",
        "inputSchema": {"type": "object", "required": ["id"],
                        "properties": {"id": {"type": "integer"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "unpin", "title": "Unpin a note",
        "description": "Unpin a note: its strength starts fading again from where it is now. "
                       "Only when the user asks.",
        "inputSchema": {"type": "object", "required": ["id"],
                        "properties": {"id": {"type": "integer"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "forget", "title": "Forget a note",
        "description": "Remove a note and its history for good. Only when the user asks.",
        "inputSchema": {"type": "object", "required": ["id"],
                        "properties": {"id": {"type": "integer"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "history", "title": "Note history",
        "description": "Every version of a note: when it changed and what changed.",
        "inputSchema": {"type": "object", "required": ["id"],
                        "properties": {"id": {"type": "integer"}}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
]


def _shown(items: list[Shown], mem: CodeMemory, empty: str) -> tuple[str, dict]:
    if not items:
        return empty, {"notes": []}
    b, d = mem.repo.branch().lower(), mem.repo.default_branch().lower()
    return "\n".join(s.line(b, d) for s in items), {"notes": [s.as_dict() for s in items]}


def _list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


class CodeServer(Server):
    tool_list = TOOLS
    instructions = INSTRUCTIONS
    info = {"name": "engram", "title": "Engram repository memory"}
    episodes = False  # notes are linked to files and branches instead

    def __init__(self, mem: CodeMemory) -> None:
        super().__init__(mem.mind)
        self.mem = mem
        self.tools = {"briefing": self.briefing, "remember": self.remember,
                      "recall": self.recall, "known_at": self.known_at,
                      "update": self.update, "pin": self.pin, "unpin": self.unpin,
                      "forget": self.forget,
                      "history": self.history}

    def briefing(self, a: dict) -> tuple[str, dict]:
        text = self.mem.briefing(budget=int(a.get("budget") or 3000))
        return text, {"briefing": text}

    def remember(self, a: dict) -> tuple[str, dict]:
        text = str(a.get("text") or "").strip()
        if not text:
            raise ToolError("text is required")
        scope = a.get("scope") or "branch"
        if scope not in ("branch", "shared"):
            raise ToolError("scope is 'branch' or 'shared'")
        nid, new = self.mem.remember(text, kind=a.get("kind") or "fact",
                                     files=_list(a.get("files")), tags=_list(a.get("tags")),
                                     subject=a.get("subject") or "",
                                     status=a.get("status") or "", scope=scope,
                                     pinned=a.get("pinned") is True)
        branch = self.mem.repo.branch()
        where = ""
        if branch and scope == "branch" and branch != self.mem.repo.default_branch():
            where = f" It stays with branch {branch} until that branch is merged."
        msg = f"Remembered as #{nid}.{where}" if new else \
            f"Already remembered as #{nid}; it is now stronger."
        if a.get("pinned") is True:
            msg += " It is pinned."
        return msg, {"id": nid, "new": new}

    def recall(self, a: dict) -> tuple[str, dict]:
        items = self.mem.recall(a.get("query") or None, kind=a.get("kind") or None,
                                files=_list(a.get("files")), tags=_list(a.get("tags")),
                                status=a.get("status") or None,
                                everywhere=bool(a.get("all_branches")),
                                limit=int(a.get("limit") or 8))
        return _shown(items, self.mem, "No notes match.")

    def known_at(self, a: dict) -> tuple[str, dict]:
        commit = str(a.get("commit") or "").strip()
        if not commit:
            raise ToolError("commit is required")
        day, items = self.mem.known_at(commit, a.get("query") or None,
                                       limit=int(a.get("limit") or 10))
        text, data = _shown(items, self.mem, "Nothing was known yet then.")
        data["commit_date"] = day
        return f"As of {commit} ({day}):\n{text}", data

    def update(self, a: dict) -> tuple[str, dict]:
        nid = self._id(a)
        files = _list(a["files"]) if "files" in a else None
        tags = _list(a["tags"]) if "tags" in a else None
        self.mem.update(nid, files=files, tags=tags, text=a.get("text"), kind=a.get("kind"),
                        status=a.get("status"), subject=a.get("subject"))
        return f"Updated #{nid}.", {"id": nid}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="engram-code-mcp", description=__doc__.splitlines()[0])
    ap.add_argument("--project", default=os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd(),
                    help="project folder (default $CLAUDE_PROJECT_DIR or the current folder)")
    ap.add_argument("--store", default=os.environ.get("ENGRAM_STORE") or None,
                    help="memory file (default: inside the repository's .git folder)")
    ap.add_argument("--half-life", type=float, default=30.0,
                    help="days for an untouched note's strength to halve (default 30)")
    ap.add_argument("--embed", default=os.environ.get("ENGRAM_EMBED", ""),
                    help="meaning search model: fastembed[:MODEL], st[:MODEL] or "
                         "ollama[:MODEL][@URL] (default $ENGRAM_EMBED; off when empty)")
    args = ap.parse_args(argv)
    try:
        half = float(args.half_life)
    except ValueError:
        half = 30.0
    from .meaning import from_spec
    with CodeMemory(args.project, store=args.store, half_life=half or 30.0,
                    embed=from_spec(args.embed)) as mem:
        CodeServer(mem).serve()


if __name__ == "__main__":
    main()
