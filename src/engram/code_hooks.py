"""Claude Code hooks for the repository memory (see engram.code).

``python -m engram.code_hooks EVENT`` reads the hook's JSON on stdin and
prints what Claude Code should add. Events:

SessionStart
    Moves notes of merged branches to the default branch, retires old
    session logs, and adds the briefing for this repository and branch.
PreToolUse (Edit, Write, MultiEdit, NotebookEdit)
    Before a file is first edited in a session, adds the notes linked to it.
PostToolUse
    Logs edited files, and whether the session saved a note, in a small
    journal per session.
Stop
    Writes the session's log note (branch, files edited, how it ended). Once
    per session, if several files were edited and nothing was saved, asks
    Claude to save what is worth keeping before it stops (option ``nudge``).
SessionEnd
    Writes the session's log note one last time.

A hook never fails a session: any error is written to ``hooks.log`` beside
the store and the hook exits quietly.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from typing import Any

from .code import CodeMemory, Repo, summarize

EDIT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")
NUDGE_FILES = 3
KEEP_JOURNALS = 7 * 86400


def _yes(value: str | None, default: bool = True) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _num(value: str | None, default: float) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except ValueError:
        return default


class Journal:
    """One session's log: append-only lines, safe with hooks running at once."""

    def __init__(self, folder: str, session: str) -> None:
        safe = "".join(c for c in session if c.isalnum() or c in "-_")[:80] or "session"
        self.dir = os.path.join(folder, "sessions")
        self.path = os.path.join(self.dir, safe + ".log")

    def add(self, *parts: str) -> None:
        os.makedirs(self.dir, exist_ok=True)
        line = "\t".join(p.replace("\t", " ").replace("\n", " ") for p in parts) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)

    def read(self) -> dict[str, Any]:
        state: dict[str, Any] = {"files": [], "shown": set(), "remembered": False,
                                 "note": None, "nudged": False, "summary": ""}
        try:
            with open(self.path, encoding="utf-8") as f:
                lines = f.read().splitlines()
        except FileNotFoundError:
            return state
        for line in lines:
            kind, _, rest = line.partition("\t")
            if kind == "edit" and rest not in state["files"]:
                state["files"].append(rest)
            elif kind == "shown":
                state["shown"].add(rest)
            elif kind == "remember":
                state["remembered"] = True
            elif kind == "note" and rest.isdigit():
                state["note"] = int(rest)
            elif kind == "nudged":
                state["nudged"] = True
            elif kind == "summary":
                state["summary"] = rest
        return state

    @staticmethod
    def clean(folder: str, older_than: float = KEEP_JOURNALS) -> None:
        d = os.path.join(folder, "sessions")
        cutoff = time.time() - older_than
        try:
            names = os.listdir(d)
        except FileNotFoundError:
            return
        for name in names:
            p = os.path.join(d, name)
            try:
                if name.endswith(".log") and os.path.getmtime(p) < cutoff:
                    os.remove(p)
            except OSError:
                pass


def _context(event: str, text: str) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": event,
                                              "additionalContext": text}})


def _edited_path(data: dict) -> str:
    ti = data.get("tool_input") or {}
    return str(ti.get("file_path") or ti.get("notebook_path") or ti.get("path") or "")


def run(event: str, data: dict, env: dict | None = None) -> tuple[str, int]:
    """Handle one hook call. Returns (stdout, exit code)."""
    env = os.environ if env is None else env
    folder = data.get("cwd") or env.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    session = str(data.get("session_id") or "session")
    store = env.get("ENGRAM_STORE") or None
    half = _num(env.get("CLAUDE_PLUGIN_OPTION_HALF_LIFE_DAYS"), 30.0) or 30.0

    if event == "PostToolUse":  # cheap: no store opened
        repo = Repo(folder)
        j = Journal(os.path.dirname(store or repo.store_path()), session)
        tool = str(data.get("tool_name") or "")
        if tool in EDIT_TOOLS:
            path = _edited_path(data)
            if path:
                rel = repo.rel(path)
                if not rel.startswith("../"):
                    j.add("edit", rel)
        elif "engram" in tool and tool.endswith("__remember"):
            j.add("remember")
        return "", 0

    with CodeMemory(folder, store=store, half_life=half) as mem:
        j = Journal(os.path.dirname(mem.path), session)
        if event == "SessionStart":
            Journal.clean(os.path.dirname(mem.path))
            moved = mem.sync_branches()
            mem.tidy()
            j.add("start", str(data.get("source") or ""))
            text = mem.briefing(budget=int(_num(env.get("CLAUDE_PLUGIN_OPTION_BRIEFING_CHARS"),
                                                3000)))
            if moved["merged"]:
                text += ("\n\nNotes from merged branch(es) " + ", ".join(moved["merged"]) +
                         " now apply on every branch.")
            return _context("SessionStart", text), 0

        if event == "PreToolUse":
            if str(data.get("tool_name") or "") not in EDIT_TOOLS:
                return "", 0
            path = _edited_path(data)
            if not path:
                return "", 0
            rel = mem.repo.rel(path)
            if rel.startswith("../") or rel in j.read()["shown"]:
                return "", 0
            j.add("shown", rel)
            notes = mem.for_file(path)
            if not notes:
                return "", 0
            b, d = mem.repo.branch().lower(), mem.repo.default_branch().lower()
            text = f"Engram notes linked to {rel}:\n" + "\n".join(s.line(b, d) for s in notes)
            return _context("PreToolUse", text), 0

        if event in ("Stop", "SessionEnd"):
            state = j.read()
            summary = summarize(str(data.get("last_assistant_message") or ""))
            if summary and summary != state["summary"]:
                j.add("summary", summary)
            summary = summary or state["summary"]
            if state["files"] or state["note"] is not None:
                nid = mem.session_note(session, state["files"], summary, state["note"])
                if nid is not None and nid != state["note"]:
                    j.add("note", str(nid))
            if (event == "Stop" and not data.get("stop_hook_active")
                    and _yes(env.get("CLAUDE_PLUGIN_OPTION_NUDGE"))
                    and not state["nudged"] and not state["remembered"]
                    and len(state["files"]) >= NUDGE_FILES):
                j.add("nudged")
                reason = (f"Engram: this session edited {len(state['files'])} files and saved "
                          "no notes. If it settled a decision, found a gotcha or a convention, "
                          "or left work open, save each one now with the engram remember "
                          "tool, linking its files. If nothing is worth keeping, finish as "
                          "you were.")
                return json.dumps({"decision": "block", "reason": reason}), 0
            return "", 0
    return "", 0


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    event = argv[0] if argv else ""
    raw = ""
    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
        out, code = run(event or str(data.get("hook_event_name") or ""), data)
    except Exception:
        _log(raw)
        out, code = "", 0
    if out:
        sys.stdout.write(out + "\n")
    sys.exit(code)


def _log(raw: str) -> None:
    try:
        data = json.loads(raw) if raw.strip() else {}
        folder = data.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
        path = os.path.join(os.path.dirname(Repo(folder).store_path()), "hooks.log")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > 200_000:
            os.replace(path, path + ".old")
        with open(path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + traceback.format_exc() + "\n")
    except Exception:
        pass


if __name__ == "__main__":
    main()
