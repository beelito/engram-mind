"""A Model Context Protocol (MCP) server that gives AI sessions a long-term memory.

Run it with ``python -m engram.mcp_server --store PATH`` (or ``engram-mcp``).
It speaks MCP over stdio (one JSON-RPC message per line) and needs nothing
outside the standard library. Every session that starts it with the same
``--store`` shares one memory.

Tools: briefing, remember, recall, update, forget, pin, unpin, history,
changes, related, repeats, corrections, fold_repeats, sleep and the plan tools.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import traceback
from typing import Any, Callable

from . import __version__
from ._types import MergeConflict
from .mind import HIDDEN, PIN, Mind, _iso

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = """\
This server is your long-term memory, shared by every session that uses it.
- At the start of a session, call `briefing` (with the project or topic as
  `subject` if there is one) and follow the rules and preferences it lists.
- Before saying you don't know something about the user or their work, call
  `recall` with a few distinctive words.
- When you learn something that should outlast this session (a preference, a
  rule, a decision, a fact about a project or person, a task left open), call
  `remember` with one short, self-contained sentence. Don't store secrets
  (passwords, keys, card or ID numbers) or passing chatter.
- When a note stops being true, call `update` (status "outdated", or new
  text) rather than adding a contradicting note; the old version is kept in
  its history. Call `forget` only when the user asks.
- When the user says a note must never be lost (a rare but costly gotcha, a
  standing fact), `pin` it, or pass `pinned` to `remember`. A pinned note
  keeps its strength, a sleep pass never removes it, and the briefing lists
  it. `unpin` only when the user asks.
- When `remember` says a new note may correct an older one, check whether it
  does; if it does, `update` the older note to status "outdated". If both can
  be true, leave them.
- To work out a plan without changing memory yet (notes for a change that may
  not happen), call `start_plan`: what you remember, update or forget then
  stays in the plan. Show `plan_changes` to the user, and call `merge_plan`
  only when they say to; `drop_plan` throws the plan away. A plan lasts for
  this session only.
- When the user asks for a sleep pass, call `sleep` to show what it would do,
  then `sleep` with apply once they say to go ahead. For notes it says are
  said often, ask the user whether to make them rules (`update` kind "rule").
- When the user asks to tidy or clean up their memory, call `repeats` to show
  what says the same thing twice, and `fold_repeats` once they say to go ahead.
"""

_NOTE_FIELDS = {
    "kind": {"type": "string", "description":
             "fact, preference, rule, decision, task, person, event or idea (default fact)"},
    "subject": {"type": "string", "description": "What it is about: a project, person or topic"},
    "status": {"type": "string", "description":
               "active (default), open (for work not done), done, or outdated"},
    "tags": {"type": "array", "items": {"type": "string"}, "description": "Short labels"},
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "briefing",
        "title": "Memory briefing",
        "description": "What to know at the start of a session: what changed since the last "
                       "session, rules and preferences, open tasks, recent decisions and the "
                       "strongest other notes, within a size budget. Call this first.",
        "inputSchema": {"type": "object", "properties": {
            "subject": {"type": "string", "description": "Project or topic to put first"},
            "budget": {"type": "integer", "description": "Most characters to return (default 2000)",
                       "minimum": 200, "maximum": 20000},
        }},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "remember",
        "title": "Remember a note",
        "description": "Keep one durable note, written as one short self-contained sentence. "
                       "Remembering the same note again makes it stronger instead of copying it.",
        "inputSchema": {"type": "object", "required": ["text"], "properties": {
            "text": {"type": "string", "description": "The note"},
            **_NOTE_FIELDS,
            "source": {"type": "string", "description": "Who or what it came from"},
            "pinned": {"type": "boolean", "description":
                       "Pin it so it never fades (see pin). Default false"},
        }},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "recall",
        "title": "Recall notes",
        "description": "Find notes by words and exact filters. Results are ranked by fit and "
                       "by how strong each note is, and recalling strengthens them. Outdated "
                       "notes are left out unless status asks for them. Notes often used together "
                       "with the best matches come up too, marked 'linked to #N'. as_of shows "
                       "the notes as they were at a date or time (ISO format). since and until keep only "
                       "notes first written in that span, e.g. since a week ago.",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "A few distinctive words"},
            **_NOTE_FIELDS,
            "as_of": {"type": "string", "description": "ISO date or time, e.g. 2026-12-01"},
            "since": {"type": "string",
                      "description": "Only notes written at or after this ISO date or time"},
            "until": {"type": "string",
                      "description": "Only notes written at or before this ISO date or time"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50,
                      "description": "Most notes to return (default 8)"},
        }},
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "update",
        "title": "Update a note",
        "description": "Change a note's text or fields, for instance status to done or "
                       "outdated. The previous version stays in its history.",
        "inputSchema": {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "integer"},
            "text": {"type": "string"},
            **_NOTE_FIELDS,
        }},
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "forget",
        "title": "Forget a note",
        "description": "Remove a note and its whole history for good. Only when the user asks.",
        "inputSchema": {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "integer"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "pin",
        "title": "Pin a note",
        "description": "Pin a note so it is never lost to disuse: its strength stops fading, "
                       "a sleep pass never removes it, and the briefing lists it after the "
                       "rules. For rare notes that matter a lot. recall with tags [\"pinned\"] "
                       "lists pinned notes.",
        "inputSchema": {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "integer"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "unpin",
        "title": "Unpin a note",
        "description": "Unpin a note: its strength starts fading again from where it is now. "
                       "Only when the user asks.",
        "inputSchema": {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "integer"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "history",
        "title": "Note history",
        "description": "Every version of a note: when it changed and what changed.",
        "inputSchema": {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "integer"}}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "changes",
        "title": "What changed",
        "description": "Notes added, changed, done or outdated since a time: by default since "
                       "the last session began. Changes nothing.",
        "inputSchema": {"type": "object", "properties": {
            "since": {"type": "string", "description": "ISO date or time, e.g. 2026-12-01"}}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "related",
        "title": "Related notes",
        "description": "Notes linked to this one or sharing its subject, kind or tags.",
        "inputSchema": {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "integer"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20}}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "repeats",
        "title": "Find repeated notes",
        "description": "Groups of notes that say the same thing in other words, oldest first in "
                       "each group. Changes nothing. Use it when the user asks to tidy their "
                       "memory, and show them the groups before folding.",
        "inputSchema": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 50}}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "corrections",
        "title": "Find corrected notes",
        "description": "Pairs where a newer note looks like a correction of an older one: the "
                       "same note with one detail changed (a number, a date, a 'not', a name). "
                       "Changes nothing. For each pair that is a real correction, update the "
                       "older note to status outdated; some pairs are two true facts.",
        "inputSchema": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 50}}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "fold_repeats",
        "title": "Fold repeated notes",
        "description": "Fold each group that `repeats` lists into its oldest note: it takes the "
                       "others' tags, sources and strength, every wording stays in its history, "
                       "and the copies are removed. Only when the user asks.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "sleep",
        "title": "Sleep pass",
        "description": "Tidy memory in one pass: fold repeats, forget faint notes untouched for "
                       "months (never rules, preferences, decisions, people or open tasks), and "
                       "list notes said often enough to become rules. Without apply it only "
                       "reports what it would do. Apply only when the user says to.",
        "inputSchema": {"type": "object", "properties": {
            "apply": {"type": "boolean", "description": "Make the changes (default false)"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "focus",
        "title": "Focus on a topic",
        "description": "Say what this session is working on (e.g. 'the settings screen'), so "
                       "memory reads the closest topics ahead of the next recalls. Only helps a "
                       "large memory with meaning search on; harmless otherwise.",
        "inputSchema": {"type": "object", "properties": {
            "about": {"type": "string", "description": "What the work is about, in a few words"},
            "place": {"type": "string", "description":
                      "The project or repository (default: the folder this session runs in)"}}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "export",
        "title": "Export memory to Markdown",
        "description": "Write the memory back out as Markdown files in a folder: one file per "
                       "file the notes came from, each note under its heading. Only when the "
                       "user asks. Files already in the folder are not replaced unless "
                       "overwrite is true; other files there are never touched.",
        "inputSchema": {"type": "object", "required": ["folder"], "properties": {
            "folder": {"type": "string", "description": "The folder to write into"},
            "outdated": {"type": "boolean", "description": "Also write outdated notes (default false)"},
            "meta": {"type": "boolean", "description":
                     "Add a hidden comment after each note with its id, kind, status and strength"},
            "overwrite": {"type": "boolean", "description": "Replace files already there (default false)"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "start_plan",
        "title": "Start a plan",
        "description": "Work in a copy of memory: from now on what you remember, update or "
                       "forget (and what recall finds) stays in the plan until it is merged or "
                       "dropped. Use it for notes about a change that may not happen. One plan "
                       "at a time; it lasts for this session.",
        "inputSchema": {"type": "object", "required": ["name"], "properties": {
            "name": {"type": "string", "description": "A short name for the plan"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "plan_changes",
        "title": "Show the plan's changes",
        "description": "What the open plan has added, changed, marked done or outdated, or "
                       "forgotten, compared with memory. Changes nothing.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "merge_plan",
        "title": "Merge the plan into memory",
        "description": "Bring the open plan's changes into memory and close it. Only when the "
                       "user says to. If memory and the plan changed the same field of a note "
                       "differently, nothing is merged unless prefer says which side wins.",
        "inputSchema": {"type": "object", "properties": {
            "prefer": {"type": "string", "enum": ["plan", "memory"],
                       "description": "Which side wins where both changed the same field"}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "drop_plan",
        "title": "Drop the plan",
        "description": "Throw the open plan away. Memory stays as it is.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
]


class ToolError(Exception):
    """A problem to report to the model as a tool result, not a protocol error."""


def _hits_result(hits: list, empty: str) -> tuple[str, dict]:
    if not hits:
        return empty, {"notes": []}
    return "\n".join(h.line() for h in hits), {"notes": [h.as_dict() for h in hits]}


def _note_args(args: dict) -> dict:
    return {k: args[k] for k in ("kind", "subject", "status", "tags") if args.get(k) not in (None, "")}


class Server:
    tool_list: list[dict[str, Any]] = TOOLS
    instructions = INSTRUCTIONS
    info = {"name": "engram-memory", "title": "Engram memory"}
    episodes = True  # each session is one episode: notes it uses together get linked

    def __init__(self, mind: Mind) -> None:
        self.mind = mind
        self._episode = contextlib.ExitStack()
        if self.episodes:
            self._episode.enter_context(mind.episode())
        self._since: float | None = None
        self._began = False
        self.tools: dict[str, Callable[[dict], tuple[str, dict]]] = {
            "briefing": self.briefing, "remember": self.remember, "recall": self.recall,
            "update": self.update, "forget": self.forget, "pin": self.pin, "unpin": self.unpin,
            "history": self.history,
            "changes": self.changes, "related": self.related, "repeats": self.repeats,
            "corrections": self.corrections, "fold_repeats": self.fold_repeats,
            "sleep": self.sleep, "focus": self.focus, "export": self.export, "start_plan": self.start_plan, "plan_changes": self.plan_changes,
            "merge_plan": self.merge_plan, "drop_plan": self.drop_plan,
        }
        self._plan: tuple[str, Mind] | None = None

    @property
    def cur(self) -> Mind:
        """The memory the tools work on: the open plan, or memory itself."""
        return self._plan[1] if self._plan else self.mind

    def _last_session(self) -> float | None:
        """When the session before this one began, marking this one's start
        the first time it is asked."""
        if not self._began:
            self._since = self.mind.mark_seen()
            self._began = True
        return self._since

    # ---------------------------------------------------------------- tools
    def briefing(self, a: dict) -> tuple[str, dict]:
        text = self.cur.briefing(a.get("subject") or None, budget=int(a.get("budget") or 2000),
                                  since=self._last_session())
        return text, {"briefing": text}

    def changes(self, a: dict) -> tuple[str, dict]:
        since = a.get("since") or self._last_session()
        if since is None:
            return "This is the first session: there is no last time to compare with.", \
                {"since": None, "added": [], "changed": [], "done": [], "outdated": []}
        ch = self.cur.changes(since)
        head = f"Since {ch.since and _iso(ch.since)}: {ch.counts()}."
        return "\n".join([head, *ch.lines()]), {
            "since": _iso(ch.since),
            **{k: [h.as_dict() for h in getattr(ch, k)] for k in ("added", "changed", "done", "outdated")}}

    def remember(self, a: dict) -> tuple[str, dict]:
        text = str(a.get("text") or "").strip()
        if not text:
            raise ToolError("text is required")
        before = len(self.cur)
        nid = self.cur.remember(text, source=str(a.get("source") or ""),
                                pinned=a.get("pinned") is True, **_note_args(a))
        again = len(self.cur) == before
        msg = (f"Already remembered as #{nid}; it is now stronger." if again
               else f"Remembered as #{nid}.")
        if a.get("pinned") is True:
            msg += " It is pinned."
        older = [] if again else self.cur.corrects(nid)
        if older:
            msg += "\nIt may correct an older note. If it does, update that note to status " \
                   "outdated:\n" + "\n".join(h.line() for h in older)
        return msg, {"id": nid, "new": not again, "may_correct": [h.id for h in older]}

    def recall(self, a: dict) -> tuple[str, dict]:
        hits = self.cur.recall(a.get("query") or None, as_of=a.get("as_of") or None,
                                since=a.get("since") or None, until=a.get("until") or None,
                                limit=int(a.get("limit") or 8), **_note_args(a))
        return _hits_result(hits, "No notes match.")

    def update(self, a: dict) -> tuple[str, dict]:
        changes = _note_args(a)
        if a.get("text"):
            changes["text"] = a["text"]
        if not changes:
            raise ToolError("give at least one field to change")
        if "tags" in changes:  # new tags keep a pin; only unpin takes it off
            tags = changes["tags"]
            tags = tags.replace(",", " ").split() if isinstance(tags, str) else list(tags)
            if self.cur.get(self._id(a)).note.pinned and PIN not in tags:
                tags.append(PIN)
            changes["tags"] = tags
        note = self.cur.update(self._id(a), **changes)
        hidden = " It is now left out of recall." if note.status in HIDDEN else ""
        return f"Updated #{self._id(a)}.{hidden}", {"id": self._id(a)}

    def pin(self, a: dict) -> tuple[str, dict]:
        nid = self._id(a)
        was = self.cur.get(nid).note.pinned
        self.cur.pin(nid)
        return (f"#{nid} was already pinned." if was else f"Pinned #{nid}. It will not fade."), \
            {"id": nid, "pinned": True}

    def unpin(self, a: dict) -> tuple[str, dict]:
        nid = self._id(a)
        was = self.cur.get(nid).note.pinned
        self.cur.unpin(nid)
        return (f"Unpinned #{nid}." if was else f"#{nid} was not pinned."), \
            {"id": nid, "pinned": False}

    def forget(self, a: dict) -> tuple[str, dict]:
        note = self.cur.forget(self._id(a))
        return f"Forgot #{self._id(a)}: {note.text}", {"id": self._id(a)}

    def history(self, a: dict) -> tuple[str, dict]:
        versions = self.cur.history(self._id(a))
        lines = []
        for v in versions:
            if v["version"] == 1:
                lines.append(f"v1 {v['at']}: {v['changed'].get('text', '')}")
            else:
                parts = ", ".join(f"{k}: {v['before'].get(k)!r} -> {new!r}"
                                  for k, new in v["changed"].items())
                lines.append(f"v{v['version']} {v['at']}: {parts}")
        return "\n".join(lines), {"versions": versions}

    def related(self, a: dict) -> tuple[str, dict]:
        hits = self.cur.related(self._id(a), limit=int(a.get("limit") or 5))
        return _hits_result(hits, "Nothing related.")

    def repeats(self, a: dict) -> tuple[str, dict]:
        limit = int(a.get("limit") or 20)
        groups = self.cur.similar()
        if not groups:
            return "No notes say the same thing twice.", {"groups": [], "total": 0}
        lines = []
        for g in groups[:limit]:
            lines.append("\n".join(h.line() for h in g))
        more = len(groups) - limit
        tail = f"\n\n{more} more groups." if more > 0 else ""
        text = f"{len(groups)} group{'s' if len(groups) != 1 else ''} of repeats:\n\n" + "\n\n".join(lines) + tail
        return text, {"groups": [[h.as_dict() for h in g] for g in groups[:limit]],
                      "total": len(groups)}

    def corrections(self, a: dict) -> tuple[str, dict]:
        pairs = self.cur.corrections(limit=int(a.get("limit") or 20))
        if not pairs:
            return "No note looks like a correction of another.", {"pairs": []}
        text = "Each pair is an older note, then a newer one that may correct it:\n\n" + \
            "\n\n".join(f"{old.line()}\n{new.line()}" for old, new in pairs)
        return text, {"pairs": [{"older": old.as_dict(), "newer": new.as_dict()} for old, new in pairs]}

    def fold_repeats(self, a: dict) -> tuple[str, dict]:
        removed = self.cur.dedupe(near=True)
        msg = (f"Folded {removed} repeated notes into the notes they repeat."
               if removed else "No repeats to fold.")
        return msg, {"removed": removed}

    def focus(self, a: dict) -> tuple[str, dict]:
        n = self.mind.focus(a.get("place") or None, a.get("about") or None)
        if not n:
            return "Noted. This memory is small enough that every note is ready already.", {"topics": 0}
        return f"Read {n} likely topics ahead.", {"topics": n}

    def export(self, a: dict) -> tuple[str, dict]:
        folder = os.path.expanduser(str(a.get("folder") or ""))
        if not folder:
            raise ValueError("say which folder to write into")
        try:
            r = self.cur.export_markdown(folder, outdated=a.get("outdated") is True,
                                         meta=a.get("meta") is True, overwrite=a.get("overwrite") is True)
        except FileExistsError as e:
            return (f"Nothing written: {e} is already there. Pick an empty folder, or pass "
                    "overwrite to replace the files the export writes."), {"written": False}
        return f"Wrote {r['notes']} notes into {r['files']} files in {r['folder']}.", {"written": True, **r}

    def sleep(self, a: dict) -> tuple[str, dict]:
        apply = a.get("apply") is True
        r = self.cur.sleep(apply=apply)
        parts = [r.summary()]
        if r.faded:
            parts.append(("Forgot:" if apply else "Would forget:") + "\n" +
                         "\n".join(h.line() for h in r.faded[:20]) +
                         (f"\n...and {len(r.faded) - 20} more" if len(r.faded) > 20 else ""))
        if r.recurring:
            parts.append("Said often (ask the user whether to make them rules):\n" +
                         "\n".join(f"{h.line()} (said {n} times)" for h, n in r.recurring))
        if not apply and (r.folded or r.faded):
            parts.append("Nothing was changed. Call sleep with apply once the user says to.")
        return "\n\n".join(parts), {
            "applied": apply, "folded": r.folded, "faded": [h.as_dict() for h in r.faded],
            "recurring": [{**h.as_dict(), "said": n} for h, n in r.recurring]}

    def start_plan(self, a: dict) -> tuple[str, dict]:
        name = str(a.get("name") or "").strip()
        if not name:
            raise ToolError("name the plan")
        if self._plan:
            raise ToolError(f"plan '{self._plan[0]}' is open: merge or drop it first")
        self._plan = (name, self.mind.branch())
        return (f"Started plan '{name}'. What you remember, update or forget now stays in it "
                "until the user says to merge it."), {"plan": name}

    def _open_plan(self) -> tuple[str, Mind]:
        if not self._plan:
            raise ToolError("no plan is open")
        return self._plan

    def plan_changes(self, a: dict) -> tuple[str, dict]:
        name, branch = self._open_plan()
        ch = self.mind.diff(branch)
        head = f"Plan '{name}': {ch.counts()}."
        return "\n".join([head, *ch.lines()]), {
            "plan": name,
            **{k: [h.as_dict() for h in getattr(ch, k)]
               for k in ("added", "changed", "done", "outdated", "forgotten")}}

    def merge_plan(self, a: dict) -> tuple[str, dict]:
        name, branch = self._open_plan()
        prefer = {"plan": "theirs", "memory": "ours", None: None, "": None}.get(a.get("prefer"))
        if a.get("prefer") and prefer is None:
            raise ToolError("prefer is 'plan' or 'memory'")
        ch = self.mind.diff(branch)
        try:
            ids = self.mind.merge(branch, prefer=prefer)
        except MergeConflict as e:
            lines = [f"#{r.id} {f or 'whole note'}: memory has {ours!r}, plan has {theirs!r}"
                     for r, f, ours, theirs in e.conflicts]
            raise ToolError("memory and the plan changed the same thing differently, so nothing "
                            "was merged. Ask the user which side to keep, then merge with prefer "
                            "'plan' or 'memory':\n" + "\n".join(lines)) from None
        self._plan = None
        moved = ", ".join(f"#{b} is now #{n}" for b, n in ids.items() if b != n)
        tail = f" New notes got new numbers: {moved}." if moved else ""
        return (f"Merged plan '{name}' into memory: {ch.counts()}.{tail}",
                {"plan": name, "ids": {str(b): n for b, n in ids.items()}})

    def drop_plan(self, a: dict) -> tuple[str, dict]:
        name, _ = self._open_plan()
        self._plan = None
        return f"Dropped plan '{name}'. Memory is as it was.", {"plan": name}

    @staticmethod
    def _id(a: dict) -> int:
        try:
            return int(a["id"])
        except (KeyError, TypeError, ValueError):
            raise ToolError("id must be a note number") from None

    # ------------------------------------------------------------- protocol
    def handle(self, msg: dict) -> dict | None:
        """Answer one JSON-RPC message. Notifications get no answer."""
        method = msg.get("method")
        mid = msg.get("id")
        if mid is None:  # notification (initialized, cancelled, ...)
            return None
        try:
            result = self._dispatch(method, msg.get("params") or {})
        except _RpcError as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": e.code, "message": str(e)}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, method: str | None, params: dict) -> dict:
        if method == "initialize":
            asked = params.get("protocolVersion")
            return {
                "protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {**self.info, "version": __version__},
                "instructions": self.instructions,
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.tool_list}
        if method == "tools/call":
            name = params.get("name")
            if name not in self.tools:
                raise _RpcError(-32602, f"unknown tool: {name}")
            args = params.get("arguments") or {}
            plan = self._plan[0] if self._plan else None
            try:
                text, data = self.tools[name](args)
            except (ToolError, KeyError, ValueError, TypeError) as e:
                msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
                return {"content": [{"type": "text", "text": f"Error: {msg}"}], "isError": True}
            if plan and self._plan and not name.endswith("_plan") and name != "plan_changes":
                text = f"(In plan '{plan}'.) {text}"
            return {"content": [{"type": "text", "text": text}], "structuredContent": data}
        raise _RpcError(-32601, f"method not found: {method}")

    def serve(self, stdin=None, stdout=None) -> None:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                reply = {"jsonrpc": "2.0", "id": None,
                         "error": {"code": -32700, "message": "parse error"}}
            else:
                try:
                    reply = self.handle(msg) if isinstance(msg, dict) else {
                        "jsonrpc": "2.0", "id": None,
                        "error": {"code": -32600, "message": "invalid request"}}
                except Exception as e:  # keep serving; report the failure
                    traceback.print_exc(file=sys.stderr)
                    reply = {"jsonrpc": "2.0", "id": msg.get("id"),
                             "error": {"code": -32603, "message": f"internal error: {e}"}}
            if reply is not None:
                stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                stdout.flush()


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def default_store() -> str:
    return os.environ.get("ENGRAM_STORE") or os.path.join(
        os.path.expanduser("~"), ".engram", "memory.engram")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="engram-mcp", description=__doc__.splitlines()[0])
    ap.add_argument("--store", default=default_store(),
                    help="memory file (default $ENGRAM_STORE or ~/.engram/memory.engram)")
    ap.add_argument("--half-life", type=float, default=30.0,
                    help="days for an untouched note's strength to halve (default 30)")
    ap.add_argument("--embed", default=os.environ.get("ENGRAM_EMBED", ""),
                    help="meaning search model: fastembed[:MODEL], st[:MODEL] or "
                         "ollama[:MODEL][@URL] (default $ENGRAM_EMBED; off when empty)")
    ap.add_argument("--rerank", default=os.environ.get("ENGRAM_RERANK", ""),
                    help="reranker that rereads the best notes: fastembed[:MODEL] "
                         "(default $ENGRAM_RERANK; off when empty)")
    ap.add_argument("--place", default=os.environ.get("ENGRAM_PLACE", ""),
                    help="where the memory is used, to learn its usual topics (default "
                         "$ENGRAM_PLACE, else the current folder's name)")
    args = ap.parse_args(argv)
    from .meaning import from_spec, reranker_from_spec
    place = args.place or os.path.basename(os.getcwd()) or None
    with Mind(os.path.expanduser(args.store), half_life=args.half_life,
              embed=from_spec(args.embed), rerank=reranker_from_spec(args.rerank),
              place=place) as mind:
        Server(mind).serve()


if __name__ == "__main__":
    main()
