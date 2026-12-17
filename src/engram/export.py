"""Write a memory back out as Markdown files, by file and heading.

Every note remembers where it came from, in one of three ways, tried in order:

1. a lead like ``[setup > Install]`` at the start of its text (how a vault
   or a set of notes is usually imported: the file's name, then the heading
   it sat under; ``[setup]`` alone for the text above the first heading),
2. a source that names a file (``docs/setup.md``),
3. its subject (``Kiln``).

Notes with none of these go to ``notes.md``. Inside a file the notes keep the
order they were written in, each under its heading; notes found only by
source or subject are put under a heading for their kind (Rules, Decisions,
Tasks ...). Outdated notes are left out unless asked for, and then go under
their own heading at the end of their file.

Nothing is guessed beyond that, and nothing outside the folder is written:
a source like ``../../x.md`` loses its ``..`` parts.
"""
from __future__ import annotations

import os
import re
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .mind import Mind

FILEISH = re.compile(r"\.(md|markdown|mdx|txt)$", re.I)
KIND_HEADINGS = {"rule": "Rules", "preference": "Preferences", "decision": "Decisions",
                 "task": "Tasks", "event": "Events", "person": "People", "fact": "Facts",
                 "session": "Sessions"}
BAD = re.compile(r'[<>:"|?*\x00-\x1f\\]')
ITEM = re.compile(r"^(\s{0,3}[-*+]\s|\s{0,3}\d+[.)]\s|\|)")


def lead(text: str) -> tuple[str, str | None, int] | None:
    """A ``[file > heading]`` lead at the start of a note: (file, heading or
    None, where the rest begins). Brackets inside the heading (a wiki link
    like ``[[Legal]]``) are matched in pairs."""
    if not text.startswith("["):
        return None
    depth = 0
    for i, ch in enumerate(text):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                break
    else:
        return None
    rest = text[i + 1:]
    if not rest[:1].isspace():
        return None
    inner = text[1:i]
    name, sep, heading = inner.partition(" > ")
    if not name.strip() or "[" in name or "]" in name:
        return None
    return name.strip(), (heading.strip() or None) if sep else None, i + 1 + len(rest) - len(rest.lstrip())


def place_of(note: Any) -> tuple[str, str | None, str]:
    """Where a note goes: (file without .md, heading or None, text to write)."""
    got = lead(note.text)
    if got:
        name, heading, at = got
        return name, heading, note.text[at:]
    for src in (note.source or "").split("; "):
        src = src.strip()
        if FILEISH.search(src) or "/" in src:
            return FILEISH.sub("", src), None, note.text
    if note.subject:
        return note.subject, None, note.text
    return "notes", None, note.text


def safe_path(name: str) -> str:
    """A file name inside the export folder, as a relative path ending .md."""
    parts = []
    for part in name.replace("\\", "/").split("/"):
        part = BAD.sub("-", part).strip().strip(".")
        if part:
            parts.append(part[:120])
    return "/".join(parts or ["notes"]) + ".md"


def _kind_heading(kind: str) -> str:
    return KIND_HEADINGS.get(kind, kind.capitalize() or "Notes")


def _layout(mind: "Mind", outdated: bool) -> "OrderedDict[str, OrderedDict[Any, list]]":
    """file -> heading -> [(note id, note, text)], in the order written."""
    files: OrderedDict[str, OrderedDict[Any, list]] = OrderedDict()
    names: dict[str, str] = {}  # one file per name, whatever its case (Windows, macOS)
    for nid in sorted(mind._ids()):
        note = mind._val(nid)
        old = note.status == "outdated"
        if old and not outdated:
            continue
        name, heading, text = place_of(note)
        path = safe_path(name)
        path = names.setdefault(path.lower(), path)
        if heading is None and lead(note.text) is None:
            heading = _kind_heading(note.kind)
        key = ("outdated", heading) if old else heading
        files.setdefault(path, OrderedDict()).setdefault(key, []).append((nid, note, text))
    for heads in files.values():  # outdated notes at the end of their file
        for key in [k for k in heads if isinstance(k, tuple)]:
            heads.move_to_end(key)
    return files


def _render(heads: "OrderedDict[Any, list]", meta: bool, now: float, mind: "Mind") -> str:
    out: list[str] = []
    said_old = False
    for key, notes in heads.items():
        old = isinstance(key, tuple)
        heading = key[1] if old else key
        if old and not said_old:
            out += ["", "## Outdated", ""]
            said_old = True
        if heading is not None:
            out += ["", f"{'###' if old else '##'} {heading}", ""]
        prev_item = False
        for nid, note, text in notes:
            item = bool(ITEM.match(text))
            if out and out[-1] != "" and not (item and prev_item):
                out.append("")
            out.append(text)
            if meta:
                bits = [f"#{nid}", note.kind, note.status]
                if note.pinned:
                    bits.append("pinned")
                bits.append(f"strength {mind._cx._strength(nid, now):.2f}")
                out.append(f"<!-- engram {' · '.join(bits)} -->")
            prev_item = item and not meta
    return "\n".join(out).strip("\n") + "\n"


def to_markdown(mind: "Mind", folder: str, *, outdated: bool = False, meta: bool = False,
                overwrite: bool = False) -> dict[str, Any]:
    """Write the memory into ``folder`` as Markdown files. Returns
    ``{"folder", "files", "notes", "paths"}``.

    A file already in the folder is not replaced unless ``overwrite``: then
    nothing is written at all and FileExistsError names the first one. Files
    the export does not write are never touched. ``meta`` adds a comment
    after each note with its id, kind, status, pin and strength (hidden when
    the Markdown is shown)."""
    mind._fresh()
    files = _layout(mind, outdated)
    root = os.path.abspath(folder)
    if not overwrite:
        for rel in files:
            if os.path.exists(os.path.join(root, rel)):
                raise FileExistsError(os.path.join(root, rel))
    now, count = mind.clock(), 0
    for rel, heads in files.items():
        path = os.path.join(root, rel)
        if os.path.commonpath([root, os.path.abspath(path)]) != root:  # safe_path keeps it in
            raise ValueError(f"not inside the folder: {rel}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(_render(heads, meta, now, mind))
        os.replace(tmp, path)
        count += sum(len(v) for v in heads.values())
    return {"folder": root, "files": len(files), "notes": count, "paths": list(files)}
