"""Turn an Obsidian vault into Engram notes, and replay its git history.

The importer is deliberately simple, the way an agent filling a memory would
work: each paragraph, list item, table row or code block becomes one note,
prefixed with the file and heading it sits under. The note's kind and status
come from where the file lives (journal, decisions, handoff, ...) and from the
heading's words (DONE, IN FLIGHT). Nothing is tagged by hand.

History: every commit that touched the tracked folder is replayed in order.
A changed paragraph updates its note (same id, old text kept in its
history), a removed one is marked outdated, a new one is remembered. The
Mind's clock is set to each commit's time, so ``as_of`` sees the vault as git
does.
"""
from __future__ import annotations

import difflib
import re
import subprocess
from dataclasses import dataclass

MAX = 900  # characters per note; longer blocks are split at sentence ends


@dataclass(frozen=True)
class Chunk:
    text: str
    kind: str
    status: str
    subject: str
    tags: str


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True,
                          text=True, errors="replace").stdout


def kind_of(rel: str) -> str:
    low = rel.lower()
    if "/journal/" in low or low.endswith("timeline.md"):
        return "event"
    if low.endswith("decisions.md"):
        return "decision"
    if low.endswith("handoff.md"):
        return "task"
    if "/knowledge/" in low:
        return "fact"
    return "fact"


def status_of(kind: str, heading: str) -> str:
    if kind != "task":
        return "active"
    h = heading.upper()
    if "NEXT" in h or "IN FLIGHT" in h or "NOT CLOSED" in h or "UNCOMMITTED" in h or "PLAN" in h:
        return "open"
    if "DONE" in h or "CLOSED" in h or "COMMITTED" in h:
        return "done"
    return "active"


def _split(text: str) -> list[str]:
    if len(text) <= MAX:
        return [text]
    out, cur = [], ""
    for s in re.split(r"(?<=[.;:])\s+", text):
        if cur and len(cur) + len(s) + 1 > MAX:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    while len(cur) > MAX:  # one very long sentence or code
        out.append(cur[:MAX])
        cur = cur[MAX:]
    if cur:
        out.append(cur)
    return out


def chunks(text: str, rel: str) -> list[Chunk]:
    """The notes one Markdown file turns into."""
    stem = rel.rsplit("/", 1)[-1][:-3]
    folder = rel.split("/")[-2] if "/" in rel else ""
    kind = kind_of(rel)
    lines = text.splitlines()
    desc = ""
    if lines and lines[0].strip() == "---":  # front matter: keep only the description
        for i in range(1, len(lines)):
            if lines[i].startswith("description:"):
                desc = lines[i][12:].strip().strip('"')
            if lines[i].strip() == "---":
                lines = lines[i + 1:]
                break
    heading = stem
    blocks: list[tuple[str, str]] = []
    if desc:
        blocks.append((heading, desc))
    cur: list[str] = []
    fence = False

    def flush() -> None:
        if cur:
            body = " ".join(l.strip() for l in cur).strip()
            if body:
                blocks.append((heading, body))
            cur.clear()

    for line in lines:
        if line.lstrip().startswith("```"):
            cur.append(line)
            if fence:
                flush()
            else:
                pass
            fence = not fence
            continue
        if fence:
            cur.append(line)
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            heading = m.group(2).strip()
            continue
        if not line.strip():
            flush()
            continue
        if re.match(r"^(\s{0,1}[-*+]\s|\d+[.)]\s|\|)", line):  # a new item or table row
            flush()
        cur.append(line)
    flush()
    out = []
    for head, body in blocks:
        prefix = f"[{stem} > {head}] " if head != stem else f"[{stem}] "
        for piece in _split(body):
            out.append(Chunk(prefix + piece, kind, status_of(kind, head), stem, folder.replace(" ", "_")))
    return out


# --------------------------------------------------------------- replay
class Replayer:
    """Keeps each file's chunk list and its note ids, and applies new versions."""

    def __init__(self, mind, clock_box: list[float]) -> None:
        self.mind = mind
        self.clock = clock_box
        self.files: dict[str, list[tuple[Chunk, int]]] = {}
        self.ops = {"remember": 0, "update": 0, "outdate": 0}

    def _new(self, c: Chunk) -> int:
        self.ops["remember"] += 1
        return self.mind.remember(c.text, kind=c.kind, subject=c.subject, status=c.status,
                                  tags=c.tags, source="vault")

    def _outdate(self, nid: int) -> None:
        self.ops["outdate"] += 1
        try:
            self.mind.update(nid, status="outdated")
        except KeyError:
            pass

    def apply(self, rel: str, text: str | None) -> None:
        old = self.files.get(rel, [])
        new = [] if text is None else chunks(text, rel)
        if not old:
            self.files[rel] = [(c, self._new(c)) for c in new]
            return
        sm = difflib.SequenceMatcher(None, [c.text for c, _ in old], [c.text for c in new],
                                     autojunk=False)
        result: list[tuple[Chunk, int]] = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                result.extend(old[i1:i2])
                continue
            olds, news = old[i1:i2], new[j1:j2]
            pairs = _pair([c.text for c, _ in olds], [c.text for c in news]) if op == "replace" else {}
            used = set(pairs.values())
            for oi, (oc, nid) in enumerate(olds):
                if oi not in used:
                    self._outdate(nid)
            back = pairs
            for nj, nc in enumerate(news):
                oi = back.get(nj)
                if oi is not None:
                    nid = olds[oi][1]
                    self.ops["update"] += 1
                    try:
                        self.mind.update(nid, text=nc.text, kind=nc.kind, status=nc.status,
                                         subject=nc.subject, tags=nc.tags)
                        result.append((nc, nid))
                        continue
                    except KeyError:
                        pass
                result.append((nc, self._new(nc)))
        self.files[rel] = result


_KEY = re.compile(r"^\[[^\]]*\]\s*(?:[-*+]\s*)?(?:\[[ xX]\]\s*)?([^0-9]{0,60})")


def _key(text: str) -> str:
    m = _KEY.match(text)
    return (m.group(1) if m else text[:40]).strip().lower()


def _pair(olds: list[str], news: list[str]) -> dict[int, int]:
    """Which old paragraph each new one revises: new index -> old index.

    Same lead words (a table row's first cell, a list item's name) pair first;
    the rest pair greedily by text similarity, at least 0.5. A large block
    falls back to order.
    """
    out: dict[int, int] = {}
    free = set(range(len(olds)))
    keys: dict[str, list[int]] = {}
    for i, t in enumerate(olds):
        keys.setdefault(_key(t), []).append(i)
    for j, t in enumerate(news):
        k = _key(t)
        if len(k) >= 6 and ('|' in k or '`' in k):  # a table row or a named item
            for i in keys.get(k, ()):
                if i in free:
                    out[j] = i
                    free.discard(i)
                    break
    rest = [j for j in range(len(news)) if j not in out]
    if not rest or not free:
        return out
    if len(rest) * len(free) > 4000:
        for j, i in zip(rest, sorted(free)):
            if difflib.SequenceMatcher(None, olds[i], news[j]).quick_ratio() >= 0.5:
                out[j] = i
        return out
    cand = []
    for j in rest:
        for i in free:
            sm = difflib.SequenceMatcher(None, olds[i], news[j])
            if sm.real_quick_ratio() >= 0.5 and sm.quick_ratio() >= 0.5:
                r = sm.ratio()
                if r >= 0.5:
                    cand.append((r, j, i))
    cand.sort(reverse=True)
    for r, j, i in cand:
        if j not in out and i in free:
            out[j] = i
            free.discard(i)
    return out


def history(repo: str, folder: str) -> list[tuple[str, float, list[tuple[str, str]]]]:
    """(commit, time, [(status, path)]) for each commit that touched ``folder``, oldest first."""
    out = []
    raw = _git(repo, "log", "--reverse", "--format=@@%H %ct", "--name-status", "--no-renames",
               "--", folder)
    cur = None
    for line in raw.splitlines():
        if line.startswith("@@"):
            h, t = line[2:].split()
            cur = (h, float(t), [])
            out.append(cur)
        elif line.strip() and cur is not None:
            st, path = line.split("\t", 1)
            if path.endswith(".md"):
                cur[2].append((st[0], path))
    return out


def show(repo: str, commit: str, path: str) -> str:
    return _git(repo, "show", f"{commit}:{path}")


def build(repo: str, vault: str, tracked: str, *, half_life: float = 30.0):
    """A Mind holding the vault: ``tracked`` replayed through git, the rest at HEAD.

    Returns (mind, clock_box, replayer, head_time).
    """
    import os
    from engram.mind import Mind
    box = [0.0]
    mind = Mind(None, half_life=half_life, clock=lambda: box[0])
    rp = Replayer(mind, box)
    for commit, t, changes in history(repo, tracked):
        box[0] = t
        for st, path in changes:
            if st == "D":
                rp.apply(path, None)
            else:
                rp.apply(path, show(repo, commit, path))
    head_t = float(_git(repo, "log", "-1", "--format=%ct").strip())
    box[0] = head_t
    root = os.path.join(repo, vault)
    for dirpath, _, files in os.walk(root):
        if "/." in dirpath:
            continue
        for f in sorted(files):
            if not f.endswith(".md"):
                continue
            rel = os.path.relpath(os.path.join(dirpath, f), repo)
            if rel.startswith(tracked):
                continue
            with open(os.path.join(dirpath, f), encoding="utf-8", errors="replace") as fh:
                rp.apply(rel, fh.read())
    return mind, box, rp, head_t
