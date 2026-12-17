"""Long-term memory for coding sessions, one store per git repository.

:class:`CodeMemory` puts a :class:`~engram.mind.Mind` on top of a repository.
Every note it keeps remembers where it came from as tags:

``branch:<name>``
    The git branch the note was made on. A note made on the default branch is
    seen everywhere; a note made on another branch is seen only on that branch
    until the branch is merged, when :meth:`CodeMemory.sync_branches` moves it
    to the default branch. Notes of a branch that was deleted without being
    merged are marked outdated (kept in history, left out of recall).
``file:<path>``
    A file the note is about, relative to the repository root. Before a file
    is edited, :meth:`CodeMemory.for_file` finds the notes linked to it.
``commit:<sha>`` and ``base:<sha>``
    HEAD when the note was made, and where its branch left the default
    branch. :meth:`CodeMemory.known_at` uses them to show what was known at a
    commit: notes made before that commit's time on its own history.

Paths and branch names are stored lower case with spaces, commas and ``%``
escaped, because tags are space separated words.

The store lives inside the repository's git folder (``.git/engram/``), so it
is never committed and every worktree of the repository shares it. Outside a
git repository it lives in ``.engram/`` in the project folder.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Iterable

from .mind import PIN, Hit, Mind, Note, _day

STORE_NAME = "memory.engram"

RULE_KINDS = ("rule", "convention", "preference")
KINDS = ("rule", "convention", "decision", "gotcha", "task", "fact", "session")
"""Kinds this layer knows. Any short word still works."""

KEEP_SESSIONS = 5
"""Session notes kept active per branch; older ones are marked done."""


# ------------------------------------------------------------------- git
def _git(cwd: str, *args: str, timeout: float = 5.0) -> str | None:
    """Run git and return its trimmed output, or None if it failed."""
    try:
        out = subprocess.run(("git", *args), cwd=cwd, capture_output=True, text=True,
                             timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


class Repo:
    """What CodeMemory needs to know about a project folder."""

    def __init__(self, folder: str) -> None:
        folder = os.path.abspath(folder or os.getcwd())
        self.folder = folder
        top = _git(folder, "rev-parse", "--show-toplevel")
        self.is_git = top is not None
        self.root = os.path.normpath(top) if top else folder
        common = _git(folder, "rev-parse", "--path-format=absolute", "--git-common-dir")
        if self.is_git and not common:  # git before 2.13
            common = _git(folder, "rev-parse", "--git-common-dir")
            if common and not os.path.isabs(common):
                common = os.path.join(folder, common)
        self.git_dir = os.path.normpath(common) if common else None
        self.name = os.path.basename(self.root) or self.root

    # --------------------------------------------------------- where
    def store_path(self) -> str:
        if self.git_dir:
            return os.path.join(self.git_dir, "engram", STORE_NAME)
        folder = os.path.join(self.root, ".engram")
        return os.path.join(folder, STORE_NAME)

    def rel(self, path: str) -> str:
        """A path relative to the repository root, with forward slashes."""
        p = path if os.path.isabs(path) else os.path.join(self.folder, path)
        p = os.path.normpath(p)
        try:
            r = os.path.relpath(p, self.root)
        except ValueError:  # another drive on Windows
            r = p
        return r.replace(os.sep, "/")

    # --------------------------------------------------------- state
    def branch(self) -> str:
        """The current branch, or the default branch on a detached HEAD."""
        if not self.is_git:
            return ""
        return _git(self.root, "symbolic-ref", "--quiet", "--short", "HEAD") \
            or self.default_branch()

    def head(self) -> str:
        return (_git(self.root, "rev-parse", "HEAD") or "")[:12] if self.is_git else ""

    def default_branch(self) -> str:
        if not self.is_git:
            return ""
        if getattr(self, "_default", None):
            return self._default
        b = _git(self.root, "symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD")
        if b and "/" in b:
            b = b.split("/", 1)[1]
        if not b:
            for name in ("main", "master", "trunk", "develop"):
                if self.ref(name):
                    b = name
                    break
        if not b:
            b = _git(self.root, "config", "init.defaultBranch") or "main"
        self._default = b
        return b

    def ref(self, branch: str) -> str | None:
        """The commit a branch points at, locally or on origin."""
        for name in (f"refs/heads/{branch}", f"refs/remotes/origin/{branch}"):
            sha = _git(self.root, "rev-parse", "--verify", "--quiet", name)
            if sha:
                return sha
        return None

    def base(self) -> str:
        """Where the current branch left the default branch."""
        if not self.is_git:
            return ""
        d = self.ref(self.default_branch())
        if not d:
            return ""
        return (_git(self.root, "merge-base", "HEAD", d) or "")[:12]

    def known(self, sha: str) -> bool:
        cache = self.__dict__.setdefault("_known", set())  # only yes is kept
        if sha in cache:
            return True
        ok = bool(sha) and _git(self.root, "cat-file", "-e", f"{sha}^{{commit}}") is not None
        if ok:
            cache.add(sha)
        return ok

    def is_ancestor(self, a: str, b: str) -> bool:
        if not (a and b):
            return False
        try:
            r = subprocess.run(("git", "merge-base", "--is-ancestor", a, b), cwd=self.root,
                               capture_output=True, timeout=5, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return False
        return r.returncode == 0

    def landed(self, base: str, tip: str, target: str) -> bool:
        """True if every file the branch changed is now in ``target`` exactly
        as the branch left it: how a squash merge or rebase looks."""
        if not (base and tip and target):
            return False
        files = _git(self.root, "diff", "--name-only", base, tip)
        if not files:
            return False
        return _git(self.root, "diff", "--quiet", tip, target, "--", *files.splitlines()) is not None

    def last_tip(self, branch: str) -> str:
        """Where a deleted branch last pointed, from HEAD's reflog: the commit
        HEAD was on when this clone last switched away from the branch."""
        out = _git(self.root, "log", "-g", "--format=%H %gs", "HEAD", timeout=10)
        if not out:
            return ""
        lines = out.splitlines()
        want = f"checkout: moving from {branch} to ".lower()
        for i, line in enumerate(lines):
            sha, _, subject = line.partition(" ")
            if subject.lower().startswith(want) and i + 1 < len(lines):
                return lines[i + 1].split(" ", 1)[0]
        return ""

    def commit_time(self, commit: str) -> float | None:
        out = _git(self.root, "show", "-s", "--format=%ct", commit)
        return float(out) if out and out.isdigit() else None

    def history_of(self, commit: str, limit: int = 200000) -> set[str]:
        """12-character ids of a commit and its ancestors."""
        out = _git(self.root, "rev-list", f"--max-count={limit}", commit, timeout=20)
        return {line[:12] for line in out.splitlines()} if out else set()


# ------------------------------------------------------------------ tags
def enc(value: str) -> str:
    """A tag value: tags are lower case words, so capitals are kept as ^x."""
    v = (value.strip().replace("%", "%25").replace("^", "%5e").replace(" ", "%20")
         .replace(",", "%2c").replace("\t", "%09").replace("#", "%23"))
    return "".join("^" + c.lower() if c.isupper() else c for c in v)


def dec(value: str) -> str:
    out, up = [], False
    for c in value:
        if c == "^":
            up = True
            continue
        out.append(c.upper() if up else c)
        up = False
    return ("".join(out).replace("%23", "#").replace("%09", "\t").replace("%2c", ",")
            .replace("%20", " ").replace("%5e", "^").replace("%25", "%"))


def tag_values(note_tags: Iterable[str] | str, prefix: str) -> list[str]:
    tags = note_tags.split() if isinstance(note_tags, str) else list(note_tags)
    return [dec(t[len(prefix) + 1:]) for t in tags if t.startswith(prefix + ":")]


def first(note_tags: str, prefix: str) -> str:
    v = tag_values(note_tags, prefix)
    return v[0] if v else ""


_PLAIN = re.compile(r"^(branch|file|commit|base|merged-from):")


@dataclass
class Shown:
    """A note as CodeMemory shows it."""

    hit: Hit
    branch: str
    files: list[str]

    def line(self, here: str = "", default: str = "") -> str:
        line = self.hit.line()
        extra = []
        if self.files:
            more = f" +{len(self.files) - 3}" if len(self.files) > 3 else ""
            extra.append("files: " + ", ".join(self.files[:3]) + more)
        if self.branch and self.branch.lower() != default:
            extra.append(f"branch {self.branch} only")
        return line + (f" ({'; '.join(extra)})" if extra else "")

    def as_dict(self) -> dict[str, Any]:
        d = self.hit.as_dict()
        d["tags"] = [t for t in d["tags"] if not _PLAIN.match(t)]
        d["files"] = self.files
        d["branch"] = self.branch
        return d


# ---------------------------------------------------------------- memory
class CodeMemory:
    """A repository's long-term memory. See the module docs."""

    def __init__(self, folder: str = ".", *, store: str | None = None,
                 half_life: float = 30.0, clock=None, embed=None) -> None:
        self.repo = Repo(folder)
        self.path = store or self.repo.store_path()
        if not self.repo.git_dir and not store:
            folder = os.path.dirname(self.path)
            os.makedirs(folder, exist_ok=True)
            ignore = os.path.join(folder, ".gitignore")
            if not os.path.exists(ignore):
                with open(ignore, "w") as f:
                    f.write("*\n")
        kw = {"clock": clock} if clock else {}
        self.mind = Mind(self.path, half_life=half_life, embed=embed, **kw)

    def close(self) -> None:
        self.mind.close()

    def __enter__(self) -> "CodeMemory":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.mind)

    # ------------------------------------------------------------ seeing
    def _visible(self, tags: str, branch: str, default: str) -> bool:
        b = first(tags, "branch").lower()
        return not b or b == default or b == branch or not self.repo.is_git

    def _shown(self, h: Hit) -> Shown:
        return Shown(h, first(h.note.tags, "branch"), tag_values(h.note.tags, "file"))

    def _all(self, *, status: str | None = None, everywhere: bool = False,
             as_of: Any = None) -> list[Shown]:
        """Every live note seen on this branch, strongest first."""
        hits = self.mind.recall(None, status=status, as_of=as_of, limit=10 ** 9,
                                reinforce=False)
        branch, default = self.repo.branch().lower(), self.repo.default_branch().lower()
        return [self._shown(h) for h in hits
                if everywhere or self._visible(h.note.tags, branch, default)]

    def _strengthen(self, ids: Iterable[int]) -> None:
        ids = list(ids)
        if not ids:
            return
        with self.mind._writing():
            now = self.mind.clock()
            for nid in ids:
                try:
                    self.mind._cx._reinforce(nid, now, 0.25)
                except Exception:  # forgotten meanwhile
                    pass

    # ----------------------------------------------------------- writing
    def remember(self, text: str, *, kind: str = "fact", files: Iterable[str] = (),
                 tags: Iterable[str] | str = (), subject: str = "", status: str = "",
                 scope: str = "branch", source: str = "claude-code",
                 pinned: bool = False) -> tuple[int, bool]:
        """Keep a note about this repository. Returns (id, new).

        ``scope`` "branch" ties the note to the current branch (on the default
        branch that means everywhere); "shared" makes it seen on every branch
        at once. The same text remembered again strengthens the old note and
        adds any new files to it. ``pinned`` pins the note (see :meth:`pin`).
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("a note needs text")
        kind = (kind or "fact").strip().lower()
        status = (status or ("open" if kind == "task" else "active")).strip().lower()
        if isinstance(tags, str):
            tags = tags.replace(",", " ").split()
        tags = [*tags, PIN] if pinned else list(tags)
        paths = sorted({self.repo.rel(f) for f in files if str(f).strip()})
        for old in self.mind.recall(text, kind=kind, limit=5, reinforce=False):
            if old.note.text.strip().lower() == text.lower() and self._visible(
                    old.note.tags, self.repo.branch().lower(),
                    self.repo.default_branch().lower()):
                have = set(old.note.tags.split())
                add = {f"file:{enc(p)}" for p in paths} | {t.lower() for t in tags}
                if add - have:
                    self.mind.update(old.id, tags=sorted(have | add))
                self._strengthen([old.id])
                return old.id, False
        branch = self.repo.default_branch() if scope == "shared" else self.repo.branch()
        meta = [f"file:{enc(p)}" for p in paths]
        if self.repo.is_git:
            meta.append(f"branch:{enc(branch)}")
            head, base = self.repo.head(), self.repo.base()
            if head:
                meta.append(f"commit:{head}")
            if base and scope != "shared":
                meta.append(f"base:{base}")
        nid = self.mind.remember(text, kind=kind, subject=subject, status=status,
                                 tags=[*meta, *tags], source=source)
        return nid, True

    def update(self, nid: int, *, files: Iterable[str] | None = None,
               tags: Iterable[str] | str | None = None, **changes: Any) -> None:
        """Change a note. ``files`` and ``tags`` replace the old ones when given;
        new tags keep a pin (only :meth:`unpin` takes it off)."""
        changes = {k: v for k, v in changes.items() if v not in (None, "")}
        if files is not None or tags is not None:
            old = self.mind.get(nid).note.tags.split()
            keep = [t for t in old if _PLAIN.match(t) and not t.startswith("file:")]
            if files is None:
                keep += [t for t in old if t.startswith("file:")]
            else:
                keep += [f"file:{enc(self.repo.rel(f))}" for f in files if str(f).strip()]
            if tags is None:
                keep += [t for t in old if not _PLAIN.match(t)]
            else:
                keep += list(tags.replace(",", " ").split() if isinstance(tags, str) else tags)
                if PIN in old and PIN not in keep:
                    keep.append(PIN)
            changes["tags"] = keep
        if not changes:
            raise ValueError("give at least one field to change")
        self.mind.update(nid, **changes)

    # ----------------------------------------------------------- reading
    def recall(self, query: str | None = None, *, kind: str | None = None,
               files: Iterable[str] = (), status: str | None = None,
               tags: Iterable[str] | str = (), everywhere: bool = False,
               limit: int = 8) -> list[Shown]:
        """Notes that fit, seen from this branch (or every branch)."""
        paths = {self.repo.rel(f).lower() for f in files if str(f).strip()}
        want = {t.lower() for t in (tags.replace(",", " ").split()
                                    if isinstance(tags, str) else tags)}
        hits = self.mind.recall(query or None, kind=kind or None, status=status or None,
                                limit=max(limit * 8, 200), reinforce=False)
        branch, default = self.repo.branch().lower(), self.repo.default_branch().lower()
        out = []
        for h in hits:
            have = set(h.note.tags.split())
            if not everywhere and not self._visible(h.note.tags, branch, default):
                continue
            if want - have:
                continue
            if paths and not paths & {f.lower() for f in tag_values(have, "file")}:
                continue
            out.append(self._shown(h))
            if len(out) >= limit:
                break
        self._strengthen(s.hit.id for s in out)
        return out

    def for_file(self, path: str, *, limit: int = 3) -> list[Shown]:
        """The notes that matter before editing a file: linked to it, or
        naming it. Session logs are left out."""
        rel = self.repo.rel(path)
        low = rel.lower()
        name = os.path.basename(rel).lower()
        found: dict[int, Shown] = {}
        for s in self._all():
            n = s.hit.note
            if n.kind == "session" or n.status == "done":
                continue
            if low in (f.lower() for f in s.files) or (len(name) > 4 and name in n.text.lower()):
                found[s.hit.id] = s
        order = {"gotcha": 0, "rule": 1, "convention": 1, "decision": 2, "task": 3}
        best = sorted(found.values(),
                      key=lambda s: (order.get(s.hit.note.kind, 4), -s.hit.strength))[:limit]
        self._strengthen(s.hit.id for s in best)
        return best

    def known_at(self, commit: str, query: str | None = None, *, limit: int = 10) -> \
            tuple[str, list[Shown]]:
        """What the memory held at a commit: notes as they were at the
        commit's time, made on that commit's own history. Returns the
        commit's date and the notes."""
        if not self.repo.is_git:
            raise ValueError("not a git repository")
        t = self.repo.commit_time(commit)
        if t is None:
            raise ValueError(f"no commit {commit!r} in this repository")
        mine = self.repo.history_of(commit)
        default = self.repo.default_branch().lower()
        hits = self.mind.recall(query or None, as_of=t, limit=max(limit * 8, 200))
        out = []
        for h in hits:
            c = first(h.note.tags, "commit")
            if c and c not in mine and (self.repo.known(c)
                                        or first(h.note.tags, "branch").lower() != default):
                continue
            out.append(self._shown(h))
            if len(out) >= limit:
                break
        return _day(t), out

    def pin(self, nid: int) -> Note:
        """Pin a note: it keeps its strength, is never forgotten for fading,
        and the briefing lists it after the rules, on every branch it is seen
        on. For a rare trap that costs a lot, like a deploy gotcha."""
        return self.mind.pin(nid)

    def unpin(self, nid: int) -> Note:
        """Unpin a note: its strength starts fading again from where it is now."""
        return self.mind.unpin(nid)

    def history(self, nid: int) -> list[dict[str, Any]]:
        return self.mind.history(nid)

    def forget(self, nid: int):
        return self.mind.forget(nid)

    # ---------------------------------------------------------- briefing
    def briefing(self, *, budget: int = 3000) -> str:
        """What a session in this repository should know first."""
        notes = [s for s in self._all() if s.hit.note.status != "done"]
        branch, default = self.repo.branch(), self.repo.default_branch()
        where = f" on branch {branch}" if branch else ""
        if not notes:
            return (f"Engram memory for {self.repo.name}{where}: no notes yet. Notes saved "
                    "with the engram remember tool are kept for later sessions.")
        kind = lambda s: s.hit.note.kind  # noqa: E731
        rules = [s for s in notes if kind(s) in RULE_KINDS]
        pins = [s for s in notes if s.hit.note.pinned and kind(s) not in RULE_KINDS]
        taken = {id(s) for s in rules + pins}
        tasks = [s for s in notes if id(s) not in taken and (kind(s) == "task"
                                                             or s.hit.note.status == "open")]
        taken |= {id(s) for s in tasks}
        decisions = [s for s in notes if kind(s) == "decision" and id(s) not in taken]
        gotchas = [s for s in notes if kind(s) == "gotcha" and id(s) not in taken]
        sessions = [s for s in notes if kind(s) == "session"]
        here = [s for s in sessions if s.branch.lower() == branch.lower()] or sessions
        taken |= {id(s) for s in decisions + gotchas + sessions}
        rest = [s for s in notes if id(s) not in taken]
        recent = lambda s: -s.hit.changed  # noqa: E731
        strong = lambda s: -s.hit.strength  # noqa: E731
        sections = [
            ("Rules and conventions", sorted(rules, key=strong)),
            ("Pinned", sorted(pins, key=strong)),
            ("Open tasks", sorted(tasks, key=recent)),
            ("Recent decisions", sorted(decisions, key=recent)),
            ("Gotchas", sorted(gotchas, key=strong)),
            ("Last sessions", sorted(here, key=recent)[:2]),
            ("Other notes", sorted(rest, key=strong)),
        ]
        head = (f"Engram memory for {self.repo.name}{where}: {len(notes)} notes. "
                "Notes marked with a branch are seen only on that branch.")
        lines, size, left = [head], len(head), 0
        for title, items in sections:
            if not items:
                continue
            block, room = [f"\n{title}:"], budget - size - len(title) - 3
            for n, s in enumerate(items):
                if room < 40:
                    left += len(items) - n
                    break
                line = s.line(branch.lower(), default.lower())
                if len(line) > 400:
                    line = line[:397] + "..."
                if len(line) + 1 > room:
                    left += 1
                    continue
                block.append(line)
                room -= len(line) + 1
            if len(block) > 1:
                lines.extend(block)
                size = budget - room
        if left:
            lines.append(f"\n({left} more not shown; the engram recall tool finds them.)")
        return "\n".join(lines)

    # ------------------------------------------------------- housekeeping
    def sync_branches(self) -> dict[str, list[str]]:
        """Move notes of merged branches to the default branch, and mark the
        notes of branches deleted without merging as outdated.

        A branch counts as merged when its tip (or, once deleted, the last
        commit a note saw) is part of the default branch, or when every file
        it changed is in the default branch exactly as the branch left it (a
        squash merge). A branch with no commits of its own is never merged.
        Returns {"merged": [...], "abandoned": [...]}.
        """
        done: dict[str, list[str]] = {"merged": [], "abandoned": []}
        if not self.repo.is_git:
            return done
        default = self.repo.default_branch()
        dl = default.lower()
        targets = [r for r in {self.repo.ref(default),
                               _git(self.repo.root, "rev-parse", "--verify", "--quiet",
                                    f"refs/remotes/origin/{default}")} if r]
        if not targets:
            return done
        by_branch: dict[str, list[Hit]] = {}
        for h in self.mind.recall(None, limit=10 ** 9, reinforce=False):
            b = first(h.note.tags, "branch").lower()
            if b and b != dl:
                by_branch.setdefault(b, []).append(h)
        names = {}
        out = _git(self.repo.root, "for-each-ref", "--format=%(refname:short)",
                   "refs/heads", "refs/remotes/origin")
        for name in (out or "").splitlines():
            short = name[len("origin/"):] if name.startswith("origin/") else name
            names.setdefault(short.lower(), short)
        for b, hits in by_branch.items():
            real = names.get(b)
            tip = self.repo.ref(real) if real else None
            seen = sorted(hits, key=lambda h: h.changed)
            last = tip or self.repo.last_tip(first(seen[-1].note.tags, "branch")) or next(
                (first(h.note.tags, "commit") for h in reversed(seen)
                 if first(h.note.tags, "commit")), "")
            bases = {first(h.note.tags, "base") for h in hits} - {""}
            if not last or not self.repo.known(last):
                continue  # this clone cannot tell
            own = last[:12] not in bases  # the branch made commits of its own
            if not own:
                if tip is None:
                    self._mark(hits, abandoned=True)
                    done["abandoned"].append(b)
                continue
            base = next(iter(bases), "")
            merged = any(self.repo.is_ancestor(last, t) for t in targets) or (
                tip is None and any(self.repo.landed(base, last, t) for t in targets))
            if merged:
                self._mark(hits, merged=b, to=default)
                done["merged"].append(b)
            elif tip is None:
                self._mark(hits, abandoned=True)
                done["abandoned"].append(b)
        return done

    def _mark(self, hits: list[Hit], *, merged: str = "", to: str = "",
              abandoned: bool = False) -> None:
        for h in hits:
            tags = [t for t in h.note.tags.split() if not t.startswith("branch:")]
            if merged:
                self.mind.update(h.id, tags=[*tags, f"branch:{enc(to)}",
                                             f"merged-from:{enc(merged)}"])
            elif abandoned and h.note.status != "outdated":
                self.mind.update(h.id, status="outdated",
                                 tags=[*h.note.tags.split(), "abandoned"])

    def tidy(self, *, forget_below: float = 0.0) -> dict[str, int]:
        """Keep the newest session notes of each branch active and mark older
        ones done; with ``forget_below``, forget notes that faded below it."""
        per: dict[str, list[Hit]] = {}
        for h in self.mind.recall(None, kind="session", status="active", limit=10 ** 9,
                                  reinforce=False):
            per.setdefault(first(h.note.tags, "branch"), []).append(h)
        retired = 0
        for hits in per.values():
            for h in sorted(hits, key=lambda h: -h.changed)[KEEP_SESSIONS:]:
                self.mind.update(h.id, status="done")
                retired += 1
        faded = len(self.mind.fade(forget_below)) if forget_below > 0 else 0
        return {"sessions_retired": retired, "forgotten": faded}

    def session_note(self, session_id: str, files: list[str], summary: str,
                     nid: int | None = None) -> int | None:
        """Write or refresh the one note that logs a session."""
        rel = []
        for f in files:
            r = self.repo.rel(f)
            if r not in rel and not r.startswith("../"):
                rel.append(r)
        if not rel and not summary:
            return nid
        branch = self.repo.branch()
        names = ", ".join(rel[:6]) + (f" and {len(rel) - 6} more" if len(rel) > 6 else "")
        text = f"Session {time.strftime('%Y-%m-%d')}"
        text += f" on {branch}" if branch else ""
        text += f": edited {names}." if rel else "."
        if summary:
            text += " It ended with: " + summary
        tags = [f"file:{enc(p)}" for p in rel[:12]] + [f"session:{enc(session_id[:40])}"]
        if self.repo.is_git:
            tags.append(f"branch:{enc(branch)}")
            if self.repo.head():
                tags.append(f"commit:{self.repo.head()}")
            if self.repo.base():
                tags.append(f"base:{self.repo.base()}")
        if nid is not None:
            try:
                self.mind.update(nid, text=text, tags=tags)
                return nid
            except Exception:  # forgotten meanwhile: write a new one
                pass
        return self.mind.remember(text, kind="session", tags=tags, source="engram-hooks")


_FENCE = re.compile(r"```.*?```", re.S)


def summarize(message: str, limit: int = 280) -> str:
    """The first sentences of a message, without code blocks or markup."""
    text = _FENCE.sub(" ", message or "")
    text = re.sub(r"[`*#>|_]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    stop = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return (cut[:stop + 1] if stop > limit // 3 else cut.rstrip() + "...")
