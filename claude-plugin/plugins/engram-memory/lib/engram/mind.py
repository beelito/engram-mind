"""A long-term memory for AI sessions, built on a Cortex.

Each memory is a small :class:`Note`: the text, what kind of memory it is,
what it is about, and whether it still holds. The cortex keeps the notes, so
a note gets everything engram does: a saved file that opens in under a
millisecond, versions (what was true when), strength that grows with use and
fades with time, links between notes, and branches that merge back.

A session starts with :meth:`Mind.briefing` (the rules, the open work and the
strongest facts, inside a size budget), finds more with :meth:`Mind.recall`,
and writes with :meth:`Mind.remember`, :meth:`Mind.update` and
:meth:`Mind.forget`.

Several sessions can share one file. Each operation first reopens the file if
another process has written to it, and every write holds a lock on
``<file>.lock`` while it saves.
"""
from __future__ import annotations

import bisect
import contextlib
import datetime as _dt
import heapq
import itertools
import math
import os
import re
import sys
import threading
import time
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Sequence

from ._types import CannotRecall, EngramError, EngramRef, Forgotten
from ._words import _WORD as _WORDRE, STOP as _STOP, _fold, Words as _Words, note_terms, words  # noqa: F401
from .cortex import Cortex
from .meaning import BATCH as _EMBED_BATCH, Vectors as _Vectors, embed_many as _embed_many, \
    embed_query as _embed_query, fingerprint as _fingerprint, name_of as _name_of
from . import meaning as _meaning_mod
from . import _kernels

from .query import one_of

try:  # file locks, where the system has them
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None


def _lock(f) -> None:
    if fcntl:
        fcntl.flock(f, fcntl.LOCK_EX)
    elif msvcrt:  # pragma: no cover - Windows
        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)  # tries for 10 s
                return
            except OSError:
                continue


def _unlock(f) -> None:
    if fcntl:
        fcntl.flock(f, fcntl.LOCK_UN)
    elif msvcrt:  # pragma: no cover - Windows
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

KINDS = ("fact", "preference", "rule", "decision", "task", "person", "event", "idea")
"""Suggested kinds. Any short word works."""

HIDDEN = ("outdated",)
"""Statuses left out of recall and the briefing unless asked for."""

PIN = "pinned"
"""The tag that pins a note (see :meth:`Mind.pin`)."""

DAY = 86400.0
COMPACT_AT = 1 << 20  # rewrite the file once appended saves pass this and the rest of the file
RERANK_GAP = 0.25  # see Mind's rerank_gap
FOLD_SHARE = 0.1  # at close or a batch's end: also rewrite it once they pass this share of the rest, so the next open reads one snapshot instead of replaying many saves


@dataclass(frozen=True)
class Note:
    """One memory. The cortex stores the shape once and these values per note."""

    text: str
    kind: str = "fact"
    subject: str = ""  # what it is about: a project, a person, a topic
    status: str = "active"  # active, open, done, outdated
    tags: str = ""  # space separated
    source: str = ""  # who or what it came from

    def tag_set(self) -> set[str]:
        return set(self.tags.split())

    @property
    def pinned(self) -> bool:
        """Whether the note is pinned: it carries the tag "pinned"."""
        return PIN in self.tags.split()


@dataclass(frozen=True)
class _Mark:
    """A time the memory keeps for itself, such as when the last session began."""

    name: str
    at: float


@dataclass(frozen=True)
class Changes:
    """What changed in the memory since a time (see :meth:`Mind.changes`)."""

    since: float
    added: list["Hit"]
    changed: list["Hit"]  # text or fields changed; ``before`` holds the old version
    done: list["Hit"]
    outdated: list["Hit"]
    before: dict[int, "Note"]  # each changed, done or outdated note as it was then
    forgotten: list["Hit"] = field(default_factory=list)  # for a branch: notes it forgot

    def _groups(self) -> tuple:
        return (("new", self.added), ("changed", self.changed), ("done", self.done),
                ("outdated", self.outdated), ("forgotten", self.forgotten))

    def __bool__(self) -> bool:
        return any(hits for _, hits in self._groups())

    def counts(self) -> str:
        parts = [f"{len(v)} {k}" for k, v in self._groups() if v]
        return ", ".join(parts) if parts else "nothing changed"

    def lines(self) -> list[str]:
        """One line per note, newest change first in each group."""
        out = []
        for label, hits in self._groups():
            for h in hits:
                line = h.line().replace("- [", f"- {label} [", 1)
                old = self.before.get(h.id)
                if label == "changed" and old is not None and old.text != h.note.text:
                    was = old.text if len(old.text) <= 80 else old.text[:77] + "..."
                    line += f" (was: {was})"
                out.append(line)
        return out


@dataclass(frozen=True)
class Sleep:
    """What a sleep pass did, or would do (see :meth:`Mind.sleep`)."""

    applied: bool
    folded: int  # repeats folded into the notes they repeat
    faded: list["Hit"]  # faint notes forgotten
    recurring: list[tuple["Hit", int]]  # notes said again and again, and how often, not yet rules

    def summary(self) -> str:
        verb = ("folded", "forgot") if self.applied else ("would fold", "would forget")
        parts = [f"{verb[0]} {self.folded} repeat{'s' if self.folded != 1 else ''}",
                 f"{verb[1]} {len(self.faded)} faint note{'s' if len(self.faded) != 1 else ''}"]
        if self.recurring:
            parts.append(f"found {len(self.recurring)} note{'s' if len(self.recurring) != 1 else ''}"
                         " said often enough to be rules")
        return "Sleep pass: " + ", ".join(parts) + "."


@dataclass(frozen=True)
class Hit:
    """A note as recall returns it."""

    id: int
    note: Note
    score: float  # 0..1, how well it fits the query and how strong it is
    strength: float
    created: float  # first remembered at, seconds
    changed: float  # last changed at, seconds
    versions: int
    via: int | None = None  # the note it was linked from, when only a link brought it up

    def as_dict(self) -> dict[str, Any]:
        n = self.note
        out = {
            "id": self.id, "text": n.text, "kind": n.kind, "subject": n.subject,
            "status": n.status, "tags": n.tags.split(), "source": n.source,
            "score": round(self.score, 3), "strength": round(self.strength, 3),
            "created": _iso(self.created), "changed": _iso(self.changed),
            "versions": self.versions, "pinned": n.pinned,
        }
        if self.via is not None:
            out["via"] = self.via
        return out

    def line(self) -> str:
        n = self.note
        bits = [f"#{self.id}", n.kind]
        if n.subject:
            bits.append(n.subject)
        if n.status != "active":
            bits.append(n.status)
        if n.pinned:
            bits.append(PIN)
        bits.append(_day(self.changed))
        if self.via is not None:
            bits.append(f"linked to #{self.via}")
        return f"- [{' · '.join(bits)}] {n.text}"


def _iso(t: float) -> str:
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).isoformat(timespec="seconds")


def _day(t: float) -> str:
    return _dt.datetime.fromtimestamp(t).strftime("%b %d").replace(" 0", " ")


def parse_time(value: Any) -> float:
    """Seconds since the epoch from a number, a datetime, a date or an ISO string."""
    if isinstance(value, bool):
        raise TypeError("a time, not a bool")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, _dt.datetime):
        return value.timestamp()
    if isinstance(value, _dt.date):
        return _dt.datetime.combine(value, _dt.time.max).timestamp()
    if isinstance(value, str):
        s = value.strip().replace("Z", "+00:00")
        if len(s) == 10:  # a day: its end, so "as of Dec 3" includes Dec 3
            return _dt.datetime.combine(_dt.date.fromisoformat(s), _dt.time.max).timestamp()
        return _dt.datetime.fromisoformat(s).timestamp()
    raise TypeError(f"cannot read a time from {value!r}")


def _start_of(value: Any) -> float:
    """Like :func:`parse_time`, but a bare day means its start, so "since
    Dec 3" includes Dec 3."""
    if isinstance(value, _dt.date) and not isinstance(value, _dt.datetime):
        return _dt.datetime.combine(value, _dt.time.min).timestamp()
    if isinstance(value, str) and len(value.strip()) == 10:
        return _dt.datetime.combine(_dt.date.fromisoformat(value.strip()), _dt.time.min).timestamp()
    return parse_time(value)


# ------------------------------------------------------------------ mind
class _Span:
    """The notes first written in a span of time: a slice of every note in
    the order written. Made into a set, or a numpy mask, only when used."""

    __slots__ = ("_mind", "_order", "_lo", "_hi", "_set")

    def __init__(self, mind: "Mind", order: list[int], lo: int, hi: int) -> None:
        self._mind, self._order, self._lo, self._hi = mind, order, lo, max(lo, hi)
        self._set: set[int] | None = None

    def __len__(self) -> int:
        return self._hi - self._lo

    def set(self) -> set[int]:
        if self._set is None:
            got = self._order[self._lo:self._hi]
            self._set = set(got.tolist() if hasattr(got, "tolist") else got)
        return self._set

    def mask(self, size: int):
        np = _meaning_mod._np
        got = self._mind._written_np()[self._lo:self._hi]
        out = np.zeros(size, dtype=bool)
        out[got[got < size]] = True
        return out


class _Ids:
    """A set of note ids held as a numpy mask by id: what a search reads
    from a set (its size, whether it holds an id, its ids in order), without
    a Python object for each id."""

    __slots__ = ("mask", "_n", "_list")

    def __init__(self, mask) -> None:
        self.mask = mask
        self._n: int | None = None
        self._list: list[int] | None = None

    def __len__(self) -> int:
        if self._n is None:
            self._n = int(self.mask.sum())
        return self._n

    def __bool__(self) -> bool:
        return len(self) > 0

    def __contains__(self, nid: object) -> bool:
        return type(nid) is int and 0 <= nid < len(self.mask) and bool(self.mask[nid])

    def __iter__(self):
        if self._list is None:
            self._list = _meaning_mod._np.flatnonzero(self.mask).tolist()
        return iter(self._list)


class _Background:
    """Vectors made on a thread of their own for notes as they are written.
    The thread only calls the embed function and keeps what it gives, by note
    id with the text's fingerprint; the vectors are put in place by the next
    catch-up (_meaning), which takes the ones still matching their note's text
    and waits for any being made. A failing embed function is left to that
    catch-up, which calls it again and reports the error."""

    IDLE = 30.0  # seconds with nothing to do before the thread ends

    def __init__(self, embed: Callable) -> None:
        self.embed = embed
        self.cv = threading.Condition()
        self.todo: list[tuple[int, str]] = []
        self.done: dict[int, tuple[int, Sequence[float]]] = {}
        self.busy = False
        self.thread: threading.Thread | None = None

    def add(self, nid: int, text: str) -> None:
        with self.cv:
            self.todo.append((nid, text))
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="engram-embed", daemon=True)
                self.thread.start()
            self.cv.notify()

    def _run(self) -> None:
        while True:
            with self.cv:
                if not self.todo and not self.cv.wait_for(lambda: self.todo, timeout=self.IDLE):
                    self.thread = None
                    return
                part, self.todo = self.todo[:_EMBED_BATCH], self.todo[_EMBED_BATCH:]
                self.busy = True
            try:
                vecs = list(_embed_many(self.embed, [t for _, t in part]))
            except Exception:  # noqa: BLE001 - the catch-up embeds these itself
                vecs = None
            with self.cv:
                self.busy = False
                if vecs is not None and len(vecs) == len(part):
                    for (nid, text), v in zip(part, vecs):
                        self.done[nid] = (_fingerprint(text), v)
                self.cv.notify_all()

    def wait(self) -> None:
        """Until every note handed over has been embedded (or failed)."""
        with self.cv:
            self.cv.wait_for(lambda: not self.todo and not self.busy)

    def pending(self) -> bool:
        with self.cv:
            return bool(self.todo or self.busy or self.done)

    def take(self, nid: int, text: str) -> Sequence[float] | None:
        with self.cv:
            got = self.done.pop(nid, None)
        return got[1] if got is not None and got[0] == _fingerprint(text) else None


class Mind:
    """Long-term memory for AI sessions.

    Args:
        path: the file to keep the memory in. It is created on the first
            write. With no path the memory lives only in this process.
        half_life: days for an untouched note's strength to halve. Recalling
            or updating a note strengthens it.
        embed: optional function from text to a list of floats. With it,
            recall also ranks by meaning (cosine similarity), not only by the
            words a note shares with the query. :mod:`engram.meaning` has
            ready-made ones (``embedder("fastembed")``). Each note is embedded
            once; the vectors are kept beside the file (``.vectors``) and a
            note is embedded again only when its text changes.
        meaning_weight: with ``embed``, the share of a note's relevance
            that comes from meaning, 0..1; the rest comes from shared words.
        rerank: optional; a function ``(query, texts) -> scores`` that reads
            the query with each text (a cross-encoder). With a query, recall
            asks it to reorder its best ``rerank_top`` notes. :mod:`engram.meaning`
            has a ready-made one (``reranker("fastembed")``). Slower than
            ``embed`` (seconds on a CPU), and much better at picking the
            message that answers the question.
        rerank_top: how many of the best notes the reranker reads.
        embed_in_background: with ``embed``, a new note's vector is made on a
            thread of its own right after it is written, so the write returns
            at once and the next recall finds the vector ready (the embed
            function is then called from that thread too). False makes them
            at the next recall, as before.
        rerank_gap: the reranker is asked only when the best notes are close:
            when the best note's score leads the third best's by this much or
            more, recall keeps its own order and skips the reranker (and its
            second or so). None asks it every time. The default was tuned on
            half of LongMemEval-S and checked on the other half: it skipped
            the reranker on 39% of questions there, with no loss.
        place: where the memory is being used (a project or repository's
            name). With ``embed`` and a large memory, each place learns which
            topics it uses most, and they are read from disk ahead of time
            when the memory opens there. See :meth:`focus`.
        clock: a function returning the time in seconds (for tests).
    """

    def __init__(self, path: str | os.PathLike | None = None, *, half_life: float = 30.0,
                 embed: Callable[[str], Sequence[float]] | None = None,
                 meaning_weight: float = 0.5,
                 rerank: Callable[[str, list[str]], Sequence[float]] | None = None,
                 rerank_top: int = 30, rerank_gap: float | None = RERANK_GAP,
                 embed_in_background: bool = True, place: str | None = None,
                 clock: Callable[[], float] = time.time, _cortex: Cortex | None = None) -> None:
        self.path = None if path is None else os.fspath(path)
        self.place = place
        self.half_life = half_life
        self.embed = embed
        if not 0.0 <= meaning_weight <= 1.0:
            raise ValueError("meaning_weight is a share, 0..1")
        self.meaning_weight = meaning_weight
        self.rerank = rerank
        if rerank_top < 1:
            raise ValueError("rerank_top is at least 1")
        self.rerank_top = rerank_top
        self.rerank_gap = rerank_gap
        self.embed_in_background = embed_in_background
        self._bg: _Background | None = None  # vectors being made for notes just written
        self.clock = clock
        self._seen: tuple[int, int, int] | None = None
        self._index: _Words | None = None
        self._itoken: str | None = None  # the memory the word index belongs to
        self._stale = True  # the word index may lag the notes: patch it before use
        self._idlist: list[int] | None = None  # every note's id, until the next write
        self._live: tuple[list[int], set[int]] | None = None
        self._lmask: tuple | None = None  # (the live set, it as a numpy mask by id), for the word index
        self._when_np: tuple | None = None  # _written's ids as a numpy array
        self._when: tuple | None = None  # (ids, times, ids) sorted by when written
        self._then: tuple | None = None  # what each note said when, until the next write
        self._texts: dict[str, int] | None = None  # each text, normalized, to the note that holds it
        self._batching = False  # inside batch(): one lock and one save for the whole block
        self._mvec: _Vectors | None = None  # meaning vectors, with embed
        self._mcx: Cortex | None = None  # the store whose change log the vectors follow
        self._membedded = 0  # notes embedded by the last catch-up
        self._ep: _Episode | None = None  # inside episode(): the notes used lately
        self._forked: float | None = None  # for a branch: when it was made
        self._pinned: set[int] | None = None  # ids of pinned notes, found on first use
        self._cx = _cortex
        if self._cx is None:
            self._load()
        self._cx._frozen = self._pins  # pinned notes keep their strength

    # -------------------------------------------------------- file handling
    def _settings(self) -> dict[str, Any]:
        return {"half_life": self.half_life * DAY, "clock": self.clock, "learning_rate": 0.5}

    def _stat(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self.path)
        except (FileNotFoundError, TypeError):
            return None
        return (st.st_size, st.st_mtime_ns, st.st_ino)

    def _load(self) -> None:
        if self._cx is not None:
            self._cx.close()
        before = self._stat()
        if before is not None:
            self._cx = Cortex.open(self.path, **self._settings())
        else:
            self._cx = Cortex(**self._settings())
        # If another process wrote while we read, keep the older stamp so the
        # next operation reads the file again.
        self._seen = before if self._stat() != before else self._stat()
        self._stale = True
        self._idlist = self._live = self._then = self._texts = None
        self._pinned = None
        self._cx._frozen = self._pins

    def _fresh(self) -> None:
        """Reopen the file if another process wrote to it."""
        if self.path and self._stat() != self._seen:
            self._load()

    @contextlib.contextmanager
    def _writing(self) -> Iterator[None]:
        if not self.path or self._batching:  # a batch holds the lock and saves once at its end
            yield
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path + ".lock", "a+") as lock:
            _lock(lock)
            try:
                self._fresh()
                yield
                self._save()
            finally:
                _unlock(lock)

    def _save(self, compact: bool = False, since: int | None = None, fold: bool = False) -> None:
        """Append what changed; rewrite the file whole once the appended part
        outgrows what it was when opened or last rewritten (forgotten notes
        and old saves are then dropped from it). After a big import (big) the
        file is rewritten once the appended part is half that, so the fold
        happens inside the import, where a wait is expected, and not in the
        first ordinary write after it. since is where the file ended when the
        batch began; a batch that added more than COMPACT_AT is big. With
        fold (at a batch's end, and at close) the file is rewritten once the
        appended part passes FOLD_SHARE of the rest: opening a file replays
        every appended save, which at a million notes took longer than reading
        the rest of it."""
        self._cx.save(self.path, compact=compact)
        disk = self._cx._disk
        if not compact and disk is not None and disk.ident is not None:
            if self._grown(since, fold):
                self._cx.save(self.path, compact=True)
        self._seen = self._stat()

    def _grown(self, since: int | None = None, fold: bool = False) -> bool:
        """Whether the saves appended to the file call for rewriting it whole."""
        disk = self._cx._disk if self._cx is not None else None
        if disk is None or disk.ident is None:
            return False
        grown = disk.end - disk.base
        if grown <= COMPACT_AT:
            return False
        big = since is not None and 0 < since and disk.end - since > COMPACT_AT
        return grown * (2 if big else 1) > disk.base or (fold and grown > FOLD_SHARE * disk.base)

    @contextlib.contextmanager
    def batch(self) -> Iterator["Mind"]:
        """Many writes as one: the file is locked once, saved once when the
        block ends, and the word index is brought up to date and saved then
        too. Use it for imports::

            with mind.batch():
                for line in lines:
                    mind.remember(line, source="notes.md")

        If the block raises, what was written before the error is still saved.
        """
        if self._batching:
            yield self
            return
        if not self.path:
            self._batching = True
            try:
                yield self
            finally:
                self._batching = False
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path + ".lock", "a+") as lock:
            _lock(lock)
            try:
                self._fresh()
                disk = self._cx._disk
                start = disk.end if disk is not None else 0
                self._batching = True
                try:
                    yield self
                finally:
                    self._batching = False
                    self._save(since=start, fold=True)
                    idx = self._words() if self._ids() else None
                    # the index is written whole, so a big memory imported in
                    # many batches saves it once its changes are a fair share
                    # of it (close() saves the rest; a crash costs a catch-up)
                    if idx is not None and idx.changes and (
                            idx.changes * 8 >= len(idx.lens) or len(idx.lens) < WORDS_SAVE_ALWAYS):
                        self._save_words()
            finally:
                _unlock(lock)

    def remember_many(self, notes: Iterable[str | dict[str, Any]]) -> list[int]:
        """Remember many notes in one :meth:`batch`. Each is a text or a dict
        of :meth:`remember`'s arguments. Returns their ids in order."""
        with self.batch():
            return [self.remember(n) if isinstance(n, str) else self.remember(**n) for n in notes]

    def compact(self) -> tuple[int, int]:
        """Rewrite the file without forgotten notes and with every save folded
        into one, so it is as small as it can be. Worth calling after forgetting
        many notes (it also happens by itself once appended saves outgrow the
        rest of the file). Returns the file's size before and after, in bytes."""
        if not self.path:
            return (0, 0)
        before = self._stat()[0] if self._stat() else 0
        if self._batching:
            self._save(compact=True)
        else:
            with open(self.path + ".lock", "a+") as lock:
                _lock(lock)
                try:
                    self._fresh()
                    self._save(compact=True)
                finally:
                    _unlock(lock)
        return before, os.path.getsize(self.path)

    def close(self) -> None:
        if self.path and not self._batching and self._grown(fold=True):
            try:  # fold the appended saves, so the next open is quick
                with open(self.path + ".lock", "a+") as lock:
                    _lock(lock)
                    try:
                        self._fresh()
                        if self._grown(fold=True):
                            self._save(compact=True)
                    finally:
                        _unlock(lock)
            except OSError:  # a read-only folder: the next open replays them
                pass
        if self._index is not None and self._index.changes:
            self._save_words()
        bg = self._bg
        if bg is not None and self.embed is not None and self.path and bg.pending():
            try:  # keep the vectors already made in the background
                self._meaning(finish=False)
            except Exception:  # noqa: BLE001 - the next recall makes them again
                pass
        self._bg = None
        if self._mvec is not None and (self._mvec.changes or self._mvec.heat_changed):
            self._save_vectors()
        if self._cx is not None:
            self._cx.close()

    def _save_words(self) -> None:
        """Keep the word index next to the file, so the next open reads it."""
        if self.path and self._index is not None and self._itoken == self._cx._token:
            try:
                self._index.save(self.path + ".words", self._itoken)
            except OSError:  # a read-only folder: the next open rebuilds it
                pass

    def _save_vectors(self) -> None:
        """Keep the meaning vectors next to the file, so they are made once."""
        if self.path and self._mvec is not None and self._mvec.token == self._cx._token:
            try:
                self._mvec.save(self.path + ".vectors")
            except OSError:  # a read-only folder: they are made again next time
                pass

    def _meaning(self, progress: Callable[[int, int], Any] | None = None,
                 finish: bool = True) -> _Vectors:
        """The meaning vectors, read from beside the file and brought up to
        date: new and changed notes are embedded, forgotten ones dropped.
        With ``finish`` false (at close) only the vectors already made in the
        background are put in place; nothing waits and nothing is embedded,
        so the next catch-up does the rest.

        After the first catch-up only the notes written since are looked at:
        the store keeps a list of the records each write touched."""
        cx = self._cx
        token, model = cx._token, _name_of(self.embed)
        vec = self._mvec
        full = self._mcx is not cx or cx._changed is None
        if vec is None or vec.token != token or vec.model != model:
            got = _Vectors.load(self.path + ".vectors", model, token) if self.path else None
            vec = self._mvec = got or _Vectors(model, token)
            full = True
            if got is not None and self.place:  # read this place's usual topics ahead
                vec.warm_up(self.place, self.clock(), HEAT_HALF_LIFE)
        if full:
            cx._changed, self._mcx = [], cx
            todo = self._meaning_all(vec)
        else:
            log, cx._changed = cx._changed, []
            todo = []
            for nid in sorted(set(log)):
                if self._is_note(nid):
                    text = self._val(nid).text
                    if not vec.has(nid, text):
                        todo.append((nid, text))
                else:
                    vec.drop(nid)
        bg = self._bg
        if bg is not None and todo:  # vectors made while the notes were written
            if finish:
                bg.wait()
            left = []
            for nid, text in todo:
                v = bg.take(nid, text) if bg.embed is self.embed else None
                if v is None:
                    left.append((nid, text))
                else:
                    vec.put(nid, text, v)
            self._mready = len(todo) - len(left)
            todo_all, todo = todo, left
        else:
            todo_all = todo
            self._mready = 0
        if not finish:
            return vec
        for a in range(0, len(todo), _EMBED_BATCH):
            part = todo[a:a + _EMBED_BATCH]
            for (nid, text), v in zip(part, _embed_many(self.embed, [t for _, t in part])):
                vec.put(nid, text, v)
            if vec.changes >= SAVE_VECTORS_EVERY:  # a long catch-up keeps what it has done
                self._save_vectors()
            if progress is not None:
                progress(self._mready + min(a + _EMBED_BATCH, len(todo)), len(todo_all))
        if progress is not None and todo_all and not todo:  # all made in the background
            progress(len(todo_all), len(todo_all))
        self._membedded = len(todo_all)
        if len(todo_all) >= 200:  # a big catch-up: save it so the next open skips it
            self._save_vectors()
        return vec

    def _meaning_all(self, vec: _Vectors) -> list[tuple[int, str]]:
        """Line the vectors up with every note: drop the forgotten, and list
        the notes with no vector or with a text changed since. A note never
        changed (no history) still says what its vector was made from, so
        only changed notes have their text read."""
        ids = self._ids()
        live = set(ids)
        for nid in [i for i in vec.by if i not in live]:
            vec.drop(nid)
        have = vec.by
        todo = [nid for nid in ids if nid not in have]
        todo += [nid for nid in self._cx._history if nid in have and nid in live
                 and not vec.has(nid, self._val(nid).text)]
        todo.sort()
        return [(nid, self._val(nid).text) for nid in todo]

    def _is_note(self, nid: int) -> bool:
        """Whether a record id is a live note (a remembered one, not a part)."""
        cx = self._cx
        flags = cx._flags
        return (0 < nid < len(flags) and flags[nid] & 3 == 3  # live and remembered directly
                and cx._pathways[cx._pid[nid]].kind == self._kind)

    def embed_notes(self, progress: Callable[[int, int], Any] | None = None) -> int:
        """Embed every note that has no vector yet (recall does this by itself
        when needed) and save the vectors. ``progress(done, todo)`` is called
        after each batch. Returns how many notes were embedded."""
        if self.embed is None:
            raise ValueError("this memory has no embed function")
        self._fresh()
        vec = self._meaning(progress)
        if vec.changes:
            self._save_vectors()
        return self._membedded

    def __enter__(self) -> "Mind":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------- helpers
    def _ids(self) -> list[int]:
        if self._idlist is None:
            self._idlist = self._cx.memory_ids(Note)
        return self._idlist

    def _note(self, nid: int, as_of: float | None = None) -> Note:
        return self._cx.recall(nid, reinforce=False, as_of=as_of)

    def _val(self, nid: int) -> Note:
        """The current note, read straight from its columns (no strengthening)."""
        return Note(*self._cx._values(nid))

    def _fields(self, ids: list[int], *pos: int) -> list[list]:
        """Some fields of many notes at once (positions in Note's order, 0 for
        text), read straight from the columns: one list per position, in the
        order of ``ids``. The same values :meth:`_val` gives, without making a
        Note for each."""
        cx = self._cx
        pid, row = cx._pid, cx._row
        pids = [pid[i] for i in ids]
        one = pids[0] if pids else None
        if one is not None and pids.count(one) == len(pids):
            store = cx._stores[one]
            rows = [row[i] for i in ids]
            out = []
            for q in pos:
                col = store.cols[q]
                vals, codes = col.values, col.codes
                out.append([vals[codes[r]] for r in rows])
            return out
        got = [cx._values(i) for i in ids]
        return [[v[q] for v in got] for q in pos]

    def _where(self, **cond: Any) -> set[int]:
        return {r.id for r in self._cx.find(Note, **cond)}

    def _pins(self) -> set[int]:
        """Ids of the pinned notes. Found once, then kept up to date by the
        writes that change tags."""
        if self._pinned is None:
            self._pinned = set(self._cx.ids_where(
                Note, "tags", lambda tags: isinstance(tags, str) and PIN in tags.split()))
        return self._pinned

    def _repin(self, nid: int, tags: str) -> None:
        """Before a note's tags change to ``tags``: if that pins or unpins it,
        settle its strength at what it is now, then start or stop holding it
        there."""
        pins = self._pins()
        on = PIN in tags.split()
        if on != (nid in pins):
            self._cx._reinforce(nid, self.clock(), 0.0)
            (pins.add if on else pins.discard)(nid)

    def _ver(self, nid: int) -> int:
        return 1 + len(self._cx._changes(nid))

    def _words(self) -> _Words:
        """The word index, read from beside the file or built, and brought up to date."""
        token = self._cx._token
        if self._index is None or self._itoken != token:
            got = _Words.load(self.path + ".words", token) if self.path else None
            self._index, self._itoken, self._stale = got or _Words(), token, True
        if self._stale:
            self._stale = False
            self._patch(self._index)
            if self._index.changes >= 1000:  # a big catch-up: save it so the next open skips it
                self._save_words()
        return self._index

    def _patch(self, idx: _Words) -> None:
        """Bring the index in line with the notes: add new ones, drop forgotten
        ones, and reindex any note with a version the index has not seen."""
        ids = self._ids()
        lens = idx.lens
        if hasattr(lens, "ids"):  # numpy: compare whole arrays, not sets of a million
            np = _meaning_mod._np
            live = np.asarray(ids, dtype=np.int64)
            la = lens.a
            held = np.zeros(max(len(la), int(live.max()) + 1 if len(live) else 0), dtype=bool)
            held[live] = True
            gone = np.flatnonzero((la >= 0) & ~held[:len(la)]).tolist()
            inside = live < len(la)
            new = np.concatenate((live[~inside], live[inside][la[live[inside]] < 0]))
            new = sorted(new.tolist())
        else:
            live = set(ids)
            gone = lens.keys() - live
            new = sorted(live - lens.keys())
        for nid in gone:
            idx.drop(nid)
        for nid in new:
            idx.put(nid, self._val(nid), version=self._ver(nid))
        for nid in list(self._cx._history):
            if nid in idx.lens:
                v, have = self._ver(nid), idx.vers.get(nid, 1)
                if v != have:
                    old = self._note(nid, have) if have < v else None
                    idx.put(nid, self._val(nid), old=old, version=v)

    def _hit(self, nid: int, note: Note, score: float, now: float | None = None,
             via: int | None = None) -> Hit:
        times = self._cx._times(nid)
        return Hit(nid, note, score, self._cx._strength(nid, now), times[0], times[-1],
                   len(times), via)

    def _check(self, nid: int) -> int:
        nid = int(nid)
        try:
            e = self._cx.engram(nid)
        except (Forgotten, EngramError, IndexError, KeyError):
            raise KeyError(f"no memory #{nid}") from None
        if self._cx.pathway_of(nid).kind != self._kind:
            raise KeyError(f"no memory #{nid}")
        return e.id

    @property
    def _kind(self) -> str:
        from .cortex import kind_name
        return kind_name(Note)

    def __len__(self) -> int:
        self._fresh()
        return len(self._ids())

    # --------------------------------------------------------------- write
    def remember(self, text: str, *, kind: str = "fact", subject: str = "",
                 status: str = "active", tags: Iterable[str] | str = "",
                 source: str = "", merge: bool = True, pinned: bool = False) -> int:
        """Keep a note and return its id.

        Remembering the same text again (ignoring case and spacing) returns
        the note that already holds it and makes it stronger, the way a
        repeated experience does. The repeat's tags are added to the note's,
        its source is added to the note's sources, and its subject is taken if
        the note had none. Kind and status stay as they were, except that an
        outdated note said again becomes current again. ``merge=False`` keeps
        a repeat with different fields as a note of its own.

        ``pinned=True`` pins the note (see :meth:`pin`); a repeat pins the
        note it repeats. A repeat without it leaves a pinned note pinned.
        """
        if pinned:
            tags = f"{tags} {PIN}" if isinstance(tags, str) else [*tags, PIN]
        note = _make(text, kind, subject, status, tags, source)
        with self._writing():
            if merge:
                same = self._same_text(note.text)
                if same is not None:
                    self._merge_into(same, note)
                    self._touch(same)
                    return same
            ref = self._cx.encode(note)
            if note.pinned and self._pinned is not None:
                self._pinned.add(ref.id)
            self._touch(ref.id)
            self._added(ref.id, note)
            if self._texts is not None:
                self._texts.setdefault(_norm(note.text), ref.id)
            if self._index is not None and ref.id not in self._index.lens:
                self._index.put(ref.id, note, version=self._ver(ref.id))
        if self.embed is not None and self.embed_in_background:
            if self._bg is None or self._bg.embed is not self.embed:
                self._bg = _Background(self.embed)
            self._bg.add(ref.id, note.text)
        return ref.id

    def _same_text(self, text: str) -> int | None:
        """The note that already says this text (case and spacing ignored),
        the oldest current one, or None. Inside a batch, or once built, a map
        of every text answers; otherwise the word index narrows it to the
        notes holding all of the text's words, so the first write after
        opening a big memory does not read every note."""
        key = _norm(text)
        if self._texts is not None or self._batching:
            return self._text_map().get(key)
        terms = set(words(key)) if key.isascii() else None  # other letters can fold to new words
        if not terms:
            return self._text_map().get(key)
        idx = self._words()
        lists = []
        for w in terms:
            d = idx._list(w)
            if not d:
                return None  # no note has this word, so none says this text
            lists.append(d)
        lists.sort(key=len)
        found = None
        live = idx.lens
        for nid in lists[0]:
            if nid in live and all(nid in d for d in lists[1:]):
                note = self._val(nid)
                if _norm(note.text) == key:
                    rank = (note.status in HIDDEN, nid)
                    if found is None or rank < found:
                        found = rank
        return None if found is None else found[1]

    def _added(self, nid: int, note: Note) -> None:
        """Bring the id lists kept between writes up to date with a new note,
        rather than build them again from every note on the next read."""
        self._then = None
        ids = self._idlist
        if ids is None or (ids and nid <= ids[-1]):  # new ids are always the biggest; if not, start over
            self._idlist = self._live = None
            return
        ids.append(nid)  # the same list, so whatever was kept with it stays good
        if self._live is not None and self._live[0] is ids and note.status not in HIDDEN:
            self._live[1].add(nid)
            lm = self._lmask
            if lm is not None and lm[0] is self._live[1]:
                mask = lm[1]
                if nid >= len(mask):
                    np = _meaning_mod._np
                    mask = np.concatenate((mask, np.zeros(max(nid + 1 - len(mask), len(mask) // 2 + 1024), dtype=bool)))
                    self._lmask = (lm[0], mask)
                mask[nid] = True
        when = self._when
        if when is not None and when[0] is ids:
            t = self._cx._enc[nid]
            if len(when) > 3:  # numpy: keep a note written last aside, to add at the end
                times, more = when[1], when[3]
                last = more[-1][0] if more else (times[-1] if len(times) else -math.inf)
                if t >= last:
                    more.append((t, nid))
                else:
                    self._when = None
            else:
                at = bisect.bisect_right(when[1], t)
                when[1].insert(at, t)
                when[2].insert(at, nid)

    def _text_map(self) -> dict[str, int]:
        """Normalized text -> the note that holds it (the oldest current one)."""
        if self._texts is None:
            hidden = self._where(status=one_of(*HIDDEN))
            texts: dict[str, int] = {}
            for nid in sorted(self._ids(), key=lambda i: (i in hidden, i)):
                texts.setdefault(_norm(self._val(nid).text), nid)
            self._texts = texts
        return self._texts

    def _merge_into(self, nid: int, note: Note) -> None:
        """Fold a repeat into the note that already says it."""
        old = self._val(nid)
        changes: dict[str, Any] = {}
        tags = _tags(f"{old.tags} {note.tags}")
        if tags != old.tags:
            changes["tags"] = tags
        if note.source and note.source not in old.source.split("; "):
            changes["source"] = f"{old.source}; {note.source}" if old.source else note.source
        if note.subject and not old.subject:
            changes["subject"] = note.subject
        if old.status in HIDDEN and note.status not in HIDDEN:
            changes["status"] = note.status
        self._cx._encodings[nid] += 1  # said once more
        if changes:  # an update strengthens it as well
            if "tags" in changes:
                self._repin(nid, changes["tags"])
            self._cx.update(nid, **changes)
            self._then = None
            if "status" in changes:
                self._live = None
            if self._index is not None and nid in self._index.lens:
                self._index.put(nid, replace(old, **changes), old=old, version=self._ver(nid))
        else:
            self._cx._reinforce(nid, self.clock())

    def dedupe(self, *, near: bool = False, threshold: float = 0.75) -> int:
        """Fold notes that say the same text (ignoring case and spacing) into
        one each, for memories filled before remember merged repeats. The kept
        note is the oldest current one; it takes the others' tags, sources and
        strength, and the copies are forgotten. The file is then compacted.

        ``near=True`` also folds the near repeats :meth:`similar` finds
        (likeness at least ``threshold``). Into the oldest note of each group
        go the others' tags, sources and strength, and each other wording is
        written into its text in turn, so every wording stays in its history;
        it ends up saying the fullest wording (the one with the most words
        that carry meaning; the newest on a tie). Nothing calls this on its
        own: run :meth:`similar` first to see what would be folded.

        Returns how many copies were removed."""
        removed = 0
        with self.batch():
            hidden = self._where(status=one_of(*HIDDEN))
            groups: dict[str, list[int]] = {}
            ids = self._ids()
            for nid, text in zip(ids, self._fields(ids, 0)[0]):
                groups.setdefault(_norm(text), []).append(nid)
            for ids in groups.values():
                if len(ids) < 2:
                    continue
                ids.sort(key=lambda i: (i in hidden, i))
                removed += self._fold(ids[0], ids[1:], hidden, rewrite=False)
            if near:
                self._texts = None
                hidden = self._where(status=one_of(*HIDDEN))
                for group in self.similar(threshold=threshold):
                    removed += self._fold(group[0].id, [h.id for h in group[1:]], hidden,
                                          rewrite=True)
            self._texts = None
            if removed and self.path:  # a memory with no file has nothing to rewrite
                self._save(compact=True)
        return removed

    def _fold(self, keep: int, extra: list[int], hidden: set[int], *, rewrite: bool) -> int:
        """Fold ``extra`` notes into ``keep`` and forget them."""
        now = self.clock()
        gained = sum(self._cx._strength(i, now) for i in extra if i not in hidden)
        notes = {i: self._val(i) for i in extra}
        if rewrite:
            first = self._val(keep)
            texts = [first.text] + [notes[i].text for i in extra]
            best = max(range(len(texts)), key=lambda k: (len(_gist(texts[k]) - _LIGHT), k))
            # each other wording in turn, then the fullest, so history holds them all
            for text in texts[1:] + [texts[best]]:
                if self._val(keep).text != text:
                    self.update(keep, text=text)
        for i in extra:
            n = notes[i]
            said = self._cx._encodings[i]
            self.forget(i)
            if i not in hidden:  # an outdated copy adds nothing
                self._merge_into(keep, replace(n, text=self._val(keep).text,
                                               status=self._val(keep).status))
                self._cx._encodings[keep] += said - 1
        self._cx._reinforce(keep, now, gained)
        return len(extra)

    def similar(self, *, threshold: float = 0.75, limit: int | None = None) -> list[list[Hit]]:
        """Groups of current notes that say the same thing in other words.

        Notes are compared by the words that carry meaning, rare words
        weighing more than common ones, after setting aside light words that
        are often swapped for each other ("called"/"named", "likes"/"prefers",
        "kept"/"lives"). Two notes are near repeats when one says what the
        other says, perhaps with a little more, and they share at least
        ``threshold`` of their weight (0..1).

        Like the brain keeping two similar days apart, notes that trade one
        detail for another are never grouped, however alike the rest is:
        "dentist on Dec 4" and "dentist on Dec 9", "staging deploys nightly"
        and "production deploys nightly", or a note and its "not" are
        different memories. Word order is not compared, so "TypeScript over
        JavaScript" and "JavaScript over TypeScript" look alike.

        Nothing is changed. Each group starts with its oldest note; every
        hit's score is its likeness to that note. Bigger, closer groups first.
        """
        self._fresh()
        hidden = self._where(status=one_of(*HIDDEN))
        if _kernels.Gists is not None:
            return self._similar_core(hidden, threshold, limit)
        sets: dict[int, frozenset[str]] = {}
        keys: dict[int, tuple] = {}
        for nid in self._ids():
            if nid in hidden:
                continue
            text = self._val(nid).text
            toks = _gist(text)
            if len(toks - _LIGHT) < 2:
                continue
            sets[nid] = toks
            keys[nid] = _guard(text)
        df: Counter = Counter()
        for toks in sets.values():
            df.update(toks)
        n = len(sets) or 1
        w = {t: math.log(1 + n / c) * (_LIGHT_WEIGHT if t in _LIGHT else 1.0) for t, c in df.items()}
        # Each note is looked up by its two rarest words: a note that says
        # what another says holds both of that note's rarest words or all
        # but a light share of its weight, so one of them is shared. Two
        # notes are compared only when they share one of their two rarest
        # words and one note holds both of the other's (a pair scores above
        # 0 only when one side's weighty words are all in the other, and
        # those include its two rarest). So each note looks up, for each of
        # its two rarest words and each other word it holds, the notes whose
        # two rarest are that pair: a few lookups per note, not a walk
        # through every note that shares a common word.
        rare: dict[int, tuple[str, str]] = {}
        byrare: dict[tuple[str, str], Any] = {}  # rarest pair -> a note id, or a list of them
        for nid, toks in sets.items():
            a, b = sorted(toks, key=lambda t: (t in _LIGHT, df[t], t))[:2]
            pair = rare[nid] = (a, b) if a < b else (b, a)
            got = byrare.get(pair)
            if got is None:
                byrare[pair] = nid
            elif type(got) is list:
                got.append(nid)
            else:
                byrare[pair] = [got, nid]
        pairs: dict[tuple[int, int], float] = {}
        for nid, toks in sets.items():
            key, core = keys[nid], toks - _LIGHT
            seen: set[int] = set()  # a pair met from both sides is scored twice, which is harmless
            for u in rare[nid]:
                for v in toks:
                    if v == u:
                        continue
                    got = byrare.get((u, v) if u < v else (v, u))
                    if got is None:
                        continue
                    for other in (got if type(got) is list else (got,)):
                        if other == nid or other in seen:
                            continue
                        seen.add(other)
                        if keys[other] != key or not (core <= sets[other]
                                                      or sets[other] - toks <= _LIGHT):
                            continue
                        pair = (nid, other) if nid < other else (other, nid)
                        score = _likeness(sets[pair[0]], sets[pair[1]], w)
                        if score >= threshold:
                            pairs[pair] = score
        return self._near_groups(pairs, lambda a, b: _likeness(sets[a], sets[b], w), threshold, limit)

    def _similar_core(self, hidden: set[int], threshold: float, limit: int | None) -> list[list[Hit]]:
        """:meth:`similar` with the compiled core: the same groups and scores.
        The core makes every note's gist and finds the pairs; the guard (numbers,
        days, "not") is checked here, only for notes in some pair."""
        ids = [i for i in self._ids() if i not in hidden]
        texts, = self._fields(ids, 0)
        g = _gists(texts)
        el, dfa = _eligible(g, None)
        a, b, sc = g.near_pairs(el, dfa, threshold)
        A, B, S = _u32(a), _u32(b), array("d")
        S.frombytes(sc)
        keys: dict[int, tuple] = {}
        for k in set(A) | set(B):
            keys[k] = _guard(texts[k])
        pairs = {(ids[x], ids[y]): score for x, y, score in zip(A, B, S) if keys[x] == keys[y]}
        at = {nid: k for k, nid in enumerate(ids)}
        return self._near_groups(pairs, lambda x, y: g.likeness(at[x], at[y]), threshold, limit)

    def _near_groups(self, pairs: dict[tuple[int, int], float], like: Callable[[int, int], float],
                     threshold: float, limit: int | None) -> list[list[Hit]]:
        """:meth:`similar`'s groups from its pairs (first id lower, score at
        least ``threshold``): notes joined by pairs, then split so each group
        holds only near repeats of its first note."""
        parent: dict[int, int] = {}

        def root(x: int) -> int:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in pairs:
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        groups: dict[int, set[int]] = defaultdict(set)
        for a, b in pairs:
            groups[root(a)].update((a, b))
        out = []
        now = self.clock()
        for members in groups.values():
            # no chains: a note joins a group only if it is a near repeat of
            # the group's first note, so A~B and B~C never pulls in a far C
            left = sorted(members)
            while len(left) > 1:
                first, rest = left[0], left[1:]
                near = [(x, pairs.get((first, x)) or like(first, x)) for x in rest]
                near = [(x, sc) for x, sc in near if sc >= threshold]
                if near:
                    hits = [self._hit(first, self._val(first), 1.0, now)]
                    hits += [self._hit(x, self._val(x), sc, now) for x, sc in near]
                    out.append(hits)
                taken = {x for x, _ in near}
                left = [x for x in rest if x not in taken]
        out.sort(key=lambda g: (-len(g), -min(h.score for h in g), g[0].id))
        return out[:limit] if limit is not None else out

    def corrections(self, *, limit: int | None = None) -> list[tuple[Hit, Hit]]:
        """Pairs of current notes where the newer one looks like a correction
        of the older: the same sentence with one detail traded for another
        (a number, a date or day, a "not", or a word or name), the case
        :meth:`similar` keeps apart. Returned as (older, newer), newest
        first; each pair's newer hit carries the likeness as its score.

        Nothing is changed. Some pairs are two true facts ("staging deploys
        nightly" and "production deploys nightly"), so read each pair and
        mark the older note outdated only where the newer one replaces it.
        """
        self._fresh()
        hidden = self._where(status=one_of(*HIDDEN))
        if _kernels.Gists is not None:
            return self._correction_hits(self._corrections_core(hidden), limit)
        return self._correction_hits(self._corrections_py(hidden), limit)

    def _corrections_py(self, hidden: set[int]) -> list[tuple[int, int, float]]:
        """:meth:`corrections`' pairs (earlier id, later id, score), in Python."""
        info: dict[int, tuple] = {}
        for nid in self._ids():
            if nid in hidden:
                continue
            note = self._val(nid)
            _, body = _section(note.text)
            if body.startswith("|"):
                continue  # a table row: one item of a table, not a fact to correct
            core = _core(_gist(body))
            if len(core - _LIGHT) >= 2:
                info[nid] = (core, _guard(body), note)
        df: Counter = Counter()
        for core, _, _ in info.values():
            df.update(core)
        n = len(info) or 1
        w = {t: math.log(1 + n / c) * (_LIGHT_WEIGHT if t in _LIGHT else 1.0) for t, c in df.items()}
        post: dict[str, list[int]] = defaultdict(list)
        rare: dict[int, list[str]] = {}
        for nid, (core, _, _) in info.items():
            # a correction trades at most two words a side, so it keeps
            # one of the three rarest words of either note
            r = sorted(core, key=lambda t: (t in _LIGHT, df[t], t))[:3]
            rare[nid] = r
            for t in r:
                post[t].append(nid)
        found: list[tuple[int, int, float]] = []
        for nid, (core, key, note) in info.items():
            seen: set[int] = set()
            for t in rare[nid]:
                for other in post[t]:
                    if other <= nid or other in seen:
                        continue
                    seen.add(other)
                    oc, ok, on = info[other]
                    score = _correction(core, key, note, oc, ok, on, w)
                    if score:
                        found.append((nid, other, score))
        return found

    def _corrections_core(self, hidden: set[int]) -> list[tuple[int, int, float]]:
        """:meth:`corrections`' pairs (earlier id, later id, score) with the
        compiled core: the same pairs and scores."""
        ids = [i for i in self._ids() if i not in hidden]
        texts, kinds, subjects = self._fields(ids, 0, 1, 2)
        secs = [_section(t) if t[:1] == "[" else (None, t) for t in texts]
        bodies = [b for _, b in secs]
        g = _gists(bodies)
        g.drop_core_words(_NEG)
        el, dfa = _eligible(g, [b.startswith("|") for b in bodies])
        codes: dict[Any, int] = {}

        def code(x: Any) -> int:
            got = codes.get(x)
            if got is None:
                got = codes[x] = len(codes) + 1
            return got

        kind = array("I", [code(("k", k)) for k in kinds])
        subj = array("I", [code(("s", x.casefold())) if x else 0 for x in subjects])
        sect = array("I", [0 if lab is None else code(("l", lab)) for lab, _ in secs])
        gc, gkeys = _kernels.guards(bodies)
        key = _u32(gc)
        known = {k: c for c, k in enumerate(gkeys)}
        for k, c in enumerate(key):
            if c == 0xFFFFFFFF and el[k]:  # not plain ASCII: Python's own guard
                t = _guard(bodies[k])
                name = "\x01".join(t[0]) + "\x02" + "\x01".join(t[1]) + "\x02" + ("1" if t[2] else "0")
                key[k] = known.setdefault(name, len(known))
        a, b, sc = g.correction_pairs(el, dfa, kind, subj, sect, key)
        S = array("d")
        S.frombytes(sc)
        return [(ids[x], ids[y], score) for x, y, score in zip(_u32(a), _u32(b), S)]

    def _corrections_only(self, found: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
        """Keep the pairs that read as a later note correcting an earlier one.
        Notes that trade a detail with three or more others are items of a
        list ("X handles ADD", "X handles SUB", ...), not corrections, and
        notes kept within a second of each other came in together."""
        partners: Counter = Counter()
        for a, b, _ in found:
            partners[a] += 1
            partners[b] += 1
        out = []
        for a, b, score in found:
            if partners[a] >= LIST_AT or partners[b] >= LIST_AT:
                continue
            if abs(self._cx._times(a)[0] - self._cx._times(b)[0]) < 1.0:
                continue
            out.append((a, b, score))
        return out

    def corrects(self, nid: int, *, limit: int = 3) -> list[Hit]:
        """The older current notes this note may correct (see
        :meth:`corrections`), likeliest first. Nothing is changed."""
        self._fresh()
        nid = self._check(nid)
        note = self._val(nid)
        _, body = _section(note.text)
        core, key = _core(_gist(body)), _guard(body)
        if body.startswith("|") or len(core - _LIGHT) < 2:
            return []
        idx = self._words()
        ids = self._candidates(None, None, None) - {nid}
        lex, _ = idx.top(note.text, 60, ids)
        w = _IndexWeights(idx)
        found, made = [], self._cx._times(nid)[0]
        for other in heapq.nlargest(40, lex, key=lex.get):
            on = self._val(other)
            _, ob = _section(on.text)
            if ob.startswith("|"):
                continue
            score = _correction(_core(_gist(ob)), _guard(ob), on, core, key, note, w)
            if score:
                found.append((other, nid, score))
        if len(found) >= LIST_AT:
            return []  # an item of a list, not a correction
        found = [f for f in found if self._cx._times(f[0])[0] <= made - 1.0]
        found.sort(key=lambda f: (-f[2], -f[0]))
        now = self.clock()
        return [self._hit(o, self._val(o), sc, now) for o, _, sc in found[:limit]]

    def _correction_hits(self, found, limit) -> list[tuple[Hit, Hit]]:
        found = self._corrections_only(found)
        now = self.clock()
        out = []
        for a, b, score in found:
            if self._cx._times(b)[0] < self._cx._times(a)[0]:
                a, b = b, a  # older first
            out.append((self._hit(a, self._val(a), 1.0, now), self._hit(b, self._val(b), score, now)))
        out.sort(key=lambda p: (-p[1].created, -p[1].id, -p[0].id))
        return out[:limit] if limit is not None else out

    def update(self, nid: int, **changes: Any) -> Note:
        """Change some fields of a note. The old version stays in its history."""
        if "tags" in changes:
            changes["tags"] = _tags(changes["tags"])
        bad = set(changes) - set(Note.__dataclass_fields__)
        if bad:
            raise TypeError(f"Note has no field {sorted(bad)}")
        with self._writing():
            nid = self._check(nid)
            old = self._note(nid)
            note = replace(old, **changes)
            if not note.text.strip():
                raise ValueError("a note needs text")
            if "tags" in changes:
                self._repin(nid, changes["tags"])
            self._cx.update(nid, **changes)
            self._touch(nid)
            self._then = None
            if "status" in changes:
                self._live = None
            if "text" in changes or "status" in changes:
                self._texts = None
            if self._index is not None and nid in self._index.lens:
                self._index.put(nid, note, old=old, version=self._ver(nid))
        return note

    def forget(self, nid: int) -> Note:
        """Remove a note and its history for good. Returns what it said."""
        with self._writing():
            nid = self._check(nid)
            note = self._note(nid)
            self._cx.forget(nid)
            if self._pinned is not None:
                self._pinned.discard(nid)
            self._idlist = self._live = self._then = None
            if self._texts is not None and self._texts.get(_norm(note.text)) == nid:
                self._texts = None
            if self._index is not None:
                self._index.drop(nid, note)
        return note

    def link(self, a: int, b: int, weight: float = 1.0) -> None:
        """Say that two notes belong together."""
        with self._writing():
            self._cx.associate(self._check(a), self._check(b), weight)

    @contextlib.contextmanager
    def episode(self) -> Iterator["Mind"]:
        """Link the notes used together in this block, as one working session.

        Each note remembered, updated or recalled here (the best few word
        matches of a recall) is linked to the notes used just before it. A
        pair gets stronger each episode it comes up in together. Recall then
        also brings up notes linked to its best matches, even when they share
        no words with the query (see ``spread``). The MCP server makes each
        session one episode.
        """
        outer, self._ep = self._ep, _Episode()
        try:
            yield self
        finally:
            self._ep = outer

    def _touch(self, nid: int) -> None:
        """Inside an episode: link a note to the notes used just before it."""
        ep = self._ep
        if ep is None:
            return
        if nid in ep.recent:
            ep.recent.remove(nid)
        for other in ep.recent:
            pair = (min(nid, other), max(nid, other))
            if pair not in ep.pairs and other in self._cx:
                ep.pairs.add(pair)
                self._cx._link(nid, other, LINK_RATE)
        ep.recent.append(nid)
        del ep.recent[:-LINK_WINDOW]

    def fade(self, below: float = 0.05) -> list[int]:
        """Forget notes whose strength has faded below a level, except pinned
        notes. Returns their ids."""
        with self._writing():
            now = self.clock()
            pins = self._pins()
            gone = [nid for nid in self._ids()
                    if nid not in pins and self._cx._strength(nid, now) < below]
            for nid in gone:
                note = self._val(nid)
                self._cx.forget(nid)
                if self._index is not None:
                    self._index.drop(nid, note)
            self._idlist = self._live = self._then = self._texts = None
        return gone

    # ----------------------------------------------------------------- pins
    def pin(self, nid: int) -> Note:
        """Pin a note so it is never lost to disuse: its strength stops
        fading (it still grows when the note is used), :meth:`fade` and the
        sleep pass never forget it, and the briefing lists it right after the
        rules. For the rare note that matters a lot, like a deploy gotcha met
        twice a year.

        A pin is the tag "pinned", so it shows in the note's history, a repeat
        keeps it, and recall can ask for pinned notes only (``tags="pinned"``).
        Returns the note. Pinning a pinned note changes nothing.
        """
        self._fresh()
        nid = self._check(nid)
        note = self._val(nid)
        if note.pinned:
            return note
        return self.update(nid, tags=f"{note.tags} {PIN}")

    def unpin(self, nid: int) -> Note:
        """Unpin a note: its strength starts fading again from where it is
        now. Returns the note. Unpinning a note that is not pinned changes
        nothing."""
        self._fresh()
        nid = self._check(nid)
        note = self._val(nid)
        if not note.pinned:
            return note
        return self.update(nid, tags=[t for t in note.tags.split() if t != PIN])

    def pinned(self) -> list[Hit]:
        """The pinned notes, strongest first. Nothing is strengthened."""
        self._fresh()
        now = self.clock()
        ids = sorted(self._pins(), key=lambda i: (-self._cx._strength(i, now), i))
        return [self._hit(i, self._val(i), 1.0, now) for i in ids]

    # ---------------------------------------------------------------- sleep
    def sleep(self, *, apply: bool = False, fade_below: float = 0.05, recurring_at: int = 3,
              limit: int = 10) -> Sleep:
        """Tidy the memory the way sleep tidies the brain, in one pass:

        1. fold near repeats into the notes they repeat (``dedupe(near=True)``),
        2. forget faint notes: strength below ``fade_below`` (0.05 is about
           four months untouched), except rules, preferences, decisions,
           people, open tasks and pinned notes, which never fade this way,
        3. list notes said at least ``recurring_at`` times (counting the
           repeats folded into them) that are not rules or preferences yet,
           so they can be made rules. Their kind is not changed.

        Without ``apply`` nothing changes: the pass runs on a branch and
        reports what it would do. Forgotten notes are gone with their history.
        """
        target = self.branch() if not apply else self
        with (target.batch() if apply else contextlib.nullcontext()):
            folded = target.dedupe(near=True)
            now = target.clock()
            keep = (target._where(kind=one_of(*KEEP_KINDS)) | target._where(status="open")
                    | target._pins())
            faint = [i for i in target._ids()
                     if i not in keep and target._cx._strength(i, now) < fade_below]
            faded = [target._hit(i, target._val(i), 0.0, now) for i in faint]
            if apply:
                for i in faint:
                    target.forget(i)
            # a preview leaves the faint notes in place, as forgetting a great
            # many on the branch only to report them is slow; they are left
            # out of what follows as if they were gone
            gone = set() if apply else set(faint)
            hidden = target._where(status=one_of(*HIDDEN, "done"))
            rules = target._where(kind=one_of("rule", "preference"))
            said = [(i, target._cx._encodings[i]) for i in target._ids()
                    if i not in hidden and i not in rules and i not in gone
                    and target._cx._encodings[i] >= recurring_at]
            said.sort(key=lambda p: (-p[1], -target._cx._strength(p[0], now), p[0]))
            recurring = [(target._hit(i, target._val(i), 1.0, now), n) for i, n in said[:limit]]
        return Sleep(apply, folded, faded, recurring)

    # -------------------------------------------------------------- changes
    def last_seen(self, name: str = "session") -> float | None:
        """When :meth:`mark_seen` last marked ``name``, or None."""
        self._fresh()
        refs = self._cx.find(_Mark, name=name)
        return self._cx._values(refs[0].id)[1] if refs else None

    def mark_seen(self, name: str = "session", at: Any = None) -> float | None:
        """Keep the time (now by default) as when ``name`` was last seen, for
        :meth:`changes` next time. Returns the time kept before, or None."""
        when = self.clock() if at is None else parse_time(at)
        with self._writing():
            refs = self._cx.find(_Mark, name=name)
            if refs:
                before = self._cx._values(refs[0].id)[1]
                self._cx.update(refs[0].id, at=when)
                return before
            self._cx.encode(_Mark(name, when))
            return None

    def changes(self, since: Any) -> Changes:
        """What happened to the notes from a time on: new notes, notes whose
        text or fields changed, and notes marked done or outdated. Being
        recalled is not a change. Forgotten notes are gone and not listed."""
        self._fresh()
        t = parse_time(since)
        now = self.clock()
        added, changed, done, outdated = [], [], [], []
        before: dict[int, Note] = {}
        for nid in self._ids():
            times = self._cx._times(nid)
            if times[-1] < t:
                continue
            note = self._val(nid)
            hit = self._hit(nid, note, 1.0, now)
            if times[0] >= t:
                added.append(hit)
                continue
            try:
                old = self._note(nid, t - 1e-3)
            except CannotRecall:  # pragma: no cover - made before ``since``, so it existed
                continue
            if old == note:  # changed and changed back
                continue
            before[nid] = old
            if note.status in HIDDEN and old.status not in HIDDEN:
                outdated.append(hit)
            elif note.status == "done" and old.status != "done":
                done.append(hit)
            else:
                changed.append(hit)
        newest = lambda h: (-h.changed, -h.id)  # noqa: E731
        for group in (added, changed, done, outdated):
            group.sort(key=newest)
        return Changes(t, added, changed, done, outdated, before)

    # ---------------------------------------------------------------- read
    def get(self, nid: int, *, as_of: Any = None) -> Hit:
        """One note, as it is now or as it was at a time."""
        self._fresh()
        nid = self._check(nid)
        when = None if as_of is None else parse_time(as_of)
        try:
            note = self._note(nid, when)
        except CannotRecall:
            raise KeyError(f"memory #{nid} did not exist yet then") from None
        return self._hit(nid, note, 1.0)

    def recall(self, query: str | None = None, *, kind: str | None = None,
               subject: str | None = None, status: str | None = None,
               tags: Iterable[str] | str = (), as_of: Any = None, limit: int = 8,
               reinforce: bool = True, spread: bool = True,
               since: Any = None, until: Any = None) -> list[Hit]:
        """The notes that best fit a query and the filters given.

        Filters are exact. ``query`` ranks by the words a note shares with it
        (and by meaning, with ``embed``), mixed with how strong the note is.
        Without a query the strongest notes come first. Outdated notes are
        left out unless ``status`` asks for them. ``as_of`` looks at the notes
        as they were at a time. Returned notes are strengthened, unless
        ``reinforce`` is false or ``as_of`` is given.

        With a query and ``spread``, notes linked to the best matches (by
        :meth:`link` or by being used together in an :meth:`episode`) come up
        too, scored at most half as high as the note that links them, and
        marked with ``via``. A quarter of the places (at least one) are kept
        for notes linked strongly (by hand, or used together in two or more
        episodes) when word matches would crowd them out. Without links
        nothing changes.

        ``since`` and ``until`` keep only notes first written in that span
        (either end may be left open). The notes are kept sorted by when they
        were written, so the span is found by binary search and only the
        notes inside it are scored.
        """
        want = _tags(tags).split()
        span = self._span(since, until)
        if as_of is not None:
            return self._recall_then(query, kind, subject, status, want, parse_time(as_of), limit,
                                     span)
        if reinforce:
            with self._writing():
                hits = self._rank(query, kind, subject, status, want, limit, spread, span)
                now = self.clock()
                for h in hits:
                    self._cx._reinforce(h.id, now, 0.25)
                vec = self._mvec
                if query and vec is not None and vec.topic_count():  # the topics this place used
                    vec.heat_up(self.place or "*", vec.topics_of([h.id for h in hits if h.via is None][:5]),
                                now, HEAT_HALF_LIFE)
                if query:  # the best word matches were used together
                    for h in [h for h in hits if h.via is None][:LINK_RECALLED]:
                        self._touch(h.id)
            return hits
        self._fresh()
        return self._rank(query, kind, subject, status, want, limit, spread, span)

    def focus(self, place: str | None = None, hint: str | None = None) -> int:
        """Say where the memory is being used now (a project's name), and
        optionally what about (``hint``, e.g. "the settings screen"). With
        ``embed`` and a memory large enough to keep its vectors on disk by
        topic, the topics this place has used most, and those nearest the
        hint, are read from disk ahead of the next recall. Returns how many
        topics were read ahead (0 for a small memory, where every vector is
        in memory already)."""
        if place is not None:
            self.place = place
        if self.embed is None:
            return 0
        vec = self._meaning()
        if not vec.topic_count():
            return 0
        q = _embed_query(self.embed, hint) if hint else None
        return len(vec.warm_up(self.place or "*", self.clock(), HEAT_HALF_LIFE, hint=q))

    def hot_topics(self, place: str | None = None, n: int = 8) -> list[dict[str, Any]]:
        """The topics a place has used most lately (``place`` defaults to the
        current one), warmest first: each a dict with ``topic``, ``heat`` and
        ``notes``, the ids of a few of its notes. Empty for a memory too small
        to keep its vectors on disk by topic."""
        vec = self._mvec if self.embed is None else self._meaning()
        if vec is None or not vec.topic_count():
            return []
        deep = vec._deep
        out = []
        for t, h in vec.hot(place or self.place or "*", self.clock(), HEAT_HALF_LIFE, n):
            a, b = int(deep.starts[t]), int(deep.starts[t + 1])
            ids = [int(i) for i in deep.ids[a:min(b, a + 5)]]
            out.append({"topic": t, "heat": round(h, 3), "size": b - a, "notes": ids})
        return out

    def export_markdown(self, folder: str, *, outdated: bool = False, meta: bool = False,
                        overwrite: bool = False) -> dict[str, Any]:
        """Write the memory back out as Markdown files in ``folder``, one per
        file the notes came from, each note under its heading (see
        :mod:`engram.export` for how a note's file and heading are found).
        Outdated notes are left out unless ``outdated``; ``meta`` adds a hidden
        comment after each note with its id, kind, status, pin and strength.
        A file already there is replaced only with ``overwrite``, and files
        the export does not write are never touched. Nothing is strengthened.
        Returns ``{"folder", "files", "notes", "paths"}``."""
        from .export import to_markdown
        return to_markdown(self, folder, outdated=outdated, meta=meta, overwrite=overwrite)

    def _written(self) -> tuple[list[float], list[int]]:
        """Every note's id sorted by when it was first written, with those
        times: the order a binary search over time needs. Kept until a write."""
        np = _meaning_mod._np
        if self._when is None or self._when[0] is not self._ids():
            enc = self._cx._enc
            if np is not None:  # two numpy arrays, not a million Python floats and tuples
                ids = np.asarray(self._ids(), dtype=np.int64)
                times = np.frombuffer(enc, dtype=np.float64)[ids] if len(ids) else np.zeros(0)
                order = np.lexsort((ids, times))
                self._when = (self._ids(), times[order], ids[order], [])
            else:
                pairs = sorted((enc[i], i) for i in self._ids())
                self._when = (self._ids(), [t for t, _ in pairs], [i for _, i in pairs])
        when = self._when
        if len(when) > 3 and when[3]:  # notes written since, all later than the rest: add them at the end
            more = when[3]
            self._when = when = (when[0], np.concatenate((when[1], np.array([t for t, _ in more]))),
                                 np.concatenate((when[2], np.array([i for _, i in more], dtype=np.int64))), [])
        return when[1], when[2]

    def _span(self, since: Any, until: Any) -> "_Span | None":
        """The ids of notes first written from ``since`` to ``until``, found by
        binary search, or None when neither end is given."""
        if since is None and until is None:
            return None
        self._fresh()
        times, ids = self._written()
        if isinstance(times, list):
            lo = 0 if since is None else bisect.bisect_left(times, _start_of(since))
            hi = len(times) if until is None else bisect.bisect_right(times, parse_time(until))
        else:
            lo = 0 if since is None else int(times.searchsorted(_start_of(since), "left"))
            hi = len(times) if until is None else int(times.searchsorted(parse_time(until), "right"))
        return _Span(self, ids, lo, hi)

    def _written_np(self):
        """_written's ids as a numpy array, kept while that list is unchanged."""
        _, ids = self._written()
        if not isinstance(ids, list):
            return ids
        got = self._when_np
        if got is None or got[0] is not ids or got[1] != len(ids):
            got = self._when_np = (ids, len(ids), _meaning_mod._np.array(ids, dtype=_meaning_mod._np.int64))
        return got[2]

    def _candidates(self, kind, subject, status) -> set[int]:
        cond = {k: v for k, v in (("kind", kind), ("subject", subject), ("status", status)) if v}
        if not cond:  # the common case: every note that is not hidden, kept until a write
            if self._live is None or self._live[0] is not self._ids():
                self._live = (self._ids(), set(self._ids()) - self._where(status=one_of(*HIDDEN)))
            return self._live[1]
        ids = self._where(**cond)
        if not status:
            ids -= self._where(status=one_of(*HIDDEN))
        return ids

    def _strongest(self, ids: set[int], now: float, n: int) -> list[int]:
        """The ``n`` strongest of ``ids`` (or a few more, at ties), found
        with numpy over the store's strength columns."""
        np, cx = _meaning_mod._np, self._cx
        arr = np.fromiter(ids, dtype=np.int64, count=len(ids))
        st = np.frombuffer(cx._str, dtype=np.float64)[arr]
        if cx.half_life is not None:
            touch = np.frombuffer(cx._touch, dtype=np.float64)[arr]
            decayed = st * np.power(0.5, np.maximum(0.0, now - touch) / cx.half_life)
            pins = self._pins()
            if pins:
                held = np.isin(arr, np.fromiter(pins, dtype=np.int64, count=len(pins)))
                decayed = np.where(held, st, decayed)
            st = decayed
        if n >= len(arr):
            return arr.tolist()
        cut = np.partition(st, len(st) - n)[len(st) - n]
        return arr[st >= cut].tolist()

    def _mixed(self, rel: dict[int, float], now: float) -> dict[int, float]:
        """Each matched note's score: word match 0.8, strength 0.2."""
        np = _meaning_mod._np
        if np is None or len(rel) < 256:
            return {i: 0.8 * r + 0.2 * self._prior(i, now) for i, r in rel.items()}
        ids = np.fromiter(rel.keys(), np.int64, len(rel))
        r = np.fromiter(rel.values(), np.float64, len(rel))
        return dict(zip(ids.tolist(), (0.8 * r + 0.2 * self._priors(ids, now)).tolist()))

    def _scored_np(self, query: str, ids: set[int], k: int | None, now: float
                   ) -> tuple[dict[int, float], float]:
        """_relevance then _mixed, in numpy from the word index's arrays to the
        scores, with the same steps on the same numbers."""
        np = _meaning_mod._np
        got, lex, cut = self._words().top(query, k, ids, mask=self._live_mask(ids), arrays=True)
        top = float(lex.max()) if len(lex) else 0.0
        if top:
            rel, cut = lex / top, cut / top
        else:
            got, rel, cut = got[:0], lex[:0], 0.0
        if self.embed is not None:  # _by_meaning, on arrays
            sims = self._meaning().search(_embed_query(self.embed, query), ids)
            sims = {i: v for i, v in sims.items() if v > 0}
            if sims:
                hi, lo = max(sims.values()), min(sims.values())
                if len(sims) < 2:
                    lo = 0.0
                span, w = hi - lo, self.meaning_weight
                rel = (1 - w) * rel
                sid = np.fromiter(sims.keys(), np.int64, len(sims))
                add = np.array([w * ((v - lo) / span if span > 1e-9 else 1.0) for v in sims.values()])
                order = np.argsort(got, kind="stable")
                at = np.searchsorted(got[order], sid) if len(got) else np.zeros(len(sid), np.int64)
                found = np.zeros(len(sid), dtype=bool)
                if len(got):
                    ok = at < len(got)
                    found[ok] = got[order[at[ok]]] == sid[ok]
                rel = rel.copy()
                rel[order[at[found]]] += add[found]  # sims holds each id once
                got = np.concatenate((got, sid[~found]))
                rel = np.concatenate((rel, 0.0 + add[~found]))
        if not len(got):
            return {}, 0.0
        rel = np.minimum(rel, 1.0)
        keep = rel > 0
        got, rel = got[keep], rel[keep]
        return dict(zip(got.tolist(), (0.8 * rel + 0.2 * self._priors(got, now)).tolist())), cut

    def _priors(self, ids, now: float):
        """_prior for many notes at once (a numpy array of ids), to the last
        bit the same: the same steps on the same numbers."""
        s = self._strengths(ids, now)
        return s / (s + 1.0)

    def _strengths(self, ids, now: float):
        """Cortex._strength for many notes at once (a numpy array of ids), to
        the last bit the same."""
        np, cx = _meaning_mod._np, self._cx
        strength = np.frombuffer(cx._str, dtype=np.float64)
        s = strength[ids]
        if cx.half_life is not None:
            # the power is taken with the C library's pow (as _strength uses),
            # as numpy's may differ in the last bit
            decayed = _kernels.decayed(strength, np.frombuffer(cx._touch, dtype=np.float64),
                                       ids, now, cx.half_life)
            frozen = cx._frozen
            held = frozen() if frozen is not None else None
            if held:
                keep = np.isin(ids, np.fromiter(held, np.int64, len(held)))
                decayed = np.where(keep, s, decayed)
            s = decayed
        return s

    def _prior(self, nid: int, now: float) -> float:
        """How much a note counts before any words: its strength, 0..1."""
        s = self._cx._strength(nid, now)
        return s / (s + 1.0)

    def _rank(self, query, kind, subject, status, want, limit, spread=True,
              span: "_Span | None" = None) -> list[Hit]:
        ids = self._candidates(kind, subject, status)
        if span is not None:
            live = self._live_mask(ids)
            if live is not None and len(span) > 4096:
                # a wide span: the notes in it as a mask, not a set of each id
                ids = _Ids(live & span.mask(len(live)))
            else:
                ids = span.set() & ids  # set & set walks the smaller one, in C
        if not ids:
            return []
        now = self.clock()
        if query:
            # Score enough of the best word matches to be sure of the top
            # ``limit`` once strength is mixed in; widen only if that fails.
            exact = want or self.embed is not None or self.rerank is not None
            k = None if exact else max(4 * limit, 32)
            while True:
                if _meaning_mod._np is not None:
                    scored, cut = self._scored_np(query, ids, k, now)
                else:
                    rel, cut = self._relevance(query, ids, k)
                    scored = self._mixed(rel, now)
                picked = self._pick(scored, want, limit)
                if not cut:
                    break
                if len(picked) == limit and scored[picked[-1][0]] >= 0.8 * cut + 0.2:
                    break
                k = None if k * 4 >= len(ids) else k * 4
            if self.rerank is not None and scored and self._close_call(scored):
                picked = self._reranked(query, scored, want, limit)
            via: dict[int, int] = {}
            if spread:
                via, strong = self._spread(scored, picked, ids)
                if via:
                    picked = self._pick(scored, want, limit)
                    picked = self._see_also(picked, strong, scored, want, limit)
        else:
            picked = None
            if len(ids) > 20_000 and _meaning_mod._np is not None:
                # many notes and no words: rank them all at once by strength,
                # then score only the strongest few one by one
                few = self._strongest(ids, now, 4 * limit + 64)
                scored = {i: self._prior(i, now) for i in few}
                picked = self._pick(scored, want, limit)
                if len(picked) < limit:  # tags or repeats left too few: score them all
                    picked = None
            if picked is None:
                scored = {i: self._prior(i, now) for i in ids}
                picked = self._pick(scored, want, limit)
            via = {}
        return [self._hit(i, note, scored[i], now, via.get(i)) for i, note in picked]

    def _close_call(self, scored: dict[int, float]) -> bool:
        """Whether the best notes are close enough to ask the reranker: the
        best note leads the third best by less than rerank_gap."""
        gap = self.rerank_gap
        if gap is None or len(scored) < 3:
            return True
        top = heapq.nlargest(3, scored.values())
        return top[0] - top[2] < gap

    def _reranked(self, query: str, scored: dict[int, float], want, limit: int
                  ) -> list[tuple[int, Note]]:
        """Let the reranker reorder the best ``rerank_top`` notes. Their scores
        become 0.5..1 by its order; every other note's score is halved, so
        the reranked notes stay first and later steps keep that order."""
        top = self._pick(scored, want, max(limit, self.rerank_top))
        if len(top) < 2:
            return top[:limit]
        marks = list(self.rerank(query, [n.text for _, n in top]))
        hi, lo = max(marks), min(marks)
        span = (hi - lo) or 1.0
        mine = {i for i, _ in top}
        for i in scored:
            if i not in mine:
                scored[i] *= 0.5
        for (i, _), v in zip(top, marks):
            scored[i] = 0.5 + 0.5 * (v - lo) / span
        top.sort(key=lambda p: (-scored[p[0]], -p[0]))
        return top[:limit]

    def _spread(self, scored: dict[int, float], picked, ids: set[int]
                ) -> tuple[dict[int, int], dict[int, float]]:
        """Raise the notes linked to the picked ones, like activation spreading
        along a synapse: up to half the linking note's score, by link weight.
        Returns the notes a link raised with the note that raised each, and
        the strongest link to each."""
        links = self._cx._links
        if not links:
            return {}, {}
        via: dict[int, int] = {}
        strong: dict[int, float] = {}
        for seed, _ in picked:
            base = scored[seed]
            for nb, w in links.get(seed, {}).items():
                if nb == seed or nb not in ids:
                    continue
                bonus = SPREAD * base * min(w, 1.0)
                if bonus > scored.get(nb, 0.0):
                    scored[nb] = bonus
                    via[nb] = seed
                    strong[nb] = max(strong.get(nb, 0.0), w)
        return via, strong

    def _see_also(self, picked, strong, scored, want, limit) -> list[tuple[int, Note]]:
        """Keep room for strongly linked notes that word matches crowd out: up
        to a quarter of the places (at least one) go to notes linked by hand
        or used together in two or more episodes, weakest word matches out."""
        have = {i for i, _ in picked}
        texts = {_norm(n.text) for _, n in picked}
        room = max(1, limit // 4) - sum(1 for i in have if i in strong)
        if room <= 0:
            return picked
        extra = [(i, n) for i, n in self._pick({i: scored[i] for i, w in strong.items()
                                                if w >= SEE_ALSO and i not in have}, want, room)
                 if _norm(n.text) not in texts]
        if not extra:
            return picked
        keep = picked[:max(0, limit - len(extra))]
        return sorted(keep + extra, key=lambda p: -scored[p[0]])

    def _pick(self, scored: dict[int, float], want: list[str], limit: int) -> list[tuple[int, Note]]:
        """The best ``limit`` notes, one per text: copies of a text already
        picked are skipped, so every hit says something new."""
        out: list[tuple[int, Note]] = []
        seen: set[str] = set()
        key = lambda i: (-scored[i], -i)  # noqa: E731
        np = _meaning_mod._np
        n = 2 * limit + 8
        if np is not None and len(scored) > 4 * n:
            # the same order as the key: highest score first, then highest id
            ids = np.fromiter(scored.keys(), np.int64, len(scored))
            vals = np.fromiter(scored.values(), np.float64, len(scored))
            cut = np.partition(vals, len(vals) - n)[len(vals) - n]
            near = np.flatnonzero(vals >= cut)  # the best n, and any tied with the last
            order = near[np.lexsort((-ids[near], -vals[near]))][:n]
            first = ids[order].tolist()
        else:
            first = heapq.nsmallest(n, scored, key=key)

        def rest():
            have = set(first)
            return (i for i in sorted(scored, key=key) if i not in have)

        for order in (first, None):
            if order is None:
                order = rest()
            for i in order:
                note = self._val(i)
                if want and not set(want) <= note.tag_set():
                    continue
                t = _norm(note.text)
                if t in seen:
                    continue
                seen.add(t)
                out.append((i, note))
                if len(out) == limit:
                    return out
            if len(first) == len(scored):
                break
        return out

    def _live_mask(self, ids: set[int]):
        """The set of live notes as a numpy mask by id, kept (and kept up to
        date by new notes) while that set is, so a search need not build one.
        None for any other set, or without numpy."""
        np = _meaning_mod._np
        if type(ids) is _Ids:
            return ids.mask
        if np is None or self._live is None or ids is not self._live[1]:
            return None
        lm = self._lmask
        if lm is None or lm[0] is not ids:
            arr = np.fromiter(ids, np.int64, len(ids))
            mask = np.zeros(int(arr.max()) + 1 if len(arr) else 0, dtype=bool)
            mask[arr] = True
            self._lmask = lm = (ids, mask)  # holds the set, so its id cannot be reused
        return lm[1]

    def _relevance(self, query: str, ids: set[int], k: int | None = None
                   ) -> tuple[dict[int, float], float]:
        """Word match of the notes in ``ids``, 0..1, and a bound for notes left
        out (0 when every match is scored)."""
        lex, cut = self._words().top(query, k, ids, mask=self._live_mask(ids))
        top = max(lex.values(), default=0.0)
        rel = {i: s / top for i, s in lex.items()} if top else {}
        cut = cut / top if top else 0.0
        if self.embed is not None:
            rel = self._by_meaning(query, ids, rel)
        return {i: min(r, 1.0) for i, r in rel.items() if r > 0}, cut

    def _by_meaning(self, query: str, ids: set[int], rel: dict[int, float]) -> dict[int, float]:
        """Mix word matches with meaning matches: each note's place among the
        ``TOP`` nearest by meaning, scaled 0..1 like the word scores, counts
        for ``meaning_weight`` of its relevance, its word score for the rest."""
        sims = self._meaning().search(_embed_query(self.embed, query), ids)
        sims = {i: s for i, s in sims.items() if s > 0}
        if not sims:
            return rel
        hi, lo = max(sims.values()), min(sims.values())
        if len(sims) < 2:
            lo = 0.0
        span = hi - lo
        w = self.meaning_weight
        out = {i: (1 - w) * r for i, r in rel.items()}
        for i, s in sims.items():
            out[i] = out.get(i, 0.0) + w * ((s - lo) / span if span > 1e-9 else 1.0)
        return out

    def _timeline(self) -> tuple:
        """For questions about a past time: when each note's current version
        began (sorted), and every older version with the span it held for."""
        if self._then is None:
            cx = self._cx
            since = []
            past = []  # (start, end, id, note, words, length)
            for nid in self._ids():
                if nid in cx._history:
                    times = cx._times(nid)
                    since.append((times[-1], nid))
                    for v in range(1, len(times)):
                        n = self._note(nid, v)
                        t = note_terms(n)
                        past.append((times[v - 1], times[v], nid, n, t, sum(t.values())))
                else:
                    since.append((cx._enc[nid], nid))
            since.sort()
            self._then = ([t for t, _ in since], [i for _, i in since], past)
        return self._then

    def _recall_then(self, query, kind, subject, status, want, when, limit,
                     span: "_Span | None" = None) -> list[Hit]:
        self._fresh()
        starts, order_ids, past = self._timeline()
        # Notes whose current version began by then say now what they said then.
        later = order_ids[bisect.bisect_right(starts, when):]
        current = self._candidates(kind, subject, status)
        if later:
            current = current - set(later)
        if span is not None:
            span = span.set()
            current = current & span
            past = [p for p in past if p[2] in span]
        olds = {}  # id -> (note, words, length) of the version that held then
        for start, end, nid, n, t, length in past:
            if start <= when < end:
                if ((kind and n.kind != kind) or (subject and n.subject != subject)
                        or (status and n.status != status) or (not status and n.status in HIDDEN)):
                    continue
                olds[nid] = (n, t, length)
        if want:
            current = {i for i in current if set(want) <= self._val(i).tag_set()}
            olds = {i: o for i, o in olds.items() if set(want) <= o[0].tag_set()}
        if query:
            # Score as the index would have then: only the notes that held, as they read.
            idx = self._words()
            lens = idx.lens
            total = sum(lens[i] for i in current if i in lens) + sum(o[2] for o in olds.values())
            dfs = {}
            for w in set(words(query)):
                d = idx._list(w) or {}
                c = (sum(1 for i in d if i in current) if len(d) < len(current)
                     else sum(1 for i in current if i in d))
                dfs[w] = c + sum(1 for o in olds.values() if w in o[1])
            stats = (len(current) + len(olds), total, dfs)
            lex, _ = idx.top(query, limit, current, stats)
            weights, k0, kl = idx.weights(query, stats)
            for nid, (n, t, length) in olds.items():
                sc = sum(w * t[q] / (t[q] + k0 + kl * length) for q, w in weights.items() if q in t)
                if sc > 0:
                    lex[nid] = sc
            top = max(lex.values(), default=0.0)
            scored = {i: s / top for i, s in lex.items()} if top else {}
        else:
            scored = {i: 1.0 for i in current | set(olds)}
        out, seen = [], set()
        key = lambda i: (-scored[i], -i)  # noqa: E731
        first = heapq.nsmallest(2 * limit + 8, scored, key=key)
        rest = (i for i in sorted(scored, key=key)[len(first):]) if len(first) < len(scored) else ()
        for i in itertools.chain(first, rest):
            n = olds[i][0] if i in olds else self._val(i)
            t = _norm(n.text)
            if t in seen:
                continue
            seen.add(t)
            out.append(self._hit(i, n, scored[i]))
            if len(out) == limit:
                break
        return out

    def history(self, nid: int) -> list[dict[str, Any]]:
        """Each version of a note: when, and what it changed."""
        self._fresh()
        nid = self._check(nid)
        return [{"version": v.number, "at": _iso(v.at), "changed": v.changed, "before": v.before}
                for v in self._cx.history(nid)]

    def related(self, nid: int, *, limit: int = 5) -> list[Hit]:
        """Notes linked to this one or sharing its subject, kind or tags."""
        self._fresh()
        nid = self._check(nid)
        out = []
        for a in self._cx.associations(nid, top=None):
            if self._cx.pathway_of(a.ref).kind != self._kind:
                continue
            n = self._val(a.ref.id)
            if n.status in HIDDEN or a.weight < 0.15:
                continue
            out.append(self._hit(a.ref.id, n, min(a.weight, 1.0)))
            if len(out) == limit:
                break
        return out

    def briefing(self, subject: str | None = None, *, budget: int = 2000,
                 since: Any = None) -> str:
        """What a new session should know first, in at most ``budget`` characters.

        Rules and preferences come first, then pinned notes, open tasks,
        recent decisions, and the strongest other notes. With ``subject``, only notes about it
        are listed (its subject, ignoring case, or every word of it in the
        text), in the same order, and the header counts them; a short part of
        general rules and preferences follows if there is room (at most a
        quarter of the budget). Nothing is strengthened.

        With ``since`` (a time, such as :meth:`last_seen`), the header counts
        what changed after it and a section lists those notes, outdated ones
        included, right after the rules (at most a quarter of the budget).
        """
        self._fresh()
        now = self.clock()
        live = set(self._ids()) - self._where(status=one_of(*HIDDEN, "done"))
        if not live:
            return "No memories yet."
        rules = self._where(kind=one_of("rule", "preference")) & live
        strength = lambda i: self._cx._strength(i, now)  # noqa: E731
        changed = lambda i: self._cx._times(i)[-1]  # noqa: E731
        if subject:
            scope = self._about(subject) & live
            head = (f"Memory briefing for {subject}: {len(scope)} notes about it"
                    f" ({len(live)} in all).")
        else:
            scope = live
            head = f"Memory briefing: {len(live)} notes."
        mine = rules & scope
        pins = self._pins() & scope - mine
        tasks = (self._where(status="open") | self._where(kind="task")) & scope - mine - pins
        decisions = self._where(kind="decision") & scope - mine - pins - tasks
        rest = scope - mine - pins - tasks - decisions
        sections = [
            ("Rules and preferences", mine, strength, budget),
            ("Pinned", pins, strength, budget),
            ("Open tasks", tasks, changed, budget),
            ("Recent decisions", decisions, changed, budget),
            ("Other things to know", rest, strength, budget),
        ]
        if subject:
            if not scope:
                head = f"Memory briefing for {subject}: no notes about it yet ({len(live)} in all)."
            sections.append(("General rules and preferences", rules - scope, strength, budget // 4))
        lines, size, left, seen = [head], len(head), 0, set()
        if since is not None:
            ch = self.changes(since)
            if subject:
                about = self._about(subject)
                ch = Changes(ch.since, *([h for h in g if h.id in about]
                                         for g in (ch.added, ch.changed, ch.done, ch.outdated)),
                             ch.before)
            note_ = f" Since {_day(ch.since)}: {ch.counts()}."
            lines[0] += note_
            size += len(note_)
            title = f"Since {_day(ch.since)}"
            room = min(budget - size, budget // 4) - len(title) - 3
            block, used, hits = [f"\n{title}:"], 0, [*ch.added, *ch.changed, *ch.done, *ch.outdated]
            for h, line in zip(hits, ch.lines()):
                if len(line) + 1 > room - used:
                    left += 1
                    continue
                block.append(line)
                used += len(line) + 1
                if h.note.status not in HIDDEN:
                    seen.add(_norm(h.note.text))
            if len(block) > 1:
                lines.extend(block)
                size += len(title) + 3 + used
        for title, ids, key, cap in sections:
            if not ids:
                continue
            block = [f"\n{title}:"]
            room = min(budget - size, cap) - len(title) - 3
            used = 0
            many = (lambda a: self._strengths(a, now)) if key is strength else self._last_changed
            for n, i in enumerate(self._by_key(ids, key, many)):
                if room - used < 40:  # no room for another line: count the rest
                    left += len(ids) - n
                    break
                note = self._val(i)
                t = _norm(note.text)
                if t in seen:  # a copy of a line already shown
                    continue
                line = Hit(i, note, 0, 0, 0, changed(i), 0).line()
                if len(line) + 1 > room - used:
                    left += 1
                    continue
                seen.add(t)
                block.append(line)
                used += len(line) + 1
            if len(block) > 1:
                lines.extend(block)
                size += len(title) + 3 + used
        if left:
            lines.append(f"\n({left} more not shown. Use recall to find them.)")
        return "\n".join(lines)

    def _last_changed(self, ids):
        """Cortex._times(i)[-1] for a numpy array of ids: when each note last
        changed."""
        np, cx = _meaning_mod._np, self._cx
        out = np.frombuffer(cx._enc, dtype=np.float64)[ids]
        hist = cx._history
        if hist:
            if len(hist) < len(ids):
                keys = np.fromiter(hist, dtype=np.int64, count=len(hist))
                pos = np.flatnonzero(np.isin(ids, keys))
            else:
                pos = range(len(ids))
            for p in pos:
                kept = hist.get(int(ids[p]))
                if kept:
                    out[p] = (kept[-1] if type(kept) is list else kept)[0]
        return out

    @staticmethod
    def _by_key(ids: set[int], key: Any, many: Any = None) -> Iterator[int]:
        """``sorted(ids, key=lambda i: -key(i))``, given a piece at a time.

        With ``many`` (the same key for a numpy array of ids at once) and a
        big set, only the front of the order is sorted: the ``m`` biggest
        keys, ties included, are found with a partition, which is exactly
        the start of the full stable sort. If more is read, ``m`` grows."""
        np = _meaning_mod._np
        if many is None or np is None or len(ids) < 4096:
            yield from sorted(ids, key=lambda i: -key(i))
            return
        arr = np.fromiter(ids, dtype=np.int64, count=len(ids))
        neg = -np.asarray(many(arr), dtype=np.float64)
        done, m = 0, 64
        while True:
            if m >= len(arr):
                yield from arr[np.argsort(neg, kind="stable")][done:].tolist()
                return
            cut = np.partition(neg, m)[m]
            sel = np.flatnonzero(neg <= cut)  # every key at least the cut, in set order
            yield from arr[sel[np.argsort(neg[sel], kind="stable")]][done:].tolist()
            done, m = len(sel), m * 8

    def _about(self, subject: str) -> set[int]:
        """Notes about a subject: their subject is it (ignoring case), or
        their text has every word of it."""
        want = subject.strip().casefold()
        names = {v for v in self._subjects() if isinstance(v, str) and v.strip().casefold() == want}
        ids = self._where(subject=one_of(*names)) if names else set()
        terms = set(words(subject))
        if terms:
            idx = self._words()
            lists = [idx._list(w) or {} for w in terms]
            lists.sort(key=len)
            hits = set(lists[0])
            for d in lists[1:]:
                hits &= d.keys()
            ids |= hits
        return ids

    def _subjects(self) -> list[Any]:
        """Every subject a note has, each once."""
        out: list[Any] = []
        kname = self._kind
        for pid, p in self._cx._pathways.items():
            if p.kind == kname and p.fields and "subject" in p.fields:
                st = self._cx._stores.get(pid)
                if st is not None:
                    col = st.cols[p.fields.index("subject")]
                    free = set(col.free)
                    out.extend(v for c, v in enumerate(col.values) if c not in free)
        return out

    # ------------------------------------------------------------ branches
    @contextlib.contextmanager
    def session(self, *, prefer: str | None = None) -> Iterator["Mind"]:
        """Work in a branch and merge it back when the block ends.

        If the block raises, the branch is dropped. If both sides changed the
        same field of a note differently, :class:`engram.MergeConflict` is
        raised and nothing is merged, unless ``prefer`` is "ours" or "theirs".
        """
        branch = self.branch()
        yield branch
        self.merge(branch, prefer=prefer)

    def branch(self) -> "Mind":
        """A copy of this memory to change freely, such as notes for a plan
        that may not happen. It lives in this process only. Look at it with
        :meth:`diff`, then :meth:`merge` it back or just drop it."""
        self._fresh()
        out = Mind(None, half_life=self.half_life, embed=self.embed, clock=self.clock,
                   meaning_weight=self.meaning_weight, place=self.place, _cortex=self._cx.fork())
        if self._mvec is not None and self._mvec.token == self._cx._token:
            out._mvec = self._mvec.copy()  # the branch's notes start with the same vectors
            out._mvec.token, out._mvec.changes = out._cx._token, 0
        out._forked = self.clock()
        return out

    def diff(self, branch: "Mind") -> Changes:
        """What a branch from :meth:`branch` changed since it was made: its new
        notes (with the branch's ids), and the notes it changed, marked done
        or outdated, or forgot. ``since`` is when the branch was made."""
        self._fresh()
        d = self._cx.diff(branch._cx)
        now = self.clock()
        mine = lambda cx, e: cx.pathway_of(e).kind == self._kind  # noqa: E731
        added = [branch._hit(r.id, branch._val(r.id), 1.0, now) for r in d.added if mine(branch._cx, r.id)]
        forgotten = [self._hit(r.id, self._val(r.id), 1.0, now) for r in d.removed
                     if r.id in self._cx and mine(self._cx, r.id)]
        changed, done, outdated, before = [], [], [], {}
        for r, fields in d.changed.items():
            if not mine(branch._cx, r.id):
                continue
            note = branch._val(r.id)
            old = replace(note, **{f: was for f, (was, _) in fields.items()})
            before[r.id] = old
            hit = branch._hit(r.id, note, 1.0, now)
            if note.status in HIDDEN and old.status not in HIDDEN:
                outdated.append(hit)
            elif note.status == "done" and old.status != "done":
                done.append(hit)
            else:
                changed.append(hit)
        for group in (added, changed, done, outdated, forgotten):
            group.sort(key=lambda h: h.id)
        return Changes(branch._forked or now, added, changed, done, outdated, before,
                       forgotten)

    def merge(self, branch: "Mind", *, prefer: str | None = None) -> dict[int, int]:
        """Bring a branch's changes into this memory. Notes changed on both
        sides are merged field by field; the same field changed differently
        on both sides raises :class:`engram.MergeConflict` and changes
        nothing, unless ``prefer`` is "ours" (keep this memory's) or "theirs"
        (take the branch's). Returns the new id here of each note the branch
        added, by its id on the branch."""
        new_on_branch = [r.id for r in branch._cx.diff().added]
        with self._writing():
            d = self._cx.merge(branch._cx, prefer=prefer)
            self._stale = True
            self._pinned = None  # the branch may have pinned or unpinned notes
            self._mcx = None  # line the vectors up with every note again
        self._idlist = self._live = self._then = self._texts = None
        return {b: r.id for b, r in zip(new_on_branch, d.added)}


KEEP_KINDS = ("rule", "preference", "decision", "person")  # never faded by a sleep pass
LINK_RATE = 0.2  # link weight a pair gains each episode it is used together in
LINK_WINDOW = 16  # a note used in an episode links to this many notes used before it
LINK_RECALLED = 3  # how many of a recall's best word matches count as used
SPREAD = 0.5  # a fully linked note scores up to this share of the note linking it
WORDS_SAVE_ALWAYS = 50_000  # below this many notes, every batch saves the word index
HEAT_HALF_LIFE = 14 * 86400.0  # a topic's use counts half as much two weeks later
SAVE_VECTORS_EVERY = 4096  # while embedding many notes, save the vectors this often
SEE_ALSO = 0.4  # a link this strong (two episodes together, or by hand) keeps a place in recall


@dataclass
class _Episode:
    recent: list[int] = field(default_factory=list)
    pairs: set[tuple[int, int]] = field(default_factory=set)


_NUM = re.compile(r"\d+(?:[.,:/-]\d+)*")
_NOT = re.compile(r"\b(?:not|no|never|without|cannot|isn't|aren't|wasn't|weren't|don't|doesn't|didn't|won't|can't|shouldn't|wouldn't)\b|n't\b")
_DAYS = re.compile(r"\b(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:days?)?\b|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b|\b(?:today|tomorrow|yesterday)\b")


def _stem(word: str) -> str:
    """A rough stem, so "listings", "listing" and "listed" compare as one word."""
    got = _STEMS.get(word)
    if got is None:
        got = _stem_of(word)
        if len(_STEMS) < 200_000:  # words repeat a lot: each is worked out once
            _STEMS[word] = got
    return got


_STEMS: dict[str, str] = {}


def _stem_of(word: str) -> str:
    if word.endswith("es") and len(word) > 4 and word[:-2].endswith(("s", "x", "z", "ch", "sh")):
        word = word[:-2]
    elif word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for end in ("ing", "ed", "ly"):
        if word.endswith(end) and len(word) - len(end) >= 3:
            word = word[: -len(end)]
            break
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


# words often traded for each other when the same thing is said twice
_LIGHT = frozenset(_stem(w) for w in (
    "use used uses using make made makes call called name named kept keep keeps live lives "
    "would rather than also just very every always all each via hosted host handle handles "
    "does done like likes prefer prefers after before within during show shows so then now "
    "one ones should must need needs can could").split())
_LIGHT_WEIGHT = 0.25  # light words still count, a little
_IDENT = re.compile(r"[A-Za-z0-9]+(?:[_.][A-Za-z0-9]+)+")
_ANYWORD = re.compile(r"[^\W_]+")  # any script, as the word index reads it


def _gist(text: str) -> frozenset[str]:
    """The words two wordings of one memory are compared by. Names like
    read_csr or net.c stay whole, so read_csr and write_csr differ, and a
    word in capitals (AND, OR) is kept even where "and" would be skipped."""
    out: set[str] = set()
    if "_" in text or "." in text:  # only then can it hold a name like read_csr
        names = _IDENT.findall(text)
        if names:
            out.update(t.lower() for t in names)
            text = _IDENT.sub(" ", text)
    seen = _GIST_WORDS
    for word in _ANYWORD.findall(text):
        t = seen.get(word)
        if t is None:
            t = _gist_word(word)
            if len(seen) < 200_000:  # words repeat a lot: each is worked out once
                seen[word] = t
        if t:
            out.add(t)
    return frozenset(out)


_GIST_WORDS: dict[str, str] = {}  # word as written -> what it counts as ("" for none)


def _gist_word(word: str) -> str:
    low = word.lower() if word.isascii() else _fold(word)
    if low in _STOP and not (word.isupper() and len(word) > 1):
        return ""
    t = _stem(low)
    return t if len(t) > 1 else ""


def _likeness(a: frozenset[str], b: frozenset[str], w: dict[str, float],
              swaps: bool = False) -> float:
    """Share of weight two notes have in common, 0..1. Two kinds of pair
    score 0, being different facts rather than repeats: one that trades a
    meaningful word for another (each side has a word the other lacks, not
    both light), and one where only one side has a name (like read_csr or
    v2.1) rarer than any word they share, which makes it a narrower fact:
    "core.v was discussed" and "dep_earlier() in core.v was
    discussed". ``swaps=True`` scores them anyway."""
    only_a, only_b = a - b, b - a
    if only_a and only_b and not swaps and not (only_a <= _LIGHT and only_b <= _LIGHT):
        return 0.0
    both = a & b
    shared = sum(w[t] for t in sorted(both))
    if not shared:
        return 0.0
    if not swaps:
        names = [w[t] for t in only_a | only_b if _IDENT.fullmatch(t) or any(c.isdigit() for c in t)]
        if names and max(names) > max(w[t] for t in both):
            return 0.0  # the extra is a name rarer than anything shared: a narrower fact
    extra = sum(w[t] for t in sorted(only_a)) + sum(w[t] for t in sorted(only_b))
    if not (only_a and only_b):
        extra *= 0.5  # saying a little more is closer than saying something else
    return shared / (shared + extra)


_NEG = frozenset(_stem(w) for w in (
    "not no never without cannot isn aren wasn weren don doesn didn won shouldn wouldn "
    "anymore longer").split())


def _core(toks: frozenset[str]) -> frozenset[str]:
    """A note's gist without the details a correction usually changes:
    numbers, days and months, and words that say no."""
    return frozenset(t for t in toks if not (any(c.isdigit() for c in t) or t in _NEG
                                             or _DAYS.fullmatch(t)))


# Python adds floats with compensation from 3.12 on; the core adds the same way
_SUM_COMPENSATED = sys.version_info >= (3, 12)


def _u32(data: bytes) -> array:
    out = array("I")
    out.frombytes(data)
    return out


def _gists(texts: list[str]) -> Any:
    """The compiled core's gists of ``texts``, the same as :func:`_gist`. The
    core reads plain ASCII itself; any other text it is handed as the gist
    Python makes, since only Python folds accents and reads other scripts."""
    items: list = []
    digits: set[str] = set()
    for t in texts:
        if t.isascii():
            items.append(t)
        else:
            g = _gist(t)
            items.append(list(g))
            digits.update(w for w in g if not w.isascii() and any(c.isdigit() for c in w))
    return _kernels.Gists(items, _STOP, _LIGHT, _SUM_COMPENSATED, digits)


def _eligible(g: Any, skip: list[bool] | None) -> tuple[bytes, array]:
    """For the core's searches: which notes are compared (two or more words
    that are not light, and not skipped) and how many of those hold each word
    (whose weights are then set, as the Python versions work them out)."""
    heavy = _u32(g.heavy_counts())
    if skip is None:
        el = bytes(1 if h >= 2 else 0 for h in heavy)
    else:
        el = bytes(1 if h >= 2 and not sk else 0 for h, sk in zip(heavy, skip))
    dfa = _u32(g.doc_counts(el))
    n = el.count(1) or 1
    g.set_weights(array("d", [math.log(1 + n / c) * (_LIGHT_WEIGHT if t in _LIGHT else 1.0) if c else 0.0
                              for t, c in zip(g.vocab(), dfa)]))
    return el, dfa


CORRECTION = 0.6  # least likeness, outside a changed number, day or "not", for a correction
LIST_AT = 3  # a note trading a detail with this many others is one item of a list
TRADE = 0.5  # least share of weight kept when words are traded, for a correction


def _correction(a: frozenset[str], ka: tuple, na: Note, b: frozenset[str], kb: tuple, nb: Note,
                w: dict[str, float]) -> float:
    """How likely one note corrects the other, 0 when it does not: the same
    words but for a changed detail (numbers, days, "not") with at most one
    word around it, or the same details with one or two words traded for
    one or two others. Notes of other kinds or subjects are not compared."""
    if na.kind != nb.kind:
        return 0.0
    if na.subject and nb.subject and na.subject.casefold() != nb.subject.casefold():
        return 0.0
    sa, sb = _section(na.text)[0], _section(nb.text)[0]
    if sa is not None and sb is not None and sa != sb:
        return 0.0  # the same line under two headings: a template, not a change
    only_a, only_b = a - b - _LIGHT, b - a - _LIGHT
    if len(a & b - _LIGHT) < 2:
        return 0.0
    if ka != kb:
        if len(only_a) > 1 or len(only_b) > 1:
            return 0.0
    else:
        if not (1 <= len(only_a) <= 2 and 1 <= len(only_b) <= 2):
            return 0.0
        parts = lambda ts: {p for t in ts if _IDENT.fullmatch(t) for p in re.split(r"[_.]", t)}  # noqa: E731
        if parts(only_a) & parts(only_b):
            return 0.0  # read_csr and write_csr: two things, not one changed
        # the traded words are the detail: the rest must outweigh either side's
        shared = sum(w[t] for t in sorted(a & b))
        traded = max(sum(w[t] for t in sorted(a - b)), sum(w[t] for t in sorted(b - a)))
        score = shared / (shared + traded) if shared else 0.0
        return score if score >= TRADE else 0.0
    score = _likeness(a, b, w, swaps=True)
    return score if score >= CORRECTION else 0.0


_SECTION = re.compile(r"\[(?!\[)([^\[\]\n]{1,200})\]\s*")


def _section(text: str) -> tuple[str | None, str]:
    """A note's section label and the rest. Notes taken from documents often
    start with where they came from, like "[Handoff > Next steps] ...": the
    label says where the line sits, the rest says what it says. A note with
    no label has section None."""
    m = _SECTION.match(text)
    if not m:
        return None, text
    label = " ".join(m.group(1).casefold().split())
    return label, text[m.end():]


class _IndexWeights(dict):
    """Word weights for gist words, from the word index: rarer weighs more."""

    def __init__(self, idx: _Words) -> None:
        super().__init__()
        self.idx, self.n = idx, max(len(idx.lens), 1)

    def __missing__(self, t: str) -> float:
        terms = words(t) or [t]
        df = 0
        for x in terms:
            for v in (x, x + "e", x + "ing", x + "s", x + "ed"):
                df = max(df, len(self.idx._list(v) or ()))
        v = math.log(1 + self.n / max(df, 1)) * (_LIGHT_WEIGHT if t in _LIGHT else 1.0)
        self[t] = v
        return v


def _guard(text: str) -> tuple:
    """What two notes must agree on to be one memory: numbers, days and months,
    and whether they say no. Near repeats that differ here are different facts."""
    low = text.casefold().replace("\u2019", "'")
    return (tuple(sorted(set(_NUM.findall(low)))), tuple(sorted({d[:3] for d in _DAYS.findall(low)})),
            bool(_NOT.search(low)))


def _norm(text: str) -> str:
    """A note's text as compared for repeats: case and spacing ignored."""
    return " ".join(text.split()).casefold()


def _tags(tags: Iterable[str] | str) -> str:
    if isinstance(tags, str):
        tags = tags.replace(",", " ").split()
    return " ".join(sorted({t.strip().lower().lstrip("#") for t in tags if t.strip()}))


def _make(text, kind, subject, status, tags, source) -> Note:
    text = (text or "").strip()
    if not text:
        raise ValueError("a note needs text")
    return Note(text, (kind or "fact").strip().lower(), (subject or "").strip(),
                (status or "active").strip().lower(), _tags(tags), (source or "").strip())
