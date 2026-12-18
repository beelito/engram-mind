"""Meaning search: find notes by what they mean, not only by the words they share.

Engram does not ship a model. Give :class:`~engram.Mind` an ``embed``
function (text in, list of floats out) and recall mixes word matches with
meaning matches. This module has ready-made ``embed`` functions for common
local models, and keeps each note's vector in a file beside the store
(``<store>.vectors``), so notes are embedded once, not every time the store
is opened. A note is embedded again only when its text changes.

    from engram import Mind
    from engram.meaning import embedder

    mind = Mind("notes.engram", embed=embedder("fastembed"))
    mind.recall("why did the files get so big")

Ready-made embedders (each needs its own package or program; none is installed
by Engram):

``fastembed[:MODEL]``
    ``pip install fastembed``. Runs on the CPU, no PyTorch. Default model
    ``BAAI/bge-small-en-v1.5`` (about 70 MB, downloaded on first use).
``st[:MODEL]``
    ``pip install sentence-transformers``. Default ``all-MiniLM-L6-v2``.
``ollama[:MODEL][@URL]``
    A running `Ollama <https://ollama.com>`_ server. Default model
    ``nomic-embed-text`` at ``http://localhost:11434``. Needs no Python package.

Build every vector ahead of time (otherwise the first recall does it)::

    python -m engram.meaning notes.engram --embed fastembed
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
import sys
import weakref
import zlib
from array import array
from typing import Any, Callable, Iterable, Sequence

from . import _deep, _kernels

try:  # fast search when numpy is there; plain Python otherwise
    import numpy as _np
except ImportError:  # pragma: no cover - depends on the machine
    _np = None

__all__ = ["embedder", "from_spec", "fastembed", "sentence_transformers", "ollama", "Vectors", "name_of",
           "reranker", "reranker_from_spec", "fastembed_reranker"]

_MAGIC = b"ENGRAM-VECTORS 1\n"  # the first layout, still read
_MAGIC2 = b"ENGRAM-VECTORS 2\n"
TOP = 100  # meaning matches looked at per query
BATCH = 64  # notes embedded per call
DEEP_MIN = 50_000  # vectors before they move to a deep layer on disk (with numpy)
DEEP_FRESH = 0.1  # share of fresh or replaced rows that brings a consolidation
DIRECT = 2  # a filter that leaves more than this many times RESCORE deep rows has them narrowed by their gist first


def name_of(embed: Callable) -> str:
    """The model's name, to know whether saved vectors came from the same one."""
    name = getattr(embed, "name", None)
    if not name:
        name = "custom:" + getattr(embed, "__qualname__", type(embed).__qualname__)
    return str(name)


def fingerprint(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def _q8(v: array) -> tuple[array, float]:
    """A unit vector as 8-bit numbers and its scale (the largest number becomes
    +-127), rounded half to even as numpy's rint does."""
    top = max((abs(x) for x in v), default=0.0)
    scale = float(array("f", (top / 127.0 if top > 0 else 1.0,))[0])  # a 32-bit float, as kept
    if _np is not None:
        q = _np.clip(_np.rint(_np.frombuffer(v, dtype=_np.float32) / _np.float32(scale)), -127, 127)
        return array("b", q.astype(_np.int8).tobytes()), scale
    return array("b", (max(-127, min(127, round(x / scale))) for x in v)), scale


def _unit(vec: Sequence[float]) -> array:
    v = array("f", (float(x) for x in vec))
    n = math.sqrt(sum(x * x for x in v))
    if n:
        for i in range(len(v)):
            v[i] /= n
    return v


class Vectors:
    """One unit vector per note, for the text it holds now.

    Two layers, like a brain's: the **fresh** layer holds vectors written
    lately, in memory, one block of 32-bit floats searched in full; the
    **deep** layer holds the rest on disk, sorted into topics, with only a
    48-byte gist of each kept in memory (see :mod:`engram._deep`). A save
    appends what changed; once the fresh layer grows past a share of the
    whole (or the store passes DEEP_MIN notes), the save consolidates both
    into a new deep layer, as sleep moves the day's memories into long-term
    store. Small stores never get a deep layer: every vector stays in
    memory, searched in full. Both in memory and on disk each number is
    kept in one byte, with one scale per vector (8-bit: a quarter of 32-bit
    floats; scores move by about 0.001)."""

    def __init__(self, model: str, token: str | None = None) -> None:
        self.model = model
        self.token = token  # the store these belong to
        self.dim: int | None = None
        self.changes = 0
        self._row: dict[int, int] = {}  # note id -> its row (fresh layer)
        self._ids = array("q")  # row -> note id
        self._fps = array("I")  # row -> text fingerprint
        self._flat = array("b")  # every row's numbers, 8-bit, one row after another
        self._scale = array("f")  # row -> its scale: the row is _flat's numbers times it
        self._shared = False  # the rows belong to another set: copy them before changing them
        self._owner: "Vectors | None" = None  # that set, while shared
        self._kids: list = []  # weak references to copies sharing these rows
        self._file: str | None = None  # the file these match, but for what is pending
        self._pending: set[int] = set()  # ids put or dropped since that file was written
        self._dead = 0  # rows in that file that later rows replaced or dropped
        self._live_on_disk = 0
        self._deep: Any = None  # the deep layer (_deep.Deep), or None
        self._alive: Any = None  # deep row -> still this note's vector (numpy bools)
        self._dlive = 0  # deep rows alive
        self.heat: dict[str, dict[int, list[float]]] = {}  # place -> topic -> [heat, when]
        self.heat_changed = False

    @property
    def by(self) -> Any:
        """The notes that have a vector (as keys)."""
        if self._deep is None:
            return self._row
        return _Have(self)

    def __len__(self) -> int:
        return len(self._row) + self._dlive

    def copy(self) -> "Vectors":
        """A copy that shares the rows until either side changes them."""
        owner = self._owner if self._shared else self
        out = Vectors(self.model, self.token)
        out.dim, out._row, out._ids, out._fps, out._flat = self.dim, self._row, self._ids, self._fps, self._flat
        out._scale = self._scale
        out._deep, out._alive, out._dlive = self._deep, self._alive, self._dlive
        out.heat = {p: {t: list(h) for t, h in got.items()} for p, got in self.heat.items()}
        out._shared, out._owner = True, owner
        owner._kids.append(weakref.ref(out))
        return out

    def _own(self) -> None:
        """Before a change: a copy takes rows of its own; the owner first
        hands its rows to every copy still sharing them."""
        if self._shared:
            self._row, self._ids = dict(self._row), array("q", self._ids)
            self._fps, self._flat = array("I", self._fps), array("b", self._flat)
            self._scale = array("f", self._scale)
            if self._alive is not None:
                self._alive = self._alive.copy()
            self._shared, self._owner = False, None
            return
        for ref in self._kids:
            kid = ref()
            if kid is not None and kid._shared and kid._owner is self:
                kid._own()
        self._kids = []

    def _deep_row(self, nid: int) -> int:
        """The note's row in the deep layer, or -1 (none, or replaced since)."""
        deep = self._deep
        if deep is None:
            return -1
        r = deep.row(nid)
        return r if r >= 0 and self._alive[r] else -1

    def has(self, nid: int, text: str) -> bool:
        r = self._row.get(nid)
        if r is not None:
            return self._fps[r] == fingerprint(text)
        r = self._deep_row(nid)
        return r >= 0 and int(self._deep.fps[r]) == fingerprint(text)

    def vector(self, nid: int) -> array:
        r, d = self._row.get(nid), self.dim or 0
        if r is None:
            dr = self._deep_row(nid)
            if dr < 0:
                raise KeyError(nid)
            return array("f", self._deep.vectors(_np.array([dr]))[0].tobytes())
        s = self._scale[r]
        return array("f", (x * s for x in self._flat[r * d:(r + 1) * d]))

    def _rows_f32(self, rows: Any) -> Any:
        """Some fresh rows' vectors as a numpy matrix of 32-bit floats."""
        np, d = _np, self.dim or 0
        rows = np.asarray(rows, dtype=np.int64)
        mat = np.frombuffer(self._flat, dtype=np.int8).reshape(-1, d) if d else np.zeros((0, 0), np.int8)
        scale = np.frombuffer(self._scale, dtype=np.float32)
        return mat[rows].astype(np.float32) * scale[rows][:, None]

    def _kill_deep(self, nid: int) -> bool:
        r = self._deep_row(nid)
        if r < 0:
            return False
        self._alive[r] = False
        self._dlive -= 1
        return True

    def put(self, nid: int, text: str, vec: Sequence[float]) -> None:
        v = _unit(vec)
        if self.dim is None:
            self.dim = len(v)
        elif len(v) != self.dim:
            raise ValueError(f"the embedder gave {len(v)} numbers, earlier vectors have {self.dim}")
        self._own()
        self._kill_deep(nid)  # a newer vector: it moves to the fresh layer
        fp, r, d = fingerprint(text), self._row.get(nid), self.dim
        q, sc = _q8(v)
        if r is None:
            self._row[nid] = len(self._ids)
            self._ids.append(nid)
            self._fps.append(fp)
            self._flat.extend(q)
            self._scale.append(sc)
        else:
            self._fps[r] = fp
            self._flat[r * d:(r + 1) * d] = q
            self._scale[r] = sc
        self._pending.add(nid)
        self.changes += 1

    def drop(self, nid: int) -> None:
        if nid not in self._row:
            if self._deep is not None and self._deep_row(nid) >= 0:
                self._own()
                self._kill_deep(nid)
                self._pending.add(nid)
                self.changes += 1
            return
        self._own()
        r, d = self._row.pop(nid), self.dim or 0
        last = len(self._ids) - 1
        if r != last:  # the last row moves into the hole
            moved = self._ids[last]
            self._ids[r], self._fps[r] = moved, self._fps[last]
            self._flat[r * d:(r + 1) * d] = self._flat[last * d:(last + 1) * d]
            self._scale[r] = self._scale[last]
            self._row[moved] = r
        del self._ids[last], self._fps[last], self._scale[last]
        del self._flat[last * d:]
        self._pending.add(nid)
        self.changes += 1

    def search(self, query: Sequence[float], among: set[int] | None = None,
               top: int = TOP) -> dict[int, float]:
        """Cosine similarity of the ``top`` nearest notes (in ``among``)."""
        if not self._row and not self._dlive:
            return {}
        q = _unit(query)
        if self.dim is not None and len(q) != self.dim:
            raise ValueError(f"the query vector has {len(q)} numbers, notes have {self.dim}")
        if self._deep is not None:
            return self._search_deep(q, among, top)
        if _np is not None:
            return self._search_np(q, among, top)
        d, flat, row, scale = self.dim or 0, self._flat, self._row, self._scale
        out = []
        for nid in (row if among is None else among):
            r = row.get(nid)
            if r is not None:
                out.append((sum(a * b for a, b in zip(q, flat[r * d:(r + 1) * d])) * scale[r], nid))
        out.sort(reverse=True)
        return {nid: s for s, nid in out[:top]}

    def _search_np(self, q: array, among: set[int] | None, top: int) -> dict[int, float]:
        np, n, d = _np, len(self._ids), self.dim or 0
        mat = np.frombuffer(self._flat, dtype=np.int8)  # views: nothing is copied
        scale = np.frombuffer(self._scale, dtype=np.float32)
        qv = np.frombuffer(q, dtype=np.float32)
        ids = np.frombuffer(self._ids, dtype=np.int64)
        try:
            if among is not None and len(among) < n // 2:
                rows = np.fromiter((r for r in map(self._row.get, among) if r is not None), dtype=np.int64)
                if not len(rows):
                    return {}
                # few notes to look at: read just their rows; many: score all, then keep theirs
                sims = (_kernels.dot_q8(mat, d, scale, qv, rows) if len(rows) <= 20_000
                        else _kernels.dot_q8(mat, d, scale, qv)[rows])
                k = min(top, len(rows))
                pick = np.argpartition(-sims, k - 1)[:k]
                return {int(ids[rows[j]]): float(sims[j]) for j in pick}
            sims = _kernels.dot_q8(mat, d, scale, qv)
            want = min(top, n)
            k = want if among is None else min(n, 2 * want + 16)
            while True:  # take the best k, and more while too many of them are left out
                pick = np.argpartition(-sims, k - 1)[:k] if k < n else np.arange(n)
                out = {}
                for j in pick[np.argsort(-sims[pick])]:
                    nid = int(ids[j])
                    if among is None or nid in among:
                        out[nid] = float(sims[j])
                        if len(out) == want:
                            return out
                if k >= n:
                    return out
                k = min(n, k * 4)
        finally:
            del mat, scale, ids  # let go of the blocks so they can grow again

    def _search_deep(self, q: array, among: set[int] | None, top: int) -> dict[int, float]:
        """Both layers: the fresh one in full, the deep one by its gist (every
        note's), then the best few thousand read from disk and scored
        exactly."""
        np, deep = _np, self._deep
        qv = np.frombuffer(q, dtype=np.float32)
        got = self._search_np(q, among, top) if self._row else {}
        alive = None if self._dlive == deep.n else self._alive
        if among is not None and len(among) < deep.n // 2:
            ids = np.fromiter(among, np.int64, len(among))
            ids = ids[(ids >= 0) & (ids < len(deep.where))]
            rows = deep.where[ids]
            rows = rows[rows >= 0]
            if alive is not None:
                rows = rows[alive[rows]]
            rows.sort()
            want = max(_deep.RESCORE, 20 * top)
            if len(rows) > DIRECT * want:  # many: narrow them by their gist first
                rows = rows[deep.nearest(deep.distances(qv, rows), want, None)]
            if not len(rows):
                return got
            keep = None
        else:
            want = max(_deep.RESCORE, 20 * top)
            if among is not None:  # most notes: take more, as some are left out
                want = int(want * deep.n / max(1, len(among))) + want // 4
            rows = deep.nearest_all(qv, want, alive)
            keep = among
        sims = deep.scores(rows, qv)
        order = np.argsort(-sims, kind="stable")
        ids = deep.ids
        out = got
        need, used = top, []
        for j in order.tolist():
            nid = int(ids[rows[j]])
            if keep is not None and nid not in keep:
                continue
            out[nid] = float(sims[j])
            used.append(int(rows[j]))
            if len(used) >= need:
                break
        deep.held(np.array(used, dtype=np.int64))
        if len(out) > top:
            out = dict(sorted(out.items(), key=lambda kv: -kv[1])[:top])
        return out

    def topics_of(self, nids: Iterable[int]) -> list[int]:
        """The topic of each note (-1 for none): its deep topic, or for a
        fresh note the topic whose centre is nearest."""
        deep = self._deep
        if deep is None:
            return [-1 for _ in nids]
        out = []
        for nid in nids:
            r = deep.row(nid)
            if r >= 0 and self._alive[r]:
                out.append(deep.topic(r))
            elif nid in self._row:
                v = _np.frombuffer(self.vector(nid), dtype=_np.float32)
                out.append(int(_np.argmax(deep.cent @ v)))
            else:
                out.append(-1)
        return out

    # --------------------------------------------------------------- heat
    def warm_up(self, place: str, now: float, half_life: float, top: int = 4,
                hint: Sequence[float] | None = None) -> list[int]:
        """Read ahead the topics a place uses most (and, with a hint vector,
        the topics nearest it). Returns them."""
        deep = self._deep
        if deep is None:
            return []
        got = self.heat.get(place, {})
        ranked = sorted(got, key=lambda t: -_faded(got[t], now, half_life))[:top]
        if hint is not None:
            hv = _np.frombuffer(_unit(hint), dtype=_np.float32)
            near = _np.argsort(-(deep.cent @ hv))[:top].tolist()
            ranked = near + [t for t in ranked if t not in near]
        deep.warm(ranked)
        return ranked

    def heat_up(self, place: str, topics: Iterable[int], now: float, half_life: float,
                amount: float = 1.0) -> None:
        """Count a use of some topics in a place; older uses fade."""
        got = self.heat.setdefault(place, {})
        for t in set(topics):
            if t < 0:
                continue
            h = got.get(t)
            got[t] = [(_faded(h, now, half_life) if h else 0.0) + amount, now]
        if len(got) > 256:  # keep the warmest
            for t in sorted(got, key=lambda t: _faded(got[t], now, half_life))[:len(got) - 256]:
                del got[t]
        self.heat_changed = True

    def hot(self, place: str, now: float, half_life: float, top: int = 8) -> list[tuple[int, float]]:
        got = self.heat.get(place, {})
        out = sorted(((t, _faded(h, now, half_life)) for t, h in got.items()), key=lambda x: -x[1])
        return out[:top]

    def topic_count(self) -> int:
        return 0 if self._deep is None else self._deep.k

    # --------------------------------------------------------------- disk
    def save(self, path: str) -> None:
        """Keep the vectors beside the store. Only what changed since the last
        save is appended; the file is written whole (to a temporary file
        first) when it is new, belongs to another set, or holds more replaced
        rows than live ones. A large set is written as a deep layer, and
        written again (consolidated) once the fresh layer outgrows a share of
        it."""
        dim = self.dim or 0
        if self.heat_changed:
            self._save_heat(path)
        live = len(self)
        if (_np is not None and dim and live >= DEEP_MIN
                and (self._deep is None or self._file != path
                     or len(self._row) + (self._deep.n - self._dlive) > DEEP_FRESH * live
                     or _head_of(path) != (self.model, self.token, dim))):
            self._consolidate(path)
            return
        if (self._file == path and dim and self._dead + len(self._pending) <= self._live_on_disk
                and _head_of(path) == (self.model, self.token, dim)):
            put = [nid for nid in self._pending if nid in self._row]
            gone = [nid for nid in self._pending if nid not in self._row and self._deep_row(nid) < 0]
            data = b""
            if put:
                rows = [self._row[nid] for nid in put]
                data += _chunk_put(put, [self._fps[r] for r in rows],
                                   [self._flat[r * dim:(r + 1) * dim] for r in rows],
                                   [self._scale[r] for r in rows], dim)
            if gone:
                data += b"D" + struct.pack("<I", len(gone)) + array("q", gone).tobytes()
            if data:
                fd = os.open(path, os.O_WRONLY | os.O_APPEND)
                try:
                    os.write(fd, data)  # one write: another process appending cannot split it
                finally:
                    os.close(fd)
            self._dead += len(self._pending)
            self._live_on_disk = live
        elif self._deep is not None:  # a deep layer, but not this file: write it whole
            self._consolidate(path)
            return
        else:
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                f.write(_MAGIC2 + json.dumps({"model": self.model, "token": self.token, "dim": dim}).encode() + b"\n")
                step = 65536
                for a in range(0, len(self._ids), step):
                    b = min(a + step, len(self._ids))
                    f.write(_chunk_put(self._ids[a:b], self._fps[a:b], self._flat[a * dim:b * dim],
                                       self._scale[a:b], dim))
            os.replace(tmp, path)
            self._dead, self._live_on_disk = 0, len(self._row)
        self._file, self._pending, self.changes = path, set(), 0

    def _consolidate(self, path: str) -> None:
        """Write both layers as one new deep layer, sorted into topics, and
        read it back in place: the fresh layer empties."""
        np, dim = _np, self.dim or 0
        self._own()  # copies sharing these rows take their own first
        deep = self._deep
        drows = np.flatnonzero(self._alive) if deep is not None else np.zeros(0, np.int64)
        fids = np.frombuffer(self._ids, dtype=np.int64) if len(self._ids) else np.zeros(0, np.int64)
        fq8 = (np.frombuffer(self._flat, dtype=np.int8).reshape(-1, dim)
               if len(self._ids) else np.zeros((0, dim), np.int8))
        fscale = np.frombuffer(self._scale, dtype=np.float32) if len(self._ids) else np.zeros(0, np.float32)
        nd = len(drows)
        ids = np.concatenate([deep.ids[drows] if deep is not None else np.zeros(0, np.int64), fids])
        fps = np.concatenate([deep.fps[drows].astype(np.uint32) if deep is not None else np.zeros(0, np.uint32),
                              np.frombuffer(self._fps, dtype=np.uint32) if len(self._fps) else
                              np.zeros(0, np.uint32)])
        n = len(ids)

        def rows_of(sel: Any) -> Any:
            """Vectors of some of the combined rows (deep ones first)."""
            sel = np.asarray(sel)
            out = np.empty((len(sel), dim), np.float32)
            d = sel < nd
            if d.any():
                src = drows[sel[d]]
                o = np.argsort(src, kind="stable")  # read the file in order
                part = np.empty((len(src), dim), np.float32)
                part[o] = deep.vectors(src[o])
                out[d] = part
            if (~d).any():
                f = sel[~d] - nd
                out[~d] = fq8[f].astype(np.float32) * fscale[f][:, None]
            return out

        rng = np.random.default_rng(len(ids))
        k = _deep.topics_for(n)
        sample = rows_of(np.sort(rng.choice(n, min(n, max(64 * k, 65536)), replace=False)))
        start = deep.cent if deep is not None and deep.k == k else None
        cent = _deep.train(sample, k, start=start, rounds=3 if start is not None else 10)
        labels = np.empty(n, np.int32)
        for a in range(0, n, 65536):
            labels[a:a + 65536] = _deep.assign(cent, rows_of(np.arange(a, min(n, a + 65536))))
        if deep is not None and self.heat:  # each new topic takes the heat of the old one nearest it
            near = np.argmax(cent @ deep.cent.T, axis=1)
            back: dict[int, list[int]] = {}
            for new, old in enumerate(near.tolist()):
                back.setdefault(old, []).append(new)
            for place, got in self.heat.items():
                moved: dict[int, list[float]] = {}
                for old, h in got.items():
                    for new in back.get(old, []):
                        if new not in moved or moved[new][0] < h[0]:
                            moved[new] = list(h)
                self.heat[place] = moved
            self.heat_changed = True
        head = {"model": self.model, "token": self.token, "dim": dim}
        tmp = _deep.write(path, head, cent, labels, ids, fps, rows_of)
        del sample, fq8, fscale, rows_of, drows
        self._deep, self._alive = None, None  # let go of the old file before it is replaced
        if deep is not None and not any(k() is not None and k()._deep is deep for k in self._kids):
            deep.release()
        del deep
        try:
            os.replace(tmp, path)
        except OSError:
            os.remove(tmp)
            raise
        self._row, self._ids, self._fps, self._flat = {}, array("q"), array("I"), array("b")
        self._scale = array("f")
        self._attach(path)
        self._file, self._pending, self.changes = path, set(), 0
        self._dead, self._live_on_disk = 0, len(self)
        if self.heat_changed:
            self._save_heat(path)

    def _attach(self, path: str) -> bool:
        """Read a deep file in place (its appended changes are read by load)."""
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        got = _deep.head_of(mm)
        if got is None:
            mm.close()
            return False
        head, _end = got
        self._deep = _deep.Deep(mm, head)
        self._alive = _np.ones(self._deep.n, dtype=bool)
        self._dlive = self._deep.n
        return True

    def _save_heat(self, path: str) -> None:
        tmp = f"{path}.heat.{os.getpid()}.tmp"
        try:
            with open(tmp, "w") as f:
                json.dump({"token": self.token, "heat": {p: {str(t): h for t, h in got.items()}
                                                          for p, got in self.heat.items()}}, f)
            os.replace(tmp, path + ".heat")
            self.heat_changed = False
        except OSError:
            pass

    def _load_heat(self, path: str) -> None:
        try:
            with open(path + ".heat") as f:
                got = json.load(f)
        except (OSError, ValueError):
            return
        if got.get("token") != self.token:
            return
        self.heat = {p: {int(t): list(h) for t, h in d.items()} for p, d in got.get("heat", {}).items()}

    @classmethod
    def load(cls, path: str, model: str, token: str | None) -> "Vectors | None":
        """The saved vectors, or None when there are none, or they came from
        another model or another store."""
        try:
            with open(path, "rb") as f:
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)  # read in place, not into memory
        except (OSError, ValueError):  # missing, or empty
            return None
        try:
            if data[:len(_MAGIC)] == _MAGIC:
                return cls._load_v1(data, model, token)
            if _deep.is_deep(data):
                return cls._load_v3(data, path, model, token)
            if data[:len(_MAGIC2)] != _MAGIC2:
                return None
            at = data.find(b"\n", len(_MAGIC2)) + 1
            if not at:
                return None
            head = json.loads(data[len(_MAGIC2):at])
            if head.get("model") != model or head.get("token") != token:
                return None
            out = cls(model, token)
            dim = int(head["dim"]) or None
            out.dim = dim
            out._read(memoryview(data), at, dim or 0)
            out._file, out._live_on_disk = path, len(out._row)
            out._load_heat(path)
            return out
        except (ValueError, KeyError, struct.error):
            return None

    @classmethod
    def _load_v3(cls, data: mmap.mmap, path: str, model: str, token: str | None) -> "Vectors | None":
        head, end = _deep.head_of(data)
        if head.get("model") != model or head.get("token") != token:
            return None
        out = cls(model, token)
        dim = int(head["dim"]) or None
        out.dim = dim
        if _np is None:  # no numpy: every vector in memory, as before
            out._fresh_from_deep(data, head)
        else:
            out._deep = _deep.Deep(data, head)
            out._alive = _np.ones(out._deep.n, dtype=bool)
            out._dlive = out._deep.n
        if end < len(data):
            out._read(memoryview(data), end, dim or 0, deep=True)
        out._file, out._live_on_disk = path, len(out)
        out._dead = 0 if out._deep is None else out._deep.n - out._dlive
        out._load_heat(path)
        return out

    def _fresh_from_deep(self, data: Any, head: dict) -> None:
        """A deep file read whole into the fresh layer (no numpy)."""
        n, dim, off = head["n"], head["dim"], head["at"]
        ids, fps = array("q"), array("I")
        ids.frombytes(data[off["ids"]:off["ids"] + 8 * n])
        fps.frombytes(data[off["fps"]:off["fps"] + 4 * n])
        if sys.byteorder != "little":
            ids.byteswap()
            fps.byteswap()
        if "q8" in off:
            self._take(ids, fps, (memoryview(data)[off["scale"]:off["scale"] + 4 * n],
                                  memoryview(data)[off["q8"]:off["q8"] + n * dim]), None, dim)
        else:
            self._take(ids, fps, memoryview(data)[off["half"]:off["half"] + 2 * n * dim], None, dim)

    def _read(self, data: memoryview, at: int, dim: int, deep: bool = False) -> None:
        """Read the chunks after the header. A chunk cut short at the end (a
        save that stopped part way) is left out. With ``deep``, they follow a
        deep layer: a note they put or drop is no longer the deep one."""
        chunks = []  # (ids, fps, vector bytes) as read
        last: dict[int, tuple[int, int]] | None = {} if deep else None  # note id -> (chunk, place), once a later chunk overrides
        touched: set[int] = set()
        rows = 0
        while at < len(data):
            kind = bytes(data[at:at + 1])
            if at + 5 > len(data):
                break
            (count,) = struct.unpack_from("<I", data, at + 1)
            at += 5
            if kind == b"P":
                size = count * (12 + 2 * dim)
                if at + size > len(data):
                    break
                ids, fps = array("q"), array("I")
                ids.frombytes(data[at:at + 8 * count])
                fps.frombytes(data[at + 8 * count:at + 12 * count])
                if sys.byteorder != "little":
                    ids.byteswap()
                    fps.byteswap()
                vecs = data[at + 12 * count:at + size]
                at += size
                if last is None and rows and any(i in self._row for i in ids):
                    last = {nid: (c, k) for c, (cids, _, _) in enumerate(chunks) for k, nid in enumerate(cids)}
                if deep:
                    touched.update(ids)
                if last is not None:
                    for k, nid in enumerate(ids):
                        last[nid] = (len(chunks), k)
                else:
                    for k, nid in enumerate(ids):
                        self._row[nid] = rows + k
                rows += count
                chunks.append((ids, fps, vecs))
            elif kind == b"Q":  # 8-bit rows: ids, fingerprints, scales, then a byte a number
                size = count * (16 + dim)
                if at + size > len(data):
                    break
                ids, fps = array("q"), array("I")
                ids.frombytes(data[at:at + 8 * count])
                fps.frombytes(data[at + 8 * count:at + 12 * count])
                if sys.byteorder != "little":
                    ids.byteswap()
                    fps.byteswap()
                vecs = (data[at + 12 * count:at + 16 * count], data[at + 16 * count:at + size])
                at += size
                if last is None and rows and any(i in self._row for i in ids):
                    last = {nid: (c, k) for c, (cids, _, _) in enumerate(chunks) for k, nid in enumerate(cids)}
                if deep:
                    touched.update(ids)
                if last is not None:
                    for k, nid in enumerate(ids):
                        last[nid] = (len(chunks), k)
                else:
                    for k, nid in enumerate(ids):
                        self._row[nid] = rows + k
                rows += count
                chunks.append((ids, fps, vecs))
            elif kind == b"D":
                if at + 8 * count > len(data):
                    break
                gone = array("q")
                gone.frombytes(data[at:at + 8 * count])
                if sys.byteorder != "little":
                    gone.byteswap()
                at += 8 * count
                if last is None:
                    last = {nid: (c, k) for c, (cids, _, _) in enumerate(chunks) for k, nid in enumerate(cids)}
                for nid in gone:
                    last.pop(nid, None)
                if deep:
                    touched.update(gone)
            else:
                raise ValueError("damaged vector file")
        self._row = {}
        for nid in touched:
            self._kill_deep(nid)
        if last is None:  # nothing replaced or dropped: every row, in order
            for c, (ids, fps, vecs) in enumerate(chunks):
                self._take(ids, fps, vecs, None, dim)
            return
        picks: dict[int, list[int]] = {}
        for nid, (c, k) in last.items():
            picks.setdefault(c, []).append(k)
        for c, ks in sorted(picks.items()):
            ks.sort()
            ids, fps, vecs = chunks[c]
            self._take(ids, fps, vecs, ks, dim)

    def _take(self, ids: array, fps: array, vecs: memoryview, ks: list[int] | None, dim: int) -> None:
        """Add rows of one chunk: all of them, or the places ``ks``."""
        base = len(self._ids)
        if ks is None:
            ks_ids, ks_fps = ids, fps
        else:
            ks_ids, ks_fps = array("q", (ids[k] for k in ks)), array("I", (fps[k] for k in ks))
        self._ids.extend(ks_ids)
        self._fps.extend(ks_fps)
        for k, nid in enumerate(ks_ids):
            self._row[nid] = base + k
        if not dim:
            return
        picks = range(len(ids)) if ks is None else ks
        if isinstance(vecs, tuple):  # 8-bit rows (a Q chunk, or a deep file): taken as they are
            scales, q8 = vecs
            sc = array("f")
            sc.frombytes(scales)
            if sys.byteorder != "little":
                sc.byteswap()
            if ks is None:
                self._scale.extend(sc)
                self._flat.frombytes(q8)
                return
            self._scale.extend(sc[k] for k in ks)
            for k in ks:
                self._flat.frombytes(q8[k * dim:(k + 1) * dim])
            return
        if _np is not None:  # 16-bit floats (an older file): made 8-bit
            half = _np.frombuffer(vecs, dtype="<f2").reshape(-1, dim)
            pick = None if ks is None else _np.asarray(ks, dtype=_np.int64)
            step = 65536
            n = len(half) if pick is None else len(pick)
            for a in range(0, n, step):  # a piece at a time, to keep the peak low
                part = half[a:a + step] if pick is None else half[pick[a:a + step]]
                q8, sc = _deep.quantize(part.astype(_np.float32))
                self._flat.frombytes(q8.tobytes())
                self._scale.frombytes(sc.astype(_np.float32).tobytes())
            del half
            return
        unpack = struct.Struct(f"<{dim}e").unpack_from
        for k in picks:
            q, sc = _q8(array("f", unpack(vecs, 2 * dim * k)))
            self._flat.extend(q)
            self._scale.append(sc)

    @classmethod
    def _load_v1(cls, data: bytes, model: str, token: str | None) -> "Vectors | None":
        """The first file layout: a header line, then id, fingerprint and
        32-bit floats for each note. Saved again in the new layout next time."""
        at = data.find(b"\n", len(_MAGIC)) + 1
        head = json.loads(data[len(_MAGIC):at])
        if head.get("model") != model or head.get("token") != token:
            return None
        out = cls(model, token)
        dim = int(head["dim"]) or None
        out.dim = dim
        size = 4 * (dim or 0)
        for _ in range(int(head["count"])):
            nid, fp = struct.unpack_from("<qI", data, at)
            v = array("f")
            v.frombytes(data[at + 12:at + 12 + size])
            if len(v) * 4 != size:
                raise ValueError("cut short")
            if sys.byteorder != "little":
                v.byteswap()
            at += 12 + size
            out._row[nid] = len(out._ids)
            out._ids.append(nid)
            out._fps.append(fp)
            q, sc = _q8(v)
            out._flat.extend(q)
            out._scale.append(sc)
        return out


def _head_of(path: str) -> tuple | None:
    """(model, token, dim) of a vector file in the current layout, or None."""
    try:
        with open(path, "rb") as f:
            magic = f.read(len(_MAGIC2))
            if magic not in (_MAGIC2, _deep.MAGIC, _deep.MAGIC3):
                return None
            head = json.loads(f.readline())
        return head.get("model"), head.get("token"), int(head.get("dim") or 0)
    except (OSError, ValueError):
        return None


def _faded(h: list[float] | None, now: float, half_life: float) -> float:
    """A topic's heat now: halved every ``half_life`` seconds since its last use."""
    if not h:
        return 0.0
    return h[0] * 0.5 ** (max(0.0, now - h[1]) / half_life)


class _Have:
    """The notes with a vector, in both layers, read as a set of ids."""

    __slots__ = ("v",)

    def __init__(self, v: Vectors) -> None:
        self.v = v

    def __contains__(self, nid: Any) -> bool:
        return nid in self.v._row or (isinstance(nid, int) and self.v._deep_row(nid) >= 0)

    def __len__(self) -> int:
        return len(self.v)

    def __iter__(self):
        v = self.v
        yield from list(v._row)
        if v._deep is not None:
            yield from v._deep.ids[_np.flatnonzero(v._alive)].tolist()


def _chunk_put(ids: Iterable[int], fps: Iterable[int], vecs: Any, scales: Iterable[float],
               dim: int) -> bytes:
    """A chunk of rows as saved: Q, the count, the ids, the fingerprints, the
    scales (32-bit floats), then the 8-bit numbers, all little-endian."""
    ids, fps, sc = array("q", ids), array("I", fps), array("f", scales)
    if sys.byteorder != "little":
        ids.byteswap()
        fps.byteswap()
        sc.byteswap()
    if isinstance(vecs, list):  # rows picked one by one
        flat = array("b")
        for v in vecs:
            flat.extend(v)
    else:
        flat = vecs
    return b"Q" + struct.pack("<I", len(ids)) + ids.tobytes() + fps.tobytes() + sc.tobytes() + bytes(flat)


def embed_many(embed: Callable, texts: list[str]) -> list[Sequence[float]]:
    """Embed many texts, in one call when the embedder can."""
    many = getattr(embed, "many", None)
    if many is not None:
        out = list(many(texts))
        if len(out) != len(texts):
            raise ValueError("the embedder returned a different number of vectors")
        return out
    return [embed(t) for t in texts]


def embed_query(embed: Callable, text: str) -> Sequence[float]:
    """Embed a query: some models want queries marked as such."""
    return getattr(embed, "query", embed)(text)


# ------------------------------------------------------------- embedders
class _Embedder:
    def __init__(self, name: str, many: Callable[[list[str]], list], query: Callable | None = None):
        self.name = name
        self.many = many
        self._query = query

    def __call__(self, text: str) -> list[float]:
        return list(self.many([text])[0])

    def query(self, text: str) -> list[float]:
        return list(self._query(text)) if self._query else self(text)

    def __repr__(self) -> str:
        return f"<embedder {self.name}>"


def _need(package: str, pip: str):
    import importlib
    try:
        return importlib.import_module(package)
    except ImportError as e:
        raise ImportError(f"this embedder needs the {pip!r} package: pip install {pip}") from e


def fastembed(model: str = "BAAI/bge-small-en-v1.5") -> _Embedder:
    """A local model run by fastembed (ONNX, CPU only)."""
    mod = _need("fastembed", "fastembed")
    m = mod.TextEmbedding(model_name=model)

    def many(texts):
        return [list(map(float, v)) for v in m.embed(texts, batch_size=BATCH)]

    query = None
    if hasattr(m, "query_embed"):
        def query(text):
            return list(map(float, next(iter(m.query_embed([text])))))
    return _Embedder("fastembed:" + model, many, query)


def sentence_transformers(model: str = "all-MiniLM-L6-v2") -> _Embedder:
    """A local model run by sentence-transformers (PyTorch)."""
    mod = _need("sentence_transformers", "sentence-transformers")
    m = mod.SentenceTransformer(model)

    def many(texts):
        return [list(map(float, v)) for v in m.encode(texts, batch_size=BATCH)]

    return _Embedder("st:" + model, many)


_OLLAMA_PREFIX = {"nomic-embed-text": ("search_document: ", "search_query: ")}


def ollama(model: str = "nomic-embed-text", url: str = "http://localhost:11434",
           timeout: float = 120.0) -> _Embedder:
    """A model served by a local Ollama (``ollama pull nomic-embed-text``).
    Uses only the standard library. Nothing is sent until a note is embedded."""
    import urllib.request
    doc_p, query_p = _OLLAMA_PREFIX.get(model.split(":")[0], ("", ""))
    endpoint = url.rstrip("/") + "/api/embed"

    def post(texts):
        body = json.dumps({"model": model, "input": texts}).encode()
        req = urllib.request.Request(endpoint, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            got = json.loads(r.read())["embeddings"]
        return [list(map(float, v)) for v in got]

    return _Embedder("ollama:" + model, lambda texts: post([doc_p + t for t in texts]),
                     lambda text: post([query_p + text])[0])


def embedder(spec: str) -> _Embedder:
    """An embedder from a short spec: ``fastembed``, ``fastembed:MODEL``,
    ``st:MODEL``, ``ollama``, ``ollama:MODEL`` or ``ollama:MODEL@URL``."""
    kind, _, rest = spec.strip().partition(":")
    kind = kind.lower()
    if kind == "fastembed":
        return fastembed(rest) if rest else fastembed()
    if kind in ("st", "sentence-transformers", "sentence_transformers"):
        return sentence_transformers(rest) if rest else sentence_transformers()
    if kind == "ollama":
        model, _, url = rest.partition("@")
        kw: dict[str, Any] = {}
        if model:
            kw["model"] = model
        if url:
            kw["url"] = url
        return ollama(**kw)
    raise ValueError(f"unknown embedder {spec!r}: use fastembed, st or ollama")


# ------------------------------------------------------------- rerankers
class _Reranker:
    """Reads a query with each text and scores how well the text answers it.
    Slower than an embedder, so recall uses it only on its best few notes."""

    def __init__(self, name: str, score: Callable[[str, list[str]], list[float]]):
        self.name = name
        self._score = score

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        out = [float(v) for v in self._score(query, list(texts))]
        if len(out) != len(texts):
            raise ValueError("the reranker returned a different number of scores")
        return out

    def __repr__(self) -> str:
        return f"<reranker {self.name}>"


def fastembed_reranker(model: str = "BAAI/bge-reranker-v2-m3-int8") -> _Reranker:
    """A local cross-encoder run by fastembed (ONNX, CPU only). The default
    model is about 570 MB, downloaded on first use."""
    mod = _need("fastembed.rerank.cross_encoder", "fastembed")
    m = mod.TextCrossEncoder(model_name=model)

    def score(query, texts):
        return list(m.rerank(query, texts, batch_size=16))

    return _Reranker("fastembed:" + model, score)


def reranker(spec: str) -> _Reranker:
    """A reranker from a short spec: ``fastembed`` or ``fastembed:MODEL``."""
    kind, _, rest = spec.strip().partition(":")
    if kind.lower() == "fastembed":
        return fastembed_reranker(rest) if rest else fastembed_reranker()
    raise ValueError(f"unknown reranker {spec!r}: use fastembed or fastembed:MODEL")


def reranker_from_spec(spec: str | None) -> "_Reranker | None":
    """For servers: the reranker a spec names, or None when the spec is empty
    or it can't be made (the reason goes to stderr)."""
    if not spec or not spec.strip() or spec.strip().lower() in ("off", "none", "no") \
            or spec.strip().startswith("${"):
        return None
    try:
        return reranker(spec)
    except Exception as e:
        print(f"engram: reranking is off: {e}", file=sys.stderr)
        return None


def from_spec(spec: str | None) -> "_Embedder | None":
    """For servers: the embedder a spec names, or None when the spec is empty
    or the embedder can't be made (the reason goes to stderr, and recall
    keeps working by words alone)."""
    if not spec or not spec.strip() or spec.strip().lower() in ("off", "none", "no") \
            or spec.strip().startswith("${"):  # a plugin setting left unset
        return None
    try:
        return embedder(spec)
    except Exception as e:  # a missing package or a bad spec must not stop the server
        print(f"engram: meaning search is off: {e}", file=sys.stderr)
        return None


def main(argv: Iterable[str] | None = None) -> None:
    """Embed every note of a store now, so the first recall is quick."""
    import argparse
    import time

    from .mind import Mind

    ap = argparse.ArgumentParser(prog="python -m engram.meaning", description=main.__doc__)
    ap.add_argument("store")
    ap.add_argument("--embed", default=os.environ.get("ENGRAM_EMBED", "fastembed"),
                    help="fastembed[:MODEL], st[:MODEL] or ollama[:MODEL][@URL]")
    args = ap.parse_args(list(argv) if argv is not None else None)
    t = time.perf_counter()
    with Mind(os.path.expanduser(args.store), embed=embedder(args.embed)) as mind:
        done = mind.embed_notes(progress=lambda d, n: print(f"\r{d}/{n} notes", end="", flush=True))
    print(f"\n{done} notes embedded in {time.perf_counter() - t:.1f} s")


if __name__ == "__main__":  # pragma: no cover
    main()
