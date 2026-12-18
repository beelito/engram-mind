"""The deep layer of meaning vectors: kept on disk, with a small gist in memory.

A brain does not hold every memory ready at once. It keeps a faint trace of
each, finds the few that fit by that trace, and only then brings them back in
full. The deep layer works the same way:

* **On disk, by topic.** Every vector, as 8-bit numbers with one scale per
  vector (a byte a number: half of 16-bit floats, a quarter of 32-bit ones,
  and cosine scores within about 0.001 of the exact ones), with the notes sorted
  into topics (groups of notes whose meanings lie close together), so a
  topic's vectors sit side by side in the file. The file is memory-mapped: the
  operating system reads a part only when it is touched, and can let it go
  again.
* **The gist, in memory.** One bit per number of each vector (its sign), 48
  bytes for a 384-number vector instead of 768, and the centre of each topic.
  A search compares the query with every note's gist (all of them, so no note
  is out of reach), keeps the best couple of thousand, and reads only those
  vectors in full to score them exactly.
* **Topics that stay warm.** Topics a project uses often are read ahead when a
  session opens there; topics nobody has used in a while are let go.

Needs numpy. Without it the vectors stay in memory, as before.
"""

from __future__ import annotations

import json
import mmap
import os
import time
from collections import OrderedDict
from typing import Any

from . import _kernels

try:
    import numpy as _np
except ImportError:  # pragma: no cover - depends on the machine
    _np = None

MAGIC = b"ENGRAM-VECTORS 4\n"  # 8-bit vectors with a scale each
MAGIC3 = b"ENGRAM-VECTORS 3\n"  # 16-bit floats: still read
HEAD = 4096  # the header line is padded to this many bytes
ALIGN = 64
RESCORE = 2000  # notes whose gist scores best get their full vectors read and scored exactly: scored by signs, 2,000 keep the exact top 100 on real vectors better than 5,000 by bits that differ did
SIGNS = True  # rank gists by the query's own numbers over their signs (False: by bits that differ from the query's gist)
KEEP_MB = 64  # topics in use kept warm in the system's file cache, the least used dropped past this
_PAGE = mmap.PAGESIZE


def quantize(rows: Any) -> tuple[Any, Any]:
    """Rows of 32-bit floats as 8-bit numbers and a scale each: row r is about
    ``q8[r] * scale[r]``. The largest number of each row becomes +-127, so a
    row's rounding error is under 1/254 of its largest number."""
    np = _np
    rows = np.asarray(rows, dtype=np.float32)
    top = np.abs(rows).max(axis=1) if rows.size else np.zeros(len(rows), np.float32)
    scale = np.where(top > 0, top / 127.0, 1.0).astype(np.float32)
    q8 = np.clip(np.rint(rows / scale[:, None]), -127, 127).astype(np.int8)
    return q8, scale


def is_deep(data: Any) -> bool:
    """Whether a file starts like a deep layer (of either layout)."""
    return data[:len(MAGIC)] in (MAGIC, MAGIC3)


def topics_for(n: int) -> int:
    """How many topics for ``n`` notes: about the square root."""
    return int(min(4096, max(16, round(n ** 0.5))))


def _aligned(at: int) -> int:
    return (at + ALIGN - 1) // ALIGN * ALIGN


def sketch(rows: Any) -> Any:
    """Each row's gist: the sign of each number, packed eight to a byte, as
    64-bit words (one array per word, so a search runs down long rows)."""
    np = _np
    packed = np.packbits(rows > 0, axis=1)
    pad = (-packed.shape[1]) % 8
    if pad:
        packed = np.concatenate([packed, np.zeros((len(packed), pad), np.uint8)], axis=1)
    return packed.view("<u8")


def train(sample: Any, k: int, start: Any = None, rounds: int = 10, seed: int = 0) -> Any:
    """Topic centres for unit vectors (spherical k-means on a sample)."""
    np = _np
    rng = np.random.default_rng(seed)
    k = min(k, len(sample))
    if start is not None and len(start) == k:
        cent = np.array(start, dtype=np.float32)
    else:
        cent = sample[rng.choice(len(sample), k, replace=False)].astype(np.float32)
    for _ in range(rounds):
        lab = np.empty(len(sample), np.int64)
        for a in range(0, len(sample), 16384):
            lab[a:a + 16384] = np.argmax(sample[a:a + 16384] @ cent.T, axis=1)
        sums = np.zeros_like(cent)
        np.add.at(sums, lab, sample)
        count = np.bincount(lab, minlength=k)
        empty = count == 0
        if empty.any():  # an empty topic takes a note at random
            sums[empty] = sample[rng.choice(len(sample), int(empty.sum()))]
        norm = np.linalg.norm(sums, axis=1, keepdims=True)
        cent = (sums / np.maximum(norm, 1e-9)).astype(np.float32)
    return cent


def assign(cent: Any, rows: Any) -> Any:
    np = _np
    out = np.empty(len(rows), np.int32)
    for a in range(0, len(rows), 65536):
        out[a:a + 65536] = np.argmax(rows[a:a + 65536].astype(np.float32) @ cent.T, axis=1)
    return out


def write(path: str, head: dict, cent: Any, labels: Any, ids: Any, fps: Any, rows_of: Any) -> str:
    """Write a deep file beside ``path`` and return its name (the caller puts
    it in place, once nothing reads the old one): ``rows_of(rows)`` gives the
    vectors of some rows, a piece at a time."""
    np = _np
    n, dim = len(ids), head["dim"]
    k = len(cent)
    order = np.lexsort((ids, labels))
    starts = np.searchsorted(labels[order], np.arange(k + 1)).astype("<i8")
    words = (dim + 63) // 64
    at, off = HEAD, {}
    for name, size in (("cent", k * dim * 4), ("starts", (k + 1) * 8), ("ids", n * 8), ("fps", n * 4),
                       ("bits", words * n * 8), ("q8", n * dim), ("scale", n * 4)):
        at = _aligned(at)
        off[name] = at
        at += size
    off["end"] = at
    head = dict(head, n=n, k=k, at=off, words=words)
    line = json.dumps(head).encode()
    if len(MAGIC) + len(line) + 1 > HEAD:
        raise ValueError("vector file header too long")
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(MAGIC + line + b"\n")
            f.truncate(off["end"])
            f.seek(off["cent"])
            f.write(np.ascontiguousarray(cent, dtype="<f4").tobytes())
            f.seek(off["starts"])
            f.write(starts.tobytes())
            f.seek(off["ids"])
            f.write(np.asarray(ids)[order].astype("<i8").tobytes())
            f.seek(off["fps"])
            f.write(np.asarray(fps)[order].astype("<u4").tobytes())
            step = 65536
            bits = np.empty((words, n), dtype="<u8")
            scale = np.empty(n, dtype="<f4")
            f.seek(off["q8"])
            for a in range(0, n, step):
                part = np.asarray(rows_of(order[a:a + step]), dtype=np.float32)
                q8, sc = quantize(part)
                scale[a:a + len(part)] = sc
                bits[:, a:a + len(part)] = sketch(part).T
                f.write(q8.tobytes())
            f.seek(off["scale"])
            f.write(scale.tobytes())
            f.seek(off["bits"])
            f.write(bits.tobytes())
        return tmp
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def head_of(data: Any) -> tuple[dict, int] | None:
    """The header of a deep file (and where its appended changes start)."""
    if not is_deep(data):
        return None
    end = data.find(b"\n", len(MAGIC))
    if end < 0:
        return None
    head = json.loads(bytes(data[len(MAGIC):end]))
    return head, head["at"]["end"]


class Deep:
    """The consolidated vectors of one file, read in place."""

    def __init__(self, mm: mmap.mmap, head: dict) -> None:
        np = _np
        self.mm = mm
        self.head = head
        n, k, dim, words, off = head["n"], head["k"], head["dim"], head["words"], head["at"]
        self.n, self.k, self.dim = n, k, dim
        view = memoryview(mm)

        def arr(name: str, dtype: str, count: int) -> Any:
            return np.frombuffer(view, dtype=dtype, count=count, offset=off[name])

        self.cent = arr("cent", "<f4", k * dim).reshape(k, dim).astype(np.float32)  # small: a copy
        self.starts = arr("starts", "<i8", k + 1).astype(np.int64)
        self.ids = arr("ids", "<i8", n)  # these stay in the file
        self.fps = arr("fps", "<u4", n)
        self.bits = arr("bits", "<u8", words * n).reshape(words, n)
        self.q8 = self.scale = self.half = None
        if "q8" in off:  # 8-bit: a byte a number, and a scale per row
            self.q8 = arr("q8", "<i1", n * dim).reshape(n, dim)
            self.scale = arr("scale", "<f4", n)
            self._base, self._per = off["q8"], dim
        else:  # an older file: 16-bit floats
            self.half = arr("half", "<f2", n * dim).reshape(n, dim)
            self._base, self._per = off["half"], dim * 2
        top = int(self.ids.max()) + 1 if n else 0
        self.where = np.full(top, -1, dtype=np.int32)  # note id -> row
        self.where[self.ids] = np.arange(n, dtype=np.int32)
        self.size = np.diff(self.starts)
        self._held: OrderedDict[int, float] = OrderedDict()  # topics read lately -> when
        self._held_bytes = 0
        self._scratch: tuple | None = None

    def row(self, nid: int) -> int:
        w = self.where
        return int(w[nid]) if 0 <= nid < len(w) else -1

    def topic(self, row: int) -> int:
        return int(_np.searchsorted(self.starts, row, side="right")) - 1

    def topics_of(self, rows: Any) -> Any:
        return _np.searchsorted(self.starts, rows, side="right") - 1

    def vectors(self, rows: Any) -> Any:
        """Full vectors of some rows (sorted), as 32-bit floats."""
        if self.q8 is None:
            return self.half[rows].astype(_np.float32)
        return self.q8[rows].astype(_np.float32) * self.scale[rows][:, None]

    def scores(self, rows: Any, q: Any) -> Any:
        """Cosine similarity of the query with some rows' full vectors (sorted
        rows read from the file in order): one 32-bit float each."""
        if self.q8 is None:
            return self.half[rows].astype(_np.float32) @ q
        return _kernels.dot_q8(self.q8, self.dim, self.scale, q, rows)

    # ------------------------------------------------------------ search
    def distances(self, q: Any, rows: Any = None) -> Any:
        """How far each note's gist (or only some rows') is from the query's:
        bits that differ."""
        np = _np
        qb = sketch(q.reshape(1, -1))[0]
        if rows is not None:
            acc = np.zeros(len(rows), np.uint16)
            for j in range(len(qb)):
                acc += np.bitwise_count(self.bits[j][rows] ^ qb[j])
            return acc
        n = self.n
        sc = self._scratch
        if sc is None:
            sc = self._scratch = (np.empty(n, np.uint64), np.empty(n, np.uint16), np.empty(n, np.uint8))
        buf, acc, part = sc
        acc[:] = 0
        for j in range(len(qb)):
            np.bitwise_xor(self.bits[j], qb[j], out=buf)
            np.bitwise_count(buf, out=part)
            acc += part
        return acc

    def nearest_all(self, q: Any, want: int, alive: Any | None) -> Any:
        """The ``want`` rows whose gist scores best against the query, in one
        pass (compiled when the core is installed). Sorted rows."""
        words = len(self.bits)
        if SIGNS:
            lut = _kernels.sign_lut(q, words)
            return _kernels.sign_top(self.bits, words, lut, want, alive).astype(_np.int64)
        qb = sketch(q.reshape(1, -1))[0]
        return _kernels.hamming_top(self.bits, words, qb, want, alive).astype(_np.int64)

    def nearest_of(self, q: Any, rows: Any, want: int) -> Any:
        """The ``want`` best of some rows (sorted), by their gist. Sorted rows."""
        if SIGNS:
            lut = _kernels.sign_lut(q, len(self.bits))
            return _kernels.sign_top(self.bits, len(self.bits), lut, want, None, rows).astype(_np.int64)
        return rows[self.nearest(self.distances(q, rows), want, None)]

    def nearest(self, acc: Any, want: int, alive: Any | None) -> Any:
        """The rows with the ``want`` smallest distances (or a few more at a
        tie), dead rows left out. Sorted by row."""
        np = _np
        if alive is not None:
            acc[~alive] = np.iinfo(acc.dtype).max
        if want >= len(acc):
            rows = np.arange(len(acc))
            return rows if alive is None else rows[alive]
        count = np.bincount(acc, minlength=1)
        cut = int(np.searchsorted(np.cumsum(count), want))
        return np.flatnonzero(acc <= cut)

    def held(self, used: Any) -> None:
        """After a search: note the topics of the notes it kept, as the topics
        in use (the least used dropped past KEEP_MB), and let go of the pages
        it brought in. They stay in the system's file cache, which is shared
        and given back when memory is wanted, but no longer count as this
        process's memory: letting go of all of them takes under a millisecond
        at a million notes."""
        now = time.monotonic()
        held = self._held
        for t in _np.unique(self.topics_of(used)).tolist() if len(used) else ():
            if t in held:
                held.move_to_end(t)
            else:
                self._held_bytes += self._bytes(t)
            held[t] = now
        while self._held_bytes > KEEP_MB << 20 and len(held) > 1:
            t, _ = held.popitem(last=False)
            self._held_bytes -= self._bytes(t)
        self._advise(range(self.k), getattr(mmap, "MADV_DONTNEED", None))

    def _bytes(self, t: int) -> int:
        return int(self.size[t]) * self._per

    def warm(self, topics: list[int]) -> None:
        """Read some topics' vectors ahead, as they are likely to be wanted."""
        topics = [t for t in topics if 0 <= t < self.k]
        self._advise(topics, getattr(mmap, "MADV_WILLNEED", None))
        for t in topics:
            if t not in self._held:
                self._held[t] = time.monotonic()
                self._held_bytes += self._bytes(t)

    def _advise(self, topics: Any, how: int | None) -> None:
        """Tell the system about some topics' vectors, one call per run of
        neighbouring topics (they lie side by side in the file)."""
        if how is None or not hasattr(self.mm, "madvise"):
            return
        ts = sorted(set(topics))
        base, per = self._base, self._per
        j = 0
        while j < len(ts):
            k = j
            while k + 1 < len(ts) and ts[k + 1] == ts[k] + 1:
                k += 1
            a = base + int(self.starts[ts[j]]) * per
            b = base + int(self.starts[ts[k] + 1]) * per
            a0 = a // _PAGE * _PAGE
            if b > a0:
                try:
                    self.mm.madvise(how, a0, b - a0)
                except (OSError, ValueError):
                    pass
            j = k + 1

    def release(self) -> None:
        """Let go of the file (needed before it is replaced, on Windows)."""
        self.ids = self.fps = self.bits = self.half = self.q8 = self.scale = None
        self._scratch = None
        try:
            self.mm.close()
        except BufferError:  # something still reads it: it closes when that goes
            pass

    def resident_topics(self) -> list[int]:
        return list(self._held)
