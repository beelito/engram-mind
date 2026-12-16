"""Saving a Cortex to one append-only file, and opening it by mapping it.

The file is a header followed by frames. Each frame has a 24-byte header
(tag, kind, length, CRC) and a payload padded to 8 bytes:

* **B** blocks: raw bytes, such as one column's packed codes;
* **S** the snapshot: a pickled description of the store that points at its
  blocks (written once, by a full save);
* **D** deltas: what changed since the save before (appended by each later
  save: new rows, changed fields, record facts, history and links).

Opening reads the S and D frames only. Codes and record ids stay in the
file: each column's codes become a ``memoryview`` of the mapped bytes, and a
column's values (and its row sets) are unpickled the first time they are
read. A torn last frame, from a crash during a save, fails its CRC and is
ignored, so the file always opens to the last complete save.
"""
from __future__ import annotations

import mmap
import os
import pickle
import struct
import sys
import time
import zlib
try:
    import fcntl
except ImportError:  # Windows: saves are not locked against other processes
    fcntl = None
from array import array
from collections import defaultdict
from typing import Any

from . import _bits
from ._store import Column, Store, build_lookup, key
from ._types import DamagedFile, FileChanged

# Windows cannot replace or shorten a file that another process has mapped, so
# there (or with ENGRAM_NO_MMAP set) files are read into memory instead.
MAP_FILES = os.name != "nt" and not os.environ.get("ENGRAM_NO_MMAP")

# Format 6 compresses blocks, snapshots and large saves with zlib (a block
# that would not shrink is kept as it is). Format 5 (still read and appended
# to) checks every frame, header and blocks included; format 4 checked only
# snapshot and delta payloads.
MAGIC = b"ENGRAM\x00\x06" + bytes(8)
MAGICS = {b"ENGRAM\x00\x04" + bytes(8): 4, b"ENGRAM\x00\x05" + bytes(8): 5, MAGIC: 6}
FRAME = struct.Struct("<4sB3xQI4x")  # tag, kind, payload length, crc32
HEAD = struct.Struct("<4sB3xQ")  # the part of the header the crc covers
TAG = b"EGF1"
BLOCK, SNAPSHOT, DELTA = 1, 2, 3
SNAPSHOT_Z, DELTA_Z = 4, 5  # the same, compressed (format 6)
KINDS = {4: (BLOCK, SNAPSHOT, DELTA), 5: (BLOCK, SNAPSHOT, DELTA),
         6: (BLOCK, SNAPSHOT, DELTA, SNAPSHOT_Z, DELTA_Z)}
NUMBERS = True  # compress the number arrays read at open too (False: smaller file loses, faster open wins)
PAGE = 2048  # values per page: a column with more is saved in pages, read one at a time
LEVEL = 6  # zlib level for snapshots; saves appended later use 1, as they are small and frequent
RECORDS = ("_pid", "_row", "_str", "_enc", "_touch", "_recalls", "_encodings", "_flags")
SKIP = {"_stores", "_disk", "_dirty", "_pdirty", "_hnew", "_episode", "_kinds", "_where",
        "_refpos", "_cache", "_rplans", "_rtypes", "_wgen", "_cache_mode", "_frozen", "clock", *RECORDS}  # the clock is not saved: open() takes one
SETTINGS = {"rebuild": "rebuild", "merge_repeats": "merge_repeats", "half_life": "half_life",
            "learning_rate": "learning_rate", "hebbian_rate": "hebbian_rate",
            "clock": "clock", "receptors": "_receptors", "cache": "cache_size"}


def _crc(kind: int, n: int, data, version: int) -> int:
    if version >= 5:
        return zlib.crc32(data, zlib.crc32(HEAD.pack(TAG, kind, n)))
    return 0 if kind == BLOCK else zlib.crc32(data)


def _frame_ok(mm, at: int, size: int, version: int):
    """(kind, start, n, stop) of a whole, valid frame at ``at``, else None."""
    if at + FRAME.size > size:
        return None
    tag, kind, n, crc = FRAME.unpack_from(mm, at)
    start = at + FRAME.size
    if tag != TAG or kind not in KINDS[version] or start + n > size:
        return None
    if (version >= 5 or kind != BLOCK) and _crc(kind, n, memoryview(mm)[start:start + n], version) != crc:
        return None
    return kind, start, n, start + n + _pad(n)


def _valid_frame_after(mm, at: int, size: int, version: int) -> bool:
    """Is there a whole, valid snapshot or save anywhere after ``at``? Then the
    bad bytes at ``at`` are damage, not a save cut short by a crash."""
    i = at
    while True:
        i = mm.find(TAG, i + 1)
        if i < 0:
            return False
        got = _frame_ok(mm, i, size, version)
        if got and (version >= 5 or got[0] != BLOCK):
            return True


class Disk:
    """The file a cortex saves to."""

    def __init__(self, path: str, end: int, next_pathway: int, maps: list,
                 version: int = 6) -> None:
        self.path = os.path.abspath(path)
        self.end = end  # where the next frame goes
        self.base = end  # where the file ended when opened or last rewritten
        self.next_pathway = next_pathway  # shapes below this are in the file
        self.maps = maps  # open mappings that frozen stores read from
        self.version = version  # the file's format, which later saves keep
        self.ident = _ident(self.path)  # which file it was, to notice a replaced one


def _ident(path: str):
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino


def _check_unchanged(disk: Disk, f) -> None:
    """Raise FileChanged if another writer saved to the file since we last
    did. Bytes past our end that are not one whole, valid frame are a save
    torn by a crash, which the caller may cut off."""
    st = os.fstat(f.fileno())
    if disk.ident is not None and (st.st_dev, st.st_ino) != disk.ident:
        raise FileChanged(f"{disk.path} was replaced by another writer; open it again")
    if st.st_size < disk.end:
        raise FileChanged(f"{disk.path} is shorter than this store last saved it; open it again")
    if st.st_size >= disk.end + FRAME.size:
        f.seek(disk.end)
        tail = f.read()
        got = _frame_ok(tail, 0, len(tail), disk.version)
        if got and got[0] in (DELTA, DELTA_Z):
            raise FileChanged(f"{disk.path} has a save from another writer; open it again")


def _pad(n: int) -> int:
    return (8 - n % 8) % 8


class _Writer:
    def __init__(self, f, at: int, version: int = 6) -> None:
        self.f = f
        self.at = at
        self.version = version

    def frame(self, kind: int, payload) -> int:
        data = memoryview(payload).cast("B")
        n = len(data)
        self.f.write(FRAME.pack(TAG, kind, n, _crc(kind, n, data, self.version)))
        self.f.write(data)
        self.f.write(bytes(_pad(n)))
        start = self.at + FRAME.size
        self.at = start + n + _pad(n)
        return start

    def block(self, payload, pack: bool = True) -> tuple[int, int] | tuple[int, int, int]:
        """Write a block; returns where it is: (start, length[, length unpacked])."""
        data = memoryview(payload).cast("B")
        n = len(data)
        if self.version >= 6:
            packed = zlib.compress(data, LEVEL) if n >= 256 and pack else None
            if packed is not None and len(packed) < n * 0.9:
                return self.frame(BLOCK, packed), len(packed), n
            return self.frame(BLOCK, data), n, 0
        return self.frame(BLOCK, data), n

    def record(self, kind: int, obj: Any, level: int = LEVEL) -> int:
        """A pickled snapshot or save, compressed in format 6."""
        data = pickle.dumps(obj, 5)
        if self.version >= 6 and len(data) >= 4096:
            return self.frame(SNAPSHOT_Z if kind == SNAPSHOT else DELTA_Z, zlib.compress(data, level))
        return self.frame(kind, data)


class _Paged:
    """A column's values as saved in pages: a page is read and unpacked the
    first time one of its values is wanted, so reading a few notes from a
    large file does not unpack every text in it. Works as a list for every
    use a column makes of its values; pickles as a plain list."""

    __slots__ = ("_view", "_where", "_got", "_n")

    def __init__(self, view, where: list, n: int) -> None:
        self._view, self._where, self._n = view, where, n
        self._got: list = [None] * len(where)

    def _page(self, p: int) -> list:
        got = self._got[p]
        if got is None:
            got = self._got[p] = pickle.loads(_block(self._view, self._where[p]))
        return got

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return list(self)[i]
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(i)
        return self._page(i // PAGE)[i % PAGE]

    def __setitem__(self, i: int, value: Any) -> None:
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(i)
        self._page(i // PAGE)[i % PAGE] = value

    def append(self, value: Any) -> None:
        p = self._n // PAGE
        if p == len(self._got):
            self._got.append([])
            self._where.append(None)
        self._page(p).append(value)
        self._n += 1

    def __iter__(self):
        for p in range(len(self._got)):
            yield from self._page(p)

    def __reduce__(self):
        return list, (list(self),)


def _block(view, where: tuple):
    """A block's bytes, unpacked if it was stored compressed."""
    off, n = where[0], where[1]
    if len(where) > 2 and where[2]:
        return memoryview(zlib.decompress(view[off:off + n]))
    return view[off:off + n]


# ------------------------------------------------------------------ saving
def save_cortex(cx, path: str | None, compact: bool) -> None:
    disk = cx._disk
    if path is None:
        if disk is None:
            raise ValueError("give a path the first time a store is saved")
        path = disk.path
    path = os.path.abspath(path)
    same = disk is not None and disk.path == path
    exists = os.path.exists(path)
    if same and not compact and exists and disk.end > 0:
        _append_delta(cx, disk)
        return
    if same and exists:
        if disk.ident is None:
            raise FileChanged(f"{path} was created by another writer after this store opened it")
        with open(path, "rb") as f:
            _check_unchanged(disk, f)
    if same:
        _materialize(cx)  # frozen stores read the file being replaced
    if compact:
        cx._compact()
    _write_snapshot(cx, path)


def _materialize(cx) -> None:
    for store in cx._stores.values():
        store.thaw()
        for col in store.cols:
            col.values, col.first  # noqa: B018 - loads them
            if type(col.values) is _Paged:
                col.values = list(col.values)
            col._load = None


def _write_snapshot(cx, path: str) -> None:
    tmp = path + ".tmp"
    meta: dict[str, Any] = {"byteorder": sys.byteorder, "bits": _bits.BACKEND}
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        w = _Writer(f, len(MAGIC))
        meta["records"] = {}
        for name in RECORDS:
            arr = getattr(cx, name)
            meta["records"][name] = (*w.block(arr, NUMBERS), arr.typecode)  # where..., typecode
        stores = {}
        for pid, st in cx._stores.items():
            cols = []
            for col in st.cols:
                entry = {"codes": w.block(col.codes, NUMBERS), "free": list(col.free), "index": None}
                vals = col.values
                if w.version >= 6 and len(vals) > PAGE:
                    vals = list(vals)
                    entry["pages"] = [w.block(pickle.dumps(vals[a:a + PAGE], 5))
                                      for a in range(0, len(vals), PAGE)]
                    entry["n"] = len(vals)
                else:
                    entry["values"] = w.block(pickle.dumps(vals, 5))
                if col.first is not None:
                    index = (bytes(col.first), {c: _bits.dumps(b) for c, b in col.bits.items()})
                    entry["index"] = w.block(pickle.dumps(index, 5))
                cols.append(entry)
            stores[pid] = {"eids": w.block(st.eids, NUMBERS), "live": st.live, "cols": cols}
        meta["stores"] = stores
        meta["state"] = _state(cx)
        w.record(SNAPSHOT, meta)
        f.flush()
        os.fsync(f.fileno())
        end = w.at
    _replace(tmp, path)
    _attach(cx, path, end, [] if cx._disk is None else cx._disk.maps)


def _replace(tmp: str, path: str) -> None:
    """os.replace, retried briefly: on Windows a reader holding the file open
    for a moment makes the replace fail."""
    for wait in (0.01, 0.03, 0.1, 0.3, 1.0):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(wait)
    os.replace(tmp, path)


def _state(cx) -> dict:
    state = {k: v for k, v in cx.__dict__.items() if k not in SKIP}
    state["_links"] = {k: dict(v) for k, v in cx._links.items()}
    state["_parents"] = {k: set(v) for k, v in cx._parents.items() if v}
    return state


def _attach(cx, path: str, end: int, maps: list, version: int = 6) -> None:
    cx._disk = Disk(path, end, cx._next_pathway, maps, version)
    cx._dirty, cx._pdirty = set(), set()
    cx._hnew = {}
    for st in cx._stores.values():
        st.saved = len(st.eids)
        st.dirty = set()


def _append_delta(cx, disk: Disk) -> None:
    dirty, pdirty = cx._dirty, cx._pdirty
    stores = {}
    for pid, st in cx._stores.items():
        if st.saved == len(st.eids) and not st.dirty:
            continue
        new = [(e, st.values(r) if e else None)
               for r, e in ((r, st.eids[r]) for r in range(st.saved, len(st.eids)))]
        changed = {r: (st.values(r) if st.eids[r] else None) for r in st.dirty}
        stores[pid] = {"width": len(st.cols), "new": new, "changed": changed}
    if not (dirty or pdirty or stores or cx._next_pathway != disk.next_pathway):
        return
    eids = sorted(e for e in dirty if e < len(cx._flags))
    # History only grows, so a save writes just the entries added since the
    # last one ("history_tail"); a record forgotten since then writes None.
    history, tail = {}, {}
    for e in eids:
        h = cx._history.get(e)
        if h is None:
            history[e] = None
            continue
        k = cx._hnew.get(e, 0)
        n = len(h) if type(h) is list else 1
        if k >= n:
            history[e] = h
        elif k:
            tail[e] = h[-k:]
    delta = {
        "scalars": {k: getattr(cx, k) for k in ("_count", "_next_engram", "_next_pathway")},
        "grow": len(cx._flags),
        "pathways": {pid: p for pid, p in cx._pathways.items() if pid >= disk.next_pathway},
        "pathway_ids": {k: v for k, v in cx._pathway_ids.items() if v >= disk.next_pathway},
        "records": (eids, {n: [getattr(cx, n)[e] for e in eids] for n in RECORDS}),
        "history": history,
        "history_tail": tail,
        "links": {e: dict(cx._links[e]) if e in cx._links else None for e in eids},
        "parents": {c: set(cx._parents[c]) if cx._parents.get(c) else None for c in pdirty},
        "stores": stores,
    }
    with open(disk.path, "r+b") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)  # released when the file closes
        _check_unchanged(disk, f)
        f.truncate(disk.end)  # drop a torn frame left by a crash
        f.seek(disk.end)
        w = _Writer(f, disk.end, disk.version)
        w.record(DELTA, delta, 1)
        f.flush()
        os.fsync(f.fileno())
        end = w.at
    _attach(cx, disk.path, end, disk.maps, disk.version)


# ----------------------------------------------------------------- opening
def open_cortex(cls, path: str, settings: dict):
    unknown = set(settings) - set(SETTINGS) - {"index"}
    if unknown:
        raise TypeError(f"unknown setting(s) {sorted(unknown)}")
    if not os.path.exists(path):
        cx = cls(**settings)
        cx._disk = Disk(path, 0, cx._next_pathway, [])
        cx._dirty, cx._pdirty = set(), set()
        return cx
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if not size:
            mm = b""
        elif MAP_FILES:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        else:
            mm = f.read(size)
    version = MAGICS.get(bytes(mm[:len(MAGIC)]))
    if version is None:
        raise DamagedFile(f"{path} is not an engram file (or its first bytes are damaged)")
    snapshot, deltas, end = None, [], len(MAGIC)
    at = len(MAGIC)
    while at + FRAME.size <= size:
        got = _frame_ok(mm, at, size, version)
        if got is None:
            if _valid_frame_after(mm, at, size, version):
                raise DamagedFile(f"{path} is damaged at byte {at}")
            break  # the end of a save cut short by a crash; the next save drops it
        kind, start, n, stop = got
        if kind != BLOCK:
            payload = mm[start:start + n]
            if kind in (SNAPSHOT_Z, DELTA_Z):
                payload = zlib.decompress(payload)
            if kind in (SNAPSHOT, SNAPSHOT_Z):
                snapshot = pickle.loads(payload)
            else:
                deltas.append(pickle.loads(payload))
        at = end = stop
    if snapshot is None:
        raise DamagedFile(f"{path} holds no complete snapshot")
    cx = cls.__new__(cls)
    state = snapshot["state"]
    state["_links"] = defaultdict(dict, state["_links"])
    state["_parents"] = defaultdict(set, state["_parents"])
    cx.__dict__.update(state)
    cx._kinds, cx._where, cx._refpos, cx._episode = {}, {}, {}, None
    cx._reset_caches()
    cx.clock = time.time
    for name, attr in SETTINGS.items():
        if name in settings:
            value = settings[name]
            setattr(cx, attr, list(value) if name == "receptors" else value)
    native = snapshot["byteorder"] == sys.byteorder
    view = memoryview(mm)
    for name, rec in snapshot["records"].items():
        arr = array(rec[-1])
        arr.frombytes(_block(view, rec[:-1]))
        if not native:
            arr.byteswap()
        setattr(cx, name, arr)
    same_bits = snapshot["bits"] == _bits.BACKEND
    cx._stores = {}
    for pid, entry in snapshot["stores"].items():
        st = Store(0, False)
        st.eids = _codes(view, entry["eids"], native)
        st.live = entry["live"]
        st.frozen = native
        st.cols = [_lazy_column(view, c, st, cx._indexed, same_bits, native)
                   for c in entry["cols"]]
        cx._stores[pid] = st
    cx._disk = None
    for delta in deltas:
        _apply_delta(cx, delta)
    _attach(cx, path, end, [mm], version)
    return cx


def _codes(view: memoryview, where: tuple, native: bool):
    codes = _block(view, where).cast("I")
    if native:
        return codes
    arr = array("I")
    arr.frombytes(codes.tobytes())
    arr.byteswap()
    return arr


def _lazy_column(view: memoryview, entry: dict, store: Store, indexed: bool,
                 same_bits: bool, native: bool) -> Column:
    col = Column.__new__(Column)
    col.codes = _codes(view, entry["codes"], native)
    col.free = list(entry["free"])
    col.order = None
    free = set(col.free)

    def load(col: Column, name: str) -> None:
        if name == "values":
            if "pages" in entry:
                col.values = _Paged(view, list(entry["pages"]), entry["n"])
            else:
                col.values = pickle.loads(_block(view, entry["values"]))
        elif name == "lookup":
            col.lookup = build_lookup(col.values, free)
        elif entry["index"] is not None and same_bits and native:
            first, bits = pickle.loads(_block(view, entry["index"]))
            col.first = array("i")
            col.first.frombytes(first)
            col.bits = {c: _bits.loads(b) for c, b in bits.items()}
        elif indexed:
            col.build_postings(store.eids)
        else:
            col.first = col.bits = None
        try:
            for slot in ("values", "lookup", "first", "bits"):
                object.__getattribute__(col, slot)
        except AttributeError:
            return
        col._load = None

    col._load = load
    return col


def _apply_delta(cx, d: dict) -> None:
    for pid, p in d["pathways"].items():
        cx._pathways[pid] = p
    cx._pathway_ids.update(d["pathway_ids"])
    for k, v in d["scalars"].items():
        setattr(cx, k, v)
    grow = d["grow"] - len(cx._flags)
    if grow > 0:
        for name in RECORDS:
            arr = getattr(cx, name)
            arr.extend([0] * grow if arr.typecode != "d" else [0.0] * grow)
    eids, cols = d["records"]
    for name, vals in cols.items():
        arr = getattr(cx, name)
        for e, v in zip(eids, vals):
            arr[e] = v
    for e, h in d["history"].items():
        if h is None:
            cx._history.pop(e, None)
        else:
            cx._history[e] = h
    for e, entries in d.get("history_tail", {}).items():
        kept = cx._history.get(e)
        if kept is None:
            raise ValueError("damaged file: history continues a record that has none")
        if type(kept) is not list:
            kept = cx._history[e] = [kept]
        kept.extend(entries)
    for e, links in d["links"].items():
        if links is None:
            cx._links.pop(e, None)
        else:
            cx._links[e] = links
    for c, parents in d["parents"].items():
        if parents is None:
            cx._parents.pop(c, None)
        else:
            cx._parents[c] = parents
    for pid, s in d["stores"].items():
        st = cx._stores.get(pid)
        if st is None:
            st = cx._stores[pid] = Store(s["width"], cx._indexed)
        for row, vals in s["changed"].items():
            if vals is None:
                if st.eids[row]:
                    st.kill(row)
                continue
            for col, pos, v in zip(st.cols, range(len(vals)), vals):
                now = col.values[col.codes[row]]
                if now != v or type(now) is not type(v) or key(now) != key(v):
                    st.set(row, pos, v)
        for eid, vals in s["new"]:
            if vals is None:  # added and forgotten between two saves
                st.thaw()
                st.eids.append(0)
                for col in st.cols:
                    col.codes.append(0)
            else:
                st.add(eid, vals)
