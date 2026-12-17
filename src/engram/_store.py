"""Packed, column-by-column storage for the records of one shape.

Every shape (Pathway) gets one Store. A Store keeps no object per record.
It keeps one Column per field, and a Column keeps:

* ``codes``  - a packed array with one small integer per record (row);
* ``values`` - each distinct stored value once, so the code is its position;
* ``lookup`` - stored value -> code. This dictionary compresses repeats and
  is also the value index: finding "every dog named Rex" starts here;
* ``first`` / ``bits`` - optional row sets per code (the postings). A value
  held by one row keeps just that row in ``first``; a value held by several
  keeps a compressed bitmap of its rows in ``bits`` (see ``_bits``), so a
  search on several fields is a bitmap AND. Without postings a lookup scans
  ``codes``.

Range searches (``age > 3``) sort a column's distinct values once and keep
the live rows in that order, so any range is one slice. That order is built
the first time a range is asked for. Later changes do not throw it away:
each column notes which rows changed since (``touched``), and a range is the
slice minus those rows plus the ones whose current value is in range. Only
when the notes grow past a share of the rows is the order built again.

A record that is forgotten, or moves to another shape after an update,
leaves a dead row (its id set to 0). Saving and pickling pack dead rows away.

A store opened from a file starts *frozen*: its codes are views straight
into the mapped file and each column's values load the first time they are
read. The first change copies the codes into memory.
"""
from __future__ import annotations

import math
import zlib
try:
    import numpy as _np
except ImportError:  # optional: many values are then looked up one by one
    _np = None
from array import array
from bisect import bisect_left, bisect_right
from typing import Any, Callable, Iterable

from . import _kernels as K
from ._bits import Bitmap, union

_NEG_ZERO = ("-0.0",)  # dictionary key that keeps -0.0 apart from 0.0
SMALL = 32  # a candidate set this small is checked row by row, not by ANDs
PATCH = 4096  # rows changed since a range order was built before it is rebuilt


class _Order:
    """A column's range order as of when it was built, plus the rows changed
    since: row -> its code then (-1 for a row added after)."""

    __slots__ = ("values", "codes", "rank", "order", "starts", "touched", "_moved")

    def __init__(self, values, codes, rank, order, starts) -> None:
        self.values, self.codes, self.rank = values, codes, rank
        self.order, self.starts = order, starts
        self.touched: dict[int, int] = {}
        self._moved: Bitmap | None = None

    def moved(self) -> Bitmap:
        if self._moved is None:
            self._moved = Bitmap(self.touched)
        return self._moved


def _copy(codes) -> array:
    """An array copy of codes held in an array or a memoryview, in one memcpy."""
    if isinstance(codes, array):
        return array(codes.typecode, codes)
    out = array("I")
    out.frombytes(memoryview(codes).cast("B"))
    return out


def key(value: Any) -> Any:
    """The dictionary key for a stored value."""
    if type(value) is float and value == 0.0 and math.copysign(1.0, value) < 0:
        return _NEG_ZERO
    return value


def build_lookup(values: list, free: Iterable[int] = ()) -> dict:
    """value key -> code for a column's values, skipping free codes.

    The dictionary is built in C. Only the few values that need care are then
    placed one by one: the zeros (0, 0.0, -0.0 and False compare equal, and
    -0.0 keeps its own key) and None (free codes hold None).
    """
    free = set(free)
    if type(values) is not list:  # a paged column read from a file
        values = list(values)
    lookup = dict(zip(values, range(len(values))))
    for probe in (0, None):
        if probe not in lookup:
            continue
        del lookup[probe]
        i = -1
        try:
            while True:
                i = values.index(probe, i + 1)
                if i not in free:
                    lookup[key(values[i])] = i
        except ValueError:
            pass
    for i in free:
        v = values[i]
        if v is None:
            continue
        k = key(v)
        if lookup.get(k) != i:
            continue
        del lookup[k]
        # A live code may hold an equal value (1 and 1.0): the last one wins,
        # as it would in a plain dict.
        j, last = -1, None
        try:
            while True:
                j = values.index(v, j + 1)
                if j not in free and key(values[j]) == k:
                    last = j
        except ValueError:
            pass
        if last is not None:
            lookup[key(values[last])] = last
    return lookup


_ALL = object()  # _probe's answer when only the whole dictionary can tell


def stable_hash(value: Any) -> int | None:
    """A 32-bit hash of a stored value that is the same in every process
    (Python's own hash of a text is not), equal for values a dictionary
    treats as equal (1, 1.0 and True), for the saved dictionary index. None
    for a value of a kind it does not cover."""
    t = type(value)
    if t is str:
        return zlib.crc32(value.encode("utf-8", "surrogatepass"))
    if value is None:
        return zlib.crc32(b"\x00")
    if t is bool or t is int:
        return zlib.crc32(b"\x01" + str(int(value)).encode())
    if t is float:
        if value != value or value in (math.inf, -math.inf):
            return None
        if value == 0.0 and math.copysign(1.0, value) < 0:
            return zlib.crc32(b"\x02")
        if value.is_integer():
            return zlib.crc32(b"\x01" + str(int(value)).encode())
        return zlib.crc32(b"\x03" + repr(value).encode())
    return None


class Column:
    __slots__ = ("codes", "values", "lookup", "first", "bits", "free", "order", "_load",
                 "_extra", "_hidx")

    def __init__(self, postings: bool) -> None:
        self.codes = array("I")
        self.values: list = []
        self.lookup: dict = {}
        self.first = array("i") if postings else None  # code -> its row, -1 none, -2 several
        self.bits: dict | None = {} if postings else None  # code -> Bitmap of its rows
        self.free: list[int] = []  # codes no live row uses, ready for reuse
        self.order: _Order | None = None  # range order, see Store.sorted
        self._load: Callable | None = None
        # A column opened from a file can take new values before its
        # dictionary (lookup) is built: _hidx finds a value among the saved
        # ones by a saved table of their hashes, _extra holds the values
        # added since. Both go once the dictionary is built.
        self._extra: dict | None = None
        self._hidx: Callable | None = None

    def __getattr__(self, name: str) -> Any:
        """A column opened from a file loads its values and row sets lazily."""
        load = object.__getattribute__(self, "_load")
        if load is None or name not in ("values", "lookup", "first", "bits"):
            raise AttributeError(name)
        load(self, name)
        return object.__getattribute__(self, name)

    def _built(self) -> dict | None:
        """The dictionary, or None while values are still found by the saved
        hash table instead (a column read from a file that has one)."""
        if self._extra is not None:
            return None
        return self.lookup

    def _probe(self, value: Any, k: Any) -> Any:
        """A value's code, found without the dictionary: among the values
        added since opening, then by hash among the saved ones (each match
        checked against the value itself). None if it is not there; _ALL if
        only the dictionary can tell."""
        extra, hidx = self._extra, self._hidx
        if extra is None or hidx is None:
            return _ALL
        code = extra.get(k)
        if code is not None:
            return code
        h = stable_hash(value)
        if h is None:
            return _ALL
        hashes, codes = hidx()
        values = self.values
        i = bisect_left(hashes, h)
        while i < len(hashes) and hashes[i] == h:
            c = codes[i]
            v = values[c]
            if v is None:
                if value is None and c not in self.free:
                    return c
            elif key(v) == k:
                return c
            i += 1
        return None

    def code_of(self, value: Any) -> int | None:
        """A stored value's code, or None if the column does not hold it."""
        k = key(value)
        lookup = self._built()
        if lookup is None:
            code = self._probe(value, k)
            if code is not _ALL:
                return code
            lookup = self.lookup
        return lookup.get(k)

    def codes_for(self, vals: list) -> list[int]:
        """code_for() of each value in turn. Values found by the saved hash
        table are looked up there all at once, so a value it does not hold
        (a new note's text) costs no search of its own."""
        extra, hidx = self._extra, self._hidx
        if extra is None or hidx is None or _np is None or len(vals) < 64:
            return [self.code_for(v) for v in vals]
        hashes = [stable_hash(v) for v in vals]
        if None in hashes:
            return [self.code_for(v) for v in vals]
        table = _np.frombuffer(hidx()[0], dtype=_np.uint32)
        h = _np.array(hashes, dtype=_np.uint32)
        at = _np.minimum(table.searchsorted(h), max(len(table) - 1, 0))
        maybe = (table[at] == h).tolist() if len(table) else [False] * len(vals)
        out = []
        free, values, first = self.free, self.values, self.first
        for v, saved in zip(vals, maybe):
            if saved:
                out.append(self.code_for(v))
                continue
            k = key(v)
            code = extra.get(k)
            if code is None:
                if free:
                    code = free.pop()
                    values[code] = v
                else:
                    code = len(values)
                    values.append(v)
                    if first is not None:
                        first.append(-1)
                extra[k] = code
            out.append(code)
        return out

    def code_for(self, value: Any) -> int:
        k = key(value)
        lookup = self._built()
        if lookup is not None:
            code = lookup.get(k)
        else:
            code = self._probe(value, k)
            if code is _ALL:
                lookup = self.lookup  # builds it
                code = lookup.get(k)
        if code is None:
            if self.free:
                code = self.free.pop()
                self.values[code] = value
            else:
                code = len(self.values)
                self.values.append(value)
                if self.first is not None:
                    self.first.append(-1)
            if lookup is not None:
                lookup[k] = code
            else:
                self._extra[k] = code
        return code

    def _release(self, code: int) -> None:
        """No live row holds this value any more: drop it from the dictionary.
        (Only with postings, which know when a value's last row goes.)"""
        lookup = self._built()
        if lookup is None and self._extra is None:
            lookup = self.lookup  # builds it
        if lookup is not None:
            del lookup[key(self.values[code])]
        else:
            self._extra.pop(key(self.values[code]), None)
        self.values[code] = None
        self.free.append(code)

    def add_row(self, code: int, row: int) -> None:
        first = self.first
        if first is None:
            return
        f = first[code]
        if f == -1:
            first[code] = row
        elif f == -2:
            self.bits[code].add(row)
        else:
            self.bits[code] = Bitmap((f, row) if f < row else (row, f))
            first[code] = -2

    def remove_row(self, code: int, row: int) -> None:
        first = self.first
        if first is None:
            return
        f = first[code]
        if f == row:
            first[code] = -1
            self._release(code)
        elif f == -2:
            rows = self.bits[code]
            rows.discard(row)
            if len(rows) == 1:
                first[code] = rows.min()
                del self.bits[code]

    def count(self, code: int) -> int:
        """Rows holding this code (an upper bound without postings)."""
        first = self.first
        if first is None:
            return len(self.codes)
        f = first[code]
        if f >= 0:
            return 1
        return 0 if f == -1 else len(self.bits[code])

    def rows(self, code: int) -> Iterable[int]:
        """Rows holding this code. Without postings this may include dead rows."""
        first = self.first
        if first is None:
            return K.scan(self.codes, code)
        f = first[code]
        if f >= 0:
            return (f,)
        return () if f == -1 else self.bits[code]

    def bitmap(self, code: int) -> Bitmap:
        """Rows holding this code as a bitmap (postings only)."""
        f = self.first[code]
        if f >= 0:
            return Bitmap((f,))
        return Bitmap() if f == -1 else self.bits[code]

    def build_postings(self, eids) -> None:
        first, multi = K.postings(self.codes, len(self.values), eids)
        self.first = first
        self.bits = {c: Bitmap(rows) for c, rows in multi.items()}

    def nbytes(self) -> int:
        """Bytes the row sets keep outside Python's allocator."""
        from ._bits import nbytes
        try:
            bits = object.__getattribute__(self, "bits")  # not loaded: nothing to count
        except AttributeError:
            return 0
        return sum(nbytes(b) for b in bits.values()) if bits else 0


def _touch(col: Column, row: int, code: int) -> None:
    """Note that a row's value in this column changed after its range order
    was built. Past PATCH rows (or a sixteenth of the order) the order goes."""
    o = col.order
    t = o.touched
    if row not in t:
        if len(t) >= PATCH or len(t) * 16 > len(o.order) + 256:
            col.order = None
            return
        t[row] = code
        o._moved = None


class Store:
    """The records of one shape, packed field by field."""

    __slots__ = ("eids", "cols", "live", "version", "frozen", "saved", "dirty")

    def __init__(self, width: int, postings: bool) -> None:
        self.eids = array("I")  # row -> record id, 0 for a dead row
        self.cols = [Column(postings) for _ in range(width)]
        self.live = 0
        self.version = 0  # bumped by every add or change, for cached range orders
        self.frozen = False  # codes and ids are read-only views of a mapped file
        self.saved = 0  # rows already in the file this store was saved to
        self.dirty: set[int] = set()  # saved rows changed or killed since

    # ------------------------------------------------------------ changes
    def thaw(self) -> None:
        """Copy codes and ids out of the mapped file so they can change."""
        if self.frozen:
            self.eids = _copy(self.eids)
            for col in self.cols:
                col.codes = _copy(col.codes)
            self.frozen = False

    def add(self, eid: int, values: Iterable[Any]) -> int:
        if self.frozen:
            self.thaw()
        row = len(self.eids)
        self.eids.append(eid)
        for col, value in zip(self.cols, values):
            lookup = col._built()
            code = None if lookup is None else lookup.get(value if type(value) is not float else key(value))
            if code is None:
                code = col.code_for(value)
            col.codes.append(code)
            if col.order is not None:
                _touch(col, row, -1)
            first = col.first
            if first is not None:
                if first[code] == -1:
                    first[code] = row
                else:
                    col.add_row(code, row)
        self.live += 1
        self.version += 1
        return row

    def add_many(self, items: list) -> None:
        """add() for many (record id, values) at once, a column at a time:
        the same codes, rows and row sets, with less work for each row."""
        if not items:
            return
        if self.frozen:
            self.thaw()
        start = len(self.eids)
        self.eids.extend([e for e, _ in items])
        for pos, col in enumerate(self.cols):
            vals = [v[pos] for _, v in items]
            lookup = col._built()
            code_for = col.code_for
            if lookup is not None:
                get = lookup.get
                codes = []
                for v in vals:
                    c = get(v if type(v) is not float else key(v))
                    codes.append(code_for(v) if c is None else c)
            else:
                codes = col.codes_for(vals)
            col.codes.extend(codes)
            for row in range(start, start + len(codes)):
                if col.order is None:
                    break
                _touch(col, row, -1)
            first = col.first
            if first is not None:
                add_row = col.add_row
                for row, code in enumerate(codes, start):
                    if first[code] == -1:
                        first[code] = row
                    else:
                        add_row(code, row)
        self.live += len(items)
        self.version += len(items)

    def kill(self, row: int) -> None:
        if self.frozen:
            self.thaw()
        for col in self.cols:
            if col.order is not None:
                _touch(col, row, col.codes[row])
            col.remove_row(col.codes[row], row)
        self.eids[row] = 0
        self.live -= 1
        self.version += 1
        if row < self.saved:
            self.dirty.add(row)

    def set(self, row: int, pos: int, value: Any) -> None:
        if self.frozen:
            self.thaw()
        col = self.cols[pos]
        old = col.codes[row]
        code = col.code_for(value)
        if code != old:
            if col.order is not None:
                _touch(col, row, old)
            col.remove_row(old, row)
            col.codes[row] = code
            col.add_row(code, row)
            self.version += 1
            if row < self.saved:
                self.dirty.add(row)

    # -------------------------------------------------------------- reads
    def values(self, row: int) -> tuple:
        return tuple([col.values[col.codes[row]] for col in self.cols])

    def live_rows(self) -> Bitmap:
        return Bitmap(r for r, e in enumerate(self.eids) if e)

    def code(self, pos: int, value: Any) -> int | None:
        return self.cols[pos].code_of(value)

    def count(self, pos: int, value: Any) -> int:
        code = self.code(pos, value)
        return 0 if code is None else self.cols[pos].count(code)

    def bitmap(self, pos: int, value: Any) -> Bitmap:
        """Live rows whose field ``pos`` holds this stored value."""
        col = self.cols[pos]
        code = col.code_of(value)
        if code is None:
            return Bitmap()
        if col.first is not None:
            return col.bitmap(code)
        eids = self.eids
        return Bitmap(r for r in K.scan(col.codes, code) if eids[r])

    def eids_with(self, pos: int, value: Any) -> Iterable[int]:
        """Ids of the live records whose field ``pos`` holds this stored value."""
        col = self.cols[pos]
        code = col.code_of(value)
        if code is None:
            return ()
        eids = self.eids
        if col.first is not None:  # row sets hold live rows only
            return map(eids.__getitem__, col.rows(code))
        return [e for e in map(eids.__getitem__, col.rows(code)) if e]

    def find(self, values: tuple) -> list[int]:
        """Live rows holding exactly these values."""
        eids = self.eids
        if not self.cols:
            return [r for r, e in enumerate(eids) if e]
        codes = []
        for col, value in zip(self.cols, values):
            code = col.code_of(value)
            if code is None:  # a value never seen here: nothing can match
                return []
            codes.append(code)
        cols = self.cols
        counts = [c.count(k) for c, k in zip(cols, codes)]
        best = min(range(len(codes)), key=counts.__getitem__)
        if counts[best] == 0:
            return []
        if counts[best] <= SMALL or cols[0].first is None:
            rows = array("I", cols[best].rows(codes[best]))
            return list(K.match_rows(rows, [c.codes for c in cols], codes, eids))
        found = cols[best].bitmap(codes[best])
        for i in sorted(range(len(codes)), key=counts.__getitem__)[1:]:
            found = found & cols[i].bitmap(codes[i])
            if not found:
                return []
        return list(found)

    # ------------------------------------------------------------ ranges
    def sorted(self, pos: int) -> tuple:
        """(sorted distinct values, their codes, row order, rank starts) of one
        column, exact as of now. The live rows holding the values of ranks
        lo..hi-1 are ``order[starts[lo]:starts[hi]]``."""
        o = self._order(pos)
        if o.touched:
            o = self._build(pos)
        return o.values, o.codes, o.order, o.starts

    def _order(self, pos: int) -> _Order:
        o = self.cols[pos].order
        return self._build(pos) if o is None else o

    def _build(self, pos: int) -> _Order:
        col = self.cols[pos]
        values = col.values
        n = len(values)
        if col.free:
            free = set(col.free)
            codes = [c for c in range(n) if c not in free]
        else:
            codes = list(range(n))
        codes.sort(key=values.__getitem__)
        rank = K.invert(codes, max(n, 1))
        order, starts = K.counting_sort(col.codes, rank, len(codes), self.eids)
        col.order = _Order(list(map(values.__getitem__, codes)), codes, rank, order, starts)
        return col.order

    def range(self, pos: int, lo: Any = None, hi: Any = None,
              lo_inc: bool = True, hi_inc: bool = True) -> Bitmap:
        """Live rows whose field ``pos`` lies between ``lo`` and ``hi``
        (either may be None for no bound)."""
        o, a, b = self._span(pos, lo, hi, lo_inc, hi_inc)
        rows = Bitmap(o.order[o.starts[a]:o.starts[b]]) if a < b else Bitmap()
        if o.touched:
            rows -= o.moved()
            now = self._now_in(pos, o, lo, hi, lo_inc, hi_inc)
            if now:
                rows |= Bitmap(now)
        return rows

    def range_count(self, pos: int, lo: Any = None, hi: Any = None,
                    lo_inc: bool = True, hi_inc: bool = True) -> int:
        o, a, b = self._span(pos, lo, hi, lo_inc, hi_inc)
        n = o.starts[b] - o.starts[a] if a < b else 0
        if o.touched:
            rank = o.rank
            n -= sum(1 for c in o.touched.values() if c >= 0 and a <= rank[c] < b)
            n += len(self._now_in(pos, o, lo, hi, lo_inc, hi_inc))
        return n

    def _span(self, pos: int, lo: Any, hi: Any, lo_inc: bool, hi_inc: bool) -> tuple:
        o = self._order(pos)
        values = o.values
        a = 0 if lo is None else (bisect_left if lo_inc else bisect_right)(values, lo)
        b = len(values) if hi is None else (bisect_right if hi_inc else bisect_left)(values, hi)
        return o, a, b

    def _now_in(self, pos: int, o: _Order, lo: Any, hi: Any, lo_inc: bool, hi_inc: bool) -> list:
        """The changed rows that are live and in range now."""
        eids, col = self.eids, self.cols[pos]
        codes, values = col.codes, col.values
        out = []
        for r in o.touched:
            if not eids[r]:
                continue
            v = values[codes[r]]
            if lo is not None and (v < lo if lo_inc else v <= lo):
                continue
            if hi is not None and (v > hi if hi_inc else v >= hi):
                continue
            out.append(r)
        return out

    def among(self, pos: int, values: Iterable[Any]) -> Bitmap:
        """Live rows whose field ``pos`` holds any of these stored values."""
        return union([self.bitmap(pos, v) for v in values])

    # ------------------------------------------------------------ copies
    def clone(self) -> "Store":
        new = Store(0, False)
        new.eids = array("I", self.eids)
        new.live = self.live
        new.cols = []
        for col in self.cols:
            c = Column(False)
            c.codes = array("I", col.codes)
            c.values = list(col.values)
            c.lookup = dict(col.lookup)
            c.free = list(col.free)
            if col.first is not None:
                c.first = array("i", col.first)
                c.bits = {k: b.copy() for k, b in col.bits.items()}
            new.cols.append(c)
        return new

    def packed(self) -> tuple[array, list, dict[int, int]]:
        """Live rows only, each column's dictionary trimmed to what they use.
        Returns (record ids, [(values, codes)] per column, old row -> new row)."""
        eids = self.eids
        live = array("I", (r for r, e in enumerate(eids) if e))
        moved = {r: n for n, r in enumerate(live)}
        cols = []
        for col in self.cols:
            codes, used = K.remap(col.codes, live)
            vals = col.values
            cols.append(([vals[c] for c in used], codes))
        return array("I", (eids[r] for r in live)), cols, moved

    @classmethod
    def unpack(cls, eids: array, cols: list, postings: bool) -> "Store":
        store = cls(len(cols), postings)
        store.eids = eids
        store.live = len(eids)
        for col, (values, codes) in zip(store.cols, cols):
            col.values = values
            col.codes = codes
            col.lookup = build_lookup(values)
            if postings:
                col.build_postings(eids)
        return store
