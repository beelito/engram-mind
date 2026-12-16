"""Row sets for the value index: compressed bitmaps when pyroaring is installed.

Each stored value that more than one record holds keeps the set of rows
holding it. With the optional ``pyroaring`` package those sets are Roaring
bitmaps: compressed, and fast to intersect, so a search on several fields is
a few bitmap ANDs. Without it, a small pure-Python class with the same
methods keeps the rows as a sorted packed array.

Set ``ENGRAM_PURE=1`` (or ``ENGRAM_NO_ROARING=1``) before importing engram to
force the pure-Python version.
"""
from __future__ import annotations

import os
from array import array
from bisect import bisect_left
from typing import Iterable, Iterator

BACKEND = "python"
_force_pure = os.environ.get("ENGRAM_PURE") == "1" or os.environ.get("ENGRAM_NO_ROARING") == "1"

if not _force_pure:
    try:
        from pyroaring import BitMap as Bitmap  # type: ignore[assignment]

        BACKEND = "roaring"
    except ImportError:  # pragma: no cover - depends on the environment
        pass

if BACKEND == "python":

    class Bitmap:  # type: ignore[no-redef]
        """Rows kept sorted in a packed array: the methods engram uses of a
        Roaring bitmap, in plain Python."""

        __slots__ = ("_a",)

        def __init__(self, rows: Iterable[int] = ()) -> None:
            if isinstance(rows, Bitmap):
                self._a = array("I", rows._a)
            else:
                a = array("I", rows)
                if any(a[i] >= a[i + 1] for i in range(len(a) - 1)):
                    a = array("I", sorted(set(a)))
                self._a = a

        def add(self, row: int) -> None:
            a = self._a
            if not a or a[-1] < row:
                a.append(row)
                return
            i = bisect_left(a, row)
            if a[i] != row:
                a.insert(i, row)

        def discard(self, row: int) -> None:
            a = self._a
            i = bisect_left(a, row)
            if i < len(a) and a[i] == row:
                del a[i]

        def __contains__(self, row: object) -> bool:
            a = self._a
            i = bisect_left(a, row)  # type: ignore[arg-type]
            return i < len(a) and a[i] == row

        def __len__(self) -> int:
            return len(self._a)

        def __iter__(self) -> Iterator[int]:
            return iter(self._a)

        def __bool__(self) -> bool:
            return bool(self._a)

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Bitmap) and self._a == other._a

        def __repr__(self) -> str:
            return f"Bitmap({list(self._a)})"

        def min(self) -> int:
            return self._a[0]

        def copy(self) -> "Bitmap":
            return Bitmap(self)

        def to_array(self) -> array:
            return array("I", self._a)

        def __and__(self, other: "Bitmap") -> "Bitmap":
            small, big = (self, other) if len(self) <= len(other) else (other, self)
            out = Bitmap()
            b, n = big._a, len(big._a)
            keep = out._a.append
            for row in small._a:
                i = bisect_left(b, row)
                if i < n and b[i] == row:
                    keep(row)
            return out

        def __or__(self, other: "Bitmap") -> "Bitmap":
            out = Bitmap()
            out._a = array("I", sorted(set(self._a).union(other._a)))
            return out

        def __sub__(self, other: "Bitmap") -> "Bitmap":
            out = Bitmap()
            drop = set(other._a)
            out._a = array("I", (r for r in self._a if r not in drop))
            return out

        def __iand__(self, other: "Bitmap") -> "Bitmap":
            self._a = (self & other)._a
            return self

        def __ior__(self, other: "Bitmap") -> "Bitmap":
            self._a = (self | other)._a
            return self

        def __getstate__(self) -> bytes:
            return self._a.tobytes()

        def __setstate__(self, state: bytes) -> None:
            self._a = array("I")
            self._a.frombytes(state)


def union(maps: Iterable[Bitmap]) -> Bitmap:
    """All rows in any of these sets."""
    maps = list(maps)
    if not maps:
        return Bitmap()
    if len(maps) == 1:
        return maps[0]
    if BACKEND == "roaring":
        return Bitmap.union(*maps)
    rows: set[int] = set()
    for m in maps:
        rows.update(m)
    return Bitmap(sorted(rows))


def nbytes(m: Bitmap) -> int:
    """Memory a row set uses for its rows (roaring keeps them outside Python's
    allocator, so tracemalloc does not see them)."""
    if BACKEND == "roaring":
        s = m.get_statistics()
        return (s["n_bytes_array_containers"] + s["n_bytes_run_containers"]
                + s["n_bytes_bitset_containers"] + 16 * s["n_containers"] + 48)
    return 0  # pure-Python arrays are counted by tracemalloc already


def dumps(m: Bitmap) -> bytes:
    """A row set as bytes, for saving to a file."""
    return m.serialize() if BACKEND == "roaring" else m.__getstate__()


def loads(data: bytes) -> Bitmap:
    if BACKEND == "roaring":
        return Bitmap.deserialize(data)
    m = Bitmap.__new__(Bitmap)
    m.__setstate__(data)
    return m
