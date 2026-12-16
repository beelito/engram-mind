"""The loops that run over every row of a column.

Each one has a pure-Python version here. When the optional compiled core
(``engram_core``, built from the ``core/`` folder with maturin) is installed,
the same functions come from Rust instead. They take and return the same
things, so nothing else in engram knows which ones it got.

Codes arrive as anything with the buffer protocol holding unsigned 32-bit
integers (an ``array("I")`` or a ``memoryview`` of a mapped file); rows come
back as ``array("I")``.

Set ``ENGRAM_PURE=1`` (or ``ENGRAM_NO_RUST=1``) before importing engram to
use the Python versions.
"""
from __future__ import annotations

import os
from array import array
from collections import deque
from typing import Sequence

BACKEND = "python"


def _rows(data: bytes) -> array:
    out = array("I")
    out.frombytes(data)
    return out


def scan(codes, code: int) -> array:
    """Rows whose code is ``code``."""
    target = array("I", (code,)).tobytes()
    data = bytes(codes)
    out, i = array("I"), data.find(target)
    while i >= 0:
        if i % 4 == 0:
            out.append(i // 4)
            i = data.find(target, i + 4)
        else:
            i = data.find(target, i + 1)
    return out


def invert(codes: list, n: int) -> array:
    """``rank[c] = k`` for the k-th code of ``codes``, as an array of n."""
    rank = [0] * n
    deque(map(rank.__setitem__, codes, range(len(codes))), maxlen=0)  # a loop in C
    return array("I", rank)


def counting_sort(codes, rank, nranks: int, eids) -> tuple[array, array]:
    """Live rows ordered by the rank of their code, and where each rank starts:
    rows of rank k are ``order[starts[k]:starts[k + 1]]``."""
    counts = [0] * (nranks + 1)
    for r, c in enumerate(codes):
        if eids[r]:
            counts[rank[c] + 1] += 1
    for k in range(nranks):
        counts[k + 1] += counts[k]
    starts = array("I", counts)
    pos = counts[:-1]
    order = array("I", [0]) * counts[-1]
    for r, c in enumerate(codes):
        if eids[r]:
            k = rank[c]
            order[pos[k]] = r
            pos[k] += 1
    return order, starts


def match_rows(rows, columns: Sequence, targets: Sequence[int], eids) -> array:
    """The live rows among ``rows`` whose code in every column equals its target."""
    pairs = list(zip(columns, targets))
    return array("I", (r for r in rows
                       if eids[r] and all(col[r] == t for col, t in pairs)))


def remap(codes, live) -> tuple[array, array]:
    """Codes of the ``live`` rows renumbered 0, 1, 2... in order of first use,
    and the old code behind each new one."""
    seen: dict[int, int] = {}
    used = array("I")
    out = array("I")
    for r in live:
        c = codes[r]
        n = seen.get(c)
        if n is None:
            n = seen[c] = len(used)
            used.append(c)
        out.append(n)
    return out, used


def postings(codes, ncodes: int, eids) -> tuple[array, dict[int, array]]:
    """The row lists of a column's live rows: one row per code in ``first``
    (-1 for none, -2 when several), and the rows of every code held more
    than once."""
    first = array("i", [-1]) * ncodes
    multi: dict[int, array] = {}
    for r, c in enumerate(codes):
        if not eids[r]:
            continue
        f = first[c]
        if f == -1:
            first[c] = r
        elif f == -2:
            multi[c].append(r)
        else:
            multi[c] = array("I", (f, r))
            first[c] = -2
    return first, multi


# The pure-Python versions, kept under their names whichever ones are used.
PY = {"scan": scan, "counting_sort": counting_sort, "match_rows": match_rows,
      "remap": remap, "postings": postings}

if not (os.environ.get("ENGRAM_PURE") == "1" or os.environ.get("ENGRAM_NO_RUST") == "1"):
    try:
        import engram_core as _core  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - depends on the environment
        _core = None
    if _core is not None and getattr(_core, "API", None) == 1:

        def scan(codes, code: int) -> array:  # noqa: F811
            return _rows(_core.scan(codes, code))

        def counting_sort(codes, rank, nranks: int, eids) -> tuple[array, array]:  # noqa: F811
            order, starts = _core.counting_sort(codes, rank, nranks, eids)
            return _rows(order), _rows(starts)

        def match_rows(rows, columns: Sequence, targets: Sequence[int], eids) -> array:  # noqa: F811
            return _rows(_core.match_rows(rows, list(columns), list(targets), eids))

        def remap(codes, live) -> tuple[array, array]:  # noqa: F811
            out, used = _core.remap(codes, live)
            return _rows(out), _rows(used)

        def postings(codes, ncodes: int, eids) -> tuple[array, dict[int, array]]:  # noqa: F811
            first, multi = _core.postings(codes, ncodes, eids)
            f = array("i")
            f.frombytes(first)
            return f, {c: _rows(b) for c, b in multi.items()}

        BACKEND = "rust"
