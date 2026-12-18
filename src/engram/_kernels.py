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
RECALL = "python"  # where the recall loops below come from: "python" (numpy) or "rust"
# The near-repeat and correction searches (Mind.similar, Mind.corrections):
# the core's Gists and guards, or None for mind.py's own Python versions.
Gists = None
guards = None
# Packing the word index's lists for its copy on disk (Words.save), and
# indexing a new note (Words.put), or None for _words.py's own Python.
pack_lists = None
Indexer = None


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


# ---------------------------------------------------------------- recall
# The loops a recall spends its time in. Their Python versions use numpy (the
# callers do too); the Rust ones take the same arrays and give the same
# answers, to the last bit where the docstring says so.

def hamming_top(bits, words: int, q, want: int, alive=None):
    """The rows whose gist is nearest the query's: bits that differ, over
    ``words`` 64-bit words per row stored word by word (``bits`` is words x n).
    The smallest distance that covers ``want`` live rows, and every live row at
    or under it. Rows come back sorted (numpy uint32)."""
    import numpy as np
    bits = bits.reshape(words, -1)
    n = bits.shape[1]
    acc = np.zeros(n, np.uint16)
    buf, part = np.empty(n, np.uint64), np.empty(n, np.uint8)
    for j in range(words):
        np.bitwise_xor(bits[j], q[j], out=buf)
        np.bitwise_count(buf, out=part)
        acc += part
    live = n if alive is None else int(np.count_nonzero(alive))
    if alive is not None:
        acc[~alive.astype(bool)] = np.iinfo(acc.dtype).max
    if want >= live:
        return (np.arange(n) if alive is None else np.flatnonzero(alive)).astype(np.uint32)
    count = np.bincount(acc, minlength=1)
    cut = int(np.searchsorted(np.cumsum(count), want))
    return np.flatnonzero(acc <= cut).astype(np.uint32)


SIGN_STEPS = 8191  # the query's largest number, rounded for sign_top's table


def sign_lut(q, words: int):
    """sign_top's table for query ``q``: for each byte of a gist (signs packed
    eight to a byte, first number in the top bit) and each of its 256 values,
    the sum of the query's numbers, rounded to whole numbers, over the bits
    set. numpy int32, words * 8 * 256."""
    import numpy as np
    q = np.asarray(q, dtype=np.float64)
    top = float(np.abs(q).max()) if len(q) else 0.0
    qi = np.zeros(words * 64, np.int64)
    if top > 0:
        qi[:len(q)] = np.rint(q * (SIGN_STEPS / top))
    on = (np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1  # 256 x 8, top bit first
    return (on @ qi.reshape(-1, 8).T).T.astype(np.int32).ravel()


def sign_top(bits, words: int, lut, want: int, alive=None, rows=None):
    """The rows whose gist scores best against the query: each row's score is
    ``lut[b * 256 + byte b]`` summed over its gist's bytes (sign_lut makes the
    table: the query's dot product with the row's signs). Every row, or only
    ``rows``; dead rows left out; the ``want`` best and any tied with the last.
    Rows come back sorted (numpy uint32)."""
    import numpy as np
    bits = bits.reshape(words, -1)
    n = bits.shape[1]
    pick = None if rows is None else np.asarray(rows, dtype=np.int64)
    by = bits.view(np.uint8).reshape(words, n, 8)  # little-endian: byte k of word j is gist byte 8j + k
    t = np.asarray(lut, dtype=np.int32).reshape(words * 8, 256)
    score = np.zeros(n if pick is None else len(pick), np.int32)
    for j in range(words):
        col = by[j] if pick is None else by[j][pick]
        for k in range(8):
            score += t[8 * j + k][col[:, k]]
    where = np.arange(len(score)) if pick is None else pick
    if alive is not None:
        ok = alive.astype(bool)[where]
        where, score = where[ok], score[ok]
    if want <= 0:
        return np.zeros(0, np.uint32)
    if want < len(score):
        cut = np.partition(score, len(score) - want)[len(score) - want]
        where = where[score >= cut]
    return np.sort(where).astype(np.uint32)


def dot_q8(q8, dim: int, scale, q, rows=None):
    """Cosine similarity of the query with 8-bit vectors (row r's numbers are
    ``q8[r] * scale[r]``): every row, or only ``rows``. numpy float32."""
    import numpy as np
    m = q8.reshape(-1, dim)
    if rows is not None:
        return (m[rows].astype(np.float32) @ q) * scale[rows]
    out = np.empty(len(m), np.float32)
    for a in range(0, len(m), 65536):  # a piece at a time: the copy stays small
        out[a:a + 65536] = (m[a:a + 65536].astype(np.float32) @ q) * scale[a:a + 65536]
    return out


def decayed(strength, touch, ids, now: float, half_life: float):
    """Each note's strength decayed to ``now``: ``s * pow(0.5, max(0, now -
    touch) / half_life)``, with Python's own pow (the C library's), so the
    numbers match one note's, to the last bit."""
    import numpy as np
    gone = np.maximum(0.0, now - touch[ids]) / half_life
    return strength[ids] * _half_pow()(0.5, gone).astype(np.float64)


_HP = None


def _half_pow():
    global _HP
    if _HP is None:
        import math
        import numpy as np
        _HP = np.frompyfunc(math.pow, 2, 1)  # pow over arrays, one C call each
    return _HP


def score_words(score, seen, lens, ids, tfs, weight: float, k0: float, kl: float,
                closed: bool, mask=None):
    """One word's list added to the running scores (BM25). Before the cut
    (``closed`` false) notes past the end, with no length (-1) or left out by
    ``mask`` are skipped, and the notes met for the first time are marked in
    ``seen`` and returned; after it only notes already seen are scored."""
    import numpy as np
    cap = len(lens)
    if len(ids) and int(ids.max()) >= cap:
        ok = ids < cap
        ids, tfs = ids[ok], tfs[ok]
    if closed:
        pick = seen[ids]
        i2, t2 = ids[pick], tfs[pick]
        score[i2] += weight * t2 / (t2 + k0 + kl * lens[i2])
        return None
    m = lens[ids]
    ok = m >= 0
    if mask is not None:
        ok &= mask[ids]
    i2, t2, m2 = ids[ok], tfs[ok], m[ok]
    score[i2] += weight * t2 / (t2 + k0 + kl * m2)
    new = i2[~seen[i2]]
    seen[new] = True
    return new


# The pure-Python versions, kept under their names whichever ones are used.
PY = {"scan": scan, "counting_sort": counting_sort, "match_rows": match_rows,
      "remap": remap, "postings": postings, "hamming_top": hamming_top, "sign_top": sign_top,
      "dot_q8": dot_q8,
      "decayed": decayed, "score_words": score_words}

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

    if _core is not None and getattr(_core, "API", None) == 1 and getattr(_core, "GIST", 0) >= 2:
        Gists = _core.Gists
        guards = _core.guards

    if _core is not None and getattr(_core, "API", None) == 1 and getattr(_core, "WORDS", 0) >= 1:
        pack_lists = _core.pack_lists
        Indexer = _core.Indexer

    if _core is not None and getattr(_core, "API", None) == 1 and getattr(_core, "RECALL", 0) >= 1:
        try:
            import numpy as _np
        except ImportError:  # pragma: no cover - depends on the machine
            _np = None
    else:
        _np = None
    if _np is not None:

        def hamming_top(bits, words: int, q, want: int, alive=None):  # noqa: F811
            return _np.frombuffer(_core.hamming_top(
                bits, words, q, want, None if alive is None else alive.view(_np.uint8)), _np.uint32)

        if getattr(_core, "RECALL", 0) >= 2:

            def sign_top(bits, words: int, lut, want: int, alive=None, rows=None):  # noqa: F811
                return _np.frombuffer(_core.sign_top(
                    bits, words, _np.ascontiguousarray(lut, dtype=_np.int32), want,
                    None if alive is None else alive.view(_np.uint8),
                    None if rows is None else _np.ascontiguousarray(rows, dtype=_np.int64)), _np.uint32)

        def dot_q8(q8, dim: int, scale, q, rows=None):  # noqa: F811
            if rows is not None:
                rows = _np.ascontiguousarray(rows, dtype=_np.int64)
            return _np.frombuffer(_core.dot_q8(q8, dim, scale, _np.ascontiguousarray(q, dtype=_np.float32),
                                               rows), _np.float32)

        def _decayed_rust(strength, touch, ids, now: float, half_life: float):
            return _np.frombuffer(_core.decayed(strength, touch, _np.ascontiguousarray(ids, dtype=_np.int64),
                                                float(now), float(half_life)), _np.float64)

        def score_words(score, seen, lens, ids, tfs, weight: float, k0: float, kl: float,  # noqa: F811
                        closed: bool, mask=None):
            new = _core.score_words(score, seen.view(_np.uint8), lens,
                                    _np.ascontiguousarray(ids, dtype=_np.int64),
                                    _np.ascontiguousarray(tfs, dtype=_np.float64),
                                    float(weight), float(k0), float(kl), bool(closed),
                                    None if mask is None else _np.ascontiguousarray(mask).view(_np.uint8))
            return None if closed else _np.frombuffer(new, _np.int64)

        def _same_pow() -> bool:
            """Whether the compiled pow is the one Python uses, on a spread of
            numbers (a different C library could differ in the last bit)."""
            g = _np.random.default_rng(7)
            s, t = g.random(4096) * 9, g.random(4096) * 4e6
            ids = _np.arange(4096, dtype=_np.int64)
            try:
                return bool(_np.array_equal(_decayed_rust(s, t, ids, 3e6, 2.6e6),
                                            PY["decayed"](s, t, ids, 3e6, 2.6e6)))
            except ValueError:
                return False

        if _same_pow():
            decayed = _decayed_rust  # noqa: F811
        RECALL = "rust"
