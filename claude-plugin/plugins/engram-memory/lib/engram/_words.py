"""The word index behind :meth:`engram.Mind.recall`.

BM25 over each note's words, with two things a plain index lacks:

* **It skips what cannot win.** The query's words are scored rarest first.
  Once the words left could not lift a note that has not been seen yet above
  the ones already found, the common words only add to the notes already in
  hand instead of walking their long lists (the "MaxScore" idea). The answer
  is the same as scoring every note; it just touches far fewer.
* **It is saved.** A copy goes next to the memory file (``<file>.words``), so
  opening a memory reads the index instead of rebuilding it. The copy only
  has to be roughly current: on open, notes added, changed or forgotten since
  it was written are found from the memory's own version counts and patched
  in. A missing, damaged or foreign copy is simply rebuilt.
"""
from __future__ import annotations

import heapq
import math
import os
import pickle
import re
import unicodedata
import zlib
from array import array
from collections import Counter
from itertools import accumulate
from typing import Any, Iterable

from . import _kernels

try:  # scores whole lists at once when numpy is there; plain Python otherwise
    import numpy as _np
except ImportError:  # pragma: no cover - numpy is optional
    _np = None

_WORD = re.compile(r"[^\W_]+")  # letters and digits in any script, so "città" and "Москва" are words too
STOP = frozenset(
    "a an and are as at be but by for from has have i if in into is it its of on or "
    "that the their them they this to was we were what when where which who will with "
    "you your our about did do does how many much why whose here there "
    # the commonest words of a few other languages, leaving out any that mean something
    # in English or as a short name in tech ("come", "dove", "die", "mit", "pour", "os",
    # "nas", "ci", "est", "em"...), so English recall does not move
    "e il lo gli la le l un una uno di del della dello delle degli dei al alla alle ai "
    "agli dal dalla dai nel nella nei negli sul sulla che chi non sono ho hai ha abbiamo "
    "avete hanno questo questa questi quello quella quelli perche quando "
    "cosa anche tra fra con su da mio mia tuo tua suo sua nostro loro "
    "el los las y una unos unas que se por para pero muy sus "
    "les une au aux cette ces qui pas sur avec dans je nous vous ils elle "
    "der das dem ein eine einer und ist sind nicht von zu auf ich wir "
    "uma nao".split())
TOKENS = 3  # bump when words() changes: saved indexes made with older words are rebuilt


_NOMARK = re.compile("[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]")  # combining accents


def _fold(text: str) -> str:
    """Lower case with the accents taken off ("Perché" -> "perche"), so a word
    matches however it was typed. Scripts without accents pass through."""
    text = unicodedata.normalize("NFKD", text.casefold())
    return _NOMARK.sub("", text)


def _dense(ch: str) -> bool:
    """Chinese, Japanese and Korean, written with no spaces between words."""
    o = ord(ch)
    return 0x2E80 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF


def words(text: str) -> list[str]:
    """Lower-case word stems, without the commonest words.

    English text goes the old, fast way. Any other text is folded first (case
    and accents off), and a run of Chinese, Japanese or Korean is cut into
    overlapping pairs of characters, the usual stand-in for words there."""
    if not text.isascii():
        return _words_folded(text)
    out = []
    for w in _WORD.findall(text.lower()):
        if w in STOP:
            continue
        for end in ("ing", "ed", "es", "s"):
            if len(w) > len(end) + 3 and w.endswith(end):
                w = w[: -len(end)]
                break
        if len(w) > 4 and w.endswith("e"):
            w = w[:-1]
        out.append(w)
    return out


def _words_folded(text: str) -> list[str]:
    """words() for text with anything beyond plain ASCII in it."""
    found = []
    for w in _WORD.findall(_fold(text)):
        if w.isascii() or not any(_dense(c) for c in w):
            found.append(w)
        else:
            found.extend(_pairs(w))
    out = []
    for w in found:
        if w in STOP:
            continue
        if w.isascii():  # the same English stem rules as words()
            for end in ("ing", "ed", "es", "s"):
                if len(w) > len(end) + 3 and w.endswith(end):
                    w = w[: -len(end)]
                    break
            if len(w) > 4 and w.endswith("e"):
                w = w[:-1]
        out.append(w)
    return out


def _pairs(w: str) -> list[str]:
    """Split a token at the edges of dense script, and dense runs into pairs."""
    out, run, kind = [], "", None
    for c in w + " ":
        k = _dense(c) if c != " " else None
        if k != kind and run:
            if kind:
                out.extend([run] if len(run) == 1 else [run[i:i + 2] for i in range(len(run) - 1)])
            else:
                out.append(run)
            run = ""
        kind = k
        run += c if c != " " else ""
    return out


_INDEXER: list = []


def _indexer():
    """The compiled core's Indexer, made once (it keeps STOP)."""
    if not _INDEXER or _INDEXER[0][0] is not _kernels.Indexer:
        _INDEXER[:] = [(_kernels.Indexer, _kernels.Indexer(sorted(STOP)))]
    return _INDEXER[0][1]


def note_terms(note: Any) -> Counter:
    """The words a note is found by: its text, subject, kind and tags."""
    return Counter(words(f"{note.text} {note.subject} {note.kind} {note.tags}"))


MAGIC = b"ENGRAMW\x00\x02"
CHUNK = 1 << 16  # postings are saved in pieces this size, each unpacked only when a word in it is read
# zlib level for the lists: 1 packs a million notes' lists in a sixth of the
# time 6 takes, for a file about 7% bigger. Any level reads back the same.
LEVEL = 1
BULK_COPY = True  # copy untouched lists with numpy in one go (the same bytes as one by one)
KEEP_CHUNKS = 64  # unpacked pieces kept at once (4 MB); older ones are unpacked again when wanted


class _Chunked:
    """Bytes saved as separately compressed pieces of CHUNK bytes; slicing
    unpacks only the pieces the slice covers."""

    __slots__ = ("_parts", "_got")

    def __init__(self, parts: list) -> None:
        self._parts = parts
        self._got: dict[int, bytes] = {}  # pieces unpacked lately, oldest use first

    def _part(self, i: int) -> bytes:
        got = self._got.pop(i, None)
        if got is None:
            got = zlib.decompress(self._parts[i])
            if len(self._got) >= KEEP_CHUNKS:
                del self._got[next(iter(self._got))]
        self._got[i] = got
        return got

    def __getitem__(self, s: slice) -> bytes:
        a, b = s.start, s.stop
        if a >= b:
            return b""
        first, last = a // CHUNK, (b - 1) // CHUNK
        if first == last:
            return self._part(first)[a - first * CHUNK:b - first * CHUNK]
        out = bytearray(self._part(first)[a - first * CHUNK:])
        for i in range(first + 1, last):
            out += self._part(i)
        out += self._part(last)[:b - last * CHUNK]
        return bytes(out)

    @staticmethod
    def pack(data: bytes) -> list:
        starts = range(0, len(data), CHUNK)
        view = memoryview(data)
        if len(starts) < 8:
            return [zlib.compress(view[a:a + CHUNK], LEVEL) for a in starts]
        # zlib lets go of the interpreter while it works, so pieces pack side by side
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            return list(pool.map(lambda a: zlib.compress(view[a:a + CHUNK], LEVEL), starts))


_INT_TYPES = (int,) if _np is None else (int, _np.integer)


class _Lens:
    """note id -> number of words, as one numpy array (-1 for no note): the
    dictionary it stands in for costs about ten times the memory, and takes a
    tenth of a second to build at a million notes."""

    __slots__ = ("a", "n")

    def __init__(self, a=None, n: int = 0) -> None:
        self.a = _np.full(0, -1.0) if a is None else a
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __contains__(self, nid: Any) -> bool:
        a = self.a
        if type(nid) is not int and not isinstance(nid, _INT_TYPES):
            return False
        return 0 <= nid < len(a) and a[nid] >= 0

    def __getitem__(self, nid: int) -> int:
        if not (0 <= nid < len(self.a)) or self.a[nid] < 0:
            raise KeyError(nid)
        return int(self.a[nid])

    def get(self, nid: int, default: Any = None) -> Any:
        return self[nid] if nid in self else default

    def __setitem__(self, nid: int, n: int) -> None:
        a = self.a
        if nid >= len(a):
            a = self.a = _np.concatenate((a, _np.full(max(nid + 1 - len(a), len(a) // 2 + 1024), -1.0)))
        if a[nid] < 0:
            self.n += 1
        a[nid] = n

    def pop(self, nid: int) -> int:
        got = self[nid]
        self.a[nid] = -1.0
        self.n -= 1
        return got

    def ids(self):
        """The note ids held, ascending, as a numpy array."""
        return _np.flatnonzero(self.a >= 0)

    def __iter__(self):
        return iter(self.ids().tolist())

    def keys(self) -> set:
        return set(self)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, (_Lens, dict)):
            return dict(self.items()) == dict(other.items())
        return NotImplemented

    __hash__ = None

    def values(self) -> list:
        return self.a[self.a >= 0].astype(_np.int64).tolist()

    def items(self):
        got = self.ids()
        return zip(got.tolist(), self.a[got].astype(_np.int64).tolist())


class Words:
    """BM25 over notes, kept in step with a memory as it changes."""

    K1, B = 1.2, 0.75

    def __init__(self) -> None:
        self.lens: Any = {} if _np is None else _Lens()  # note id -> number of words
        self.total = 0  # sum of lens
        self.post: dict[str, dict[int, int]] = {}  # word -> {note id: count}
        self.stat: dict[str, list[int]] = {}  # word -> [most counts, fewest words]: score bounds
        self.vers: dict[int, int] = {}  # version indexed, for notes with more than one
        self.changes = 0  # puts and drops since the copy on disk
        self.dropped = 0  # notes dropped whose words are still in the lists
        self._packed: tuple | None = None  # words still as read from disk
        self._arr: dict[str, tuple] = {}  # word -> (note ids, counts) as numpy arrays, for scoring
        self._scratch = None  # numpy scores and marks, reused by each search
        # Changes to words still packed as read from disk, kept beside the
        # packed list instead of unpacking it: word -> [{note id: count} added,
        # {note ids} taken out]. A remember then costs its own words, not the
        # length of every list they are in.
        self._pend: dict[str, list] = {}

    # ------------------------------------------------------------ changes
    def _list(self, w: str) -> dict[int, int] | None:
        d = self.post.get(w)
        if d is None and self._packed is not None:
            where, offs, gaps, tfs, most, fewest = self._packed
            i = where.pop(w, None)
            if i is not None:
                a, b = offs[i], offs[i + 1]
                g = array("I")
                g.frombytes(gaps[4 * a:4 * b])
                d = self.post[w] = dict(zip(accumulate(g), tfs[a:b]))
                if w not in self.stat:
                    self.stat[w] = [most[i], fewest[i]]
                pend = self._pend.pop(w, None)
                if pend is not None:
                    added, gone = pend
                    for nid in gone:
                        d.pop(nid, None)
                    d.update(added)
        return d

    def _pending(self, w: str) -> list | None:
        """The changes kept beside a word's packed list, if it is still packed."""
        pend = self._pend.get(w)
        if pend is None and w not in self.post and self._packed is not None:
            where, most, fewest = self._packed[0], self._packed[4], self._packed[5]
            i = where.get(w)
            if i is not None:
                pend = self._pend[w] = [{}, set()]
                if w not in self.stat:
                    self.stat[w] = [most[i], fewest[i]]
        return pend

    def _unlist(self, nid: int, old: Any) -> None:
        """Take a note's words out of the lists."""
        if old is not None:
            for w in note_terms(old):
                pend = self._pending(w)
                if pend is not None:
                    if pend[0].pop(nid, None) is None:
                        pend[1].add(nid)
                    self._arr.pop(w, None)
                    continue
                d = self._list(w)
                if d:
                    d.pop(nid, None)
                    self._arr.pop(w, None)
            return
        self._arr.clear()
        for w in list(self.post) + list(self._packed[0] if self._packed else ()):
            d = self._list(w)
            if d:
                d.pop(nid, None)

    def put(self, nid: int, note: Any, old: Any = None, version: int = 1) -> None:
        """Index a note. ``old`` is what it said before, when it was indexed already."""
        if nid in self.lens:
            self._unlist(nid, old)
            self.total -= self.lens.pop(nid)
        if self._packed is None and not self._pend and _kernels.Indexer is not None:
            # the compiled core does the same steps, for ASCII text
            n = _indexer().put(self.post, self.stat, self._arr, nid,
                               f"{note.text} {note.subject} {note.kind} {note.tags}")
            if n is not None:
                self.lens[nid] = n
                self.total += n
                if version > 1:
                    self.vers[nid] = version
                else:
                    self.vers.pop(nid, None)
                self.changes += 1
                return
        terms = note_terms(note)
        self.lens[nid] = n = sum(terms.values())
        self.total += n
        arr = self._arr
        for w, tf in terms.items():
            pend = self._pending(w)
            if pend is not None:
                pend[0][nid] = tf
            else:
                d = self._list(w)
                if d is None:
                    d = self.post[w] = {}
                d[nid] = tf
            arr.pop(w, None)
            st = self.stat.get(w)
            if st is None:
                self.stat[w] = [tf, n]
            else:
                if tf > st[0]:
                    st[0] = tf
                if n < st[1]:
                    st[1] = n
        if version > 1:
            self.vers[nid] = version
        else:
            self.vers.pop(nid, None)
        self.changes += 1

    def drop(self, nid: int, old: Any = None) -> None:
        """Forget a note. Without ``old`` its words stay in the lists, unread,
        until the next save: note ids are never used again."""
        if nid not in self.lens:
            return
        if old is not None:
            self._unlist(nid, old)
        else:
            self.dropped += 1
        self.total -= self.lens.pop(nid)
        self.vers.pop(nid, None)
        self.changes += 1

    # ------------------------------------------------------------ scoring
    def top(self, query: str, k: int | None = None, among: set[int] | None = None,
            stats: tuple | None = None, mask: Any = None, arrays: bool = False) -> tuple:
        """BM25 scores of the notes in ``among`` (all, by default) that could
        be among the ``k`` best, and a bound: no note left out scores above it.

        With ``k=None`` every note sharing a word is scored and the bound is 0.
        ``stats`` (notes, words in all, {word: notes holding it}) scores as if
        the index held only some notes, such as the notes as they were at a time.
        ``mask``, with numpy, is ``among`` as a boolean array by note id, kept
        by the caller so a large set need not be turned into one each time.
        ``arrays``, with numpy, gives (ids, scores, bound) as numpy arrays.

        With numpy each word's list is scored in one step; the scores, and so
        the answer, are the same to the last bit as the plain loop's.
        """
        terms = set(words(query))
        n, total, dfs = stats if stats is not None else (len(self.lens), self.total, None)
        if not terms or not n:
            if arrays and _np is not None:
                return _np.zeros(0, _np.int64), _np.zeros(0), 0.0
            return {}, 0.0
        avg = total / n or 1.0
        k1 = self.K1
        k0, kl = k1 * (1 - self.B), k1 * self.B / avg
        fast = _np is not None
        plan = []
        for w in terms:
            d = self._arrays(w) if fast else self._list(w)
            if d is None or not len(d[0] if fast else d):
                continue
            df = len(d[0] if fast else d) if dfs is None else dfs.get(w, 0)
            weight = math.log(1 + (n - df + 0.5) / (df + 0.5)) * (k1 + 1)
            most, fewest = self.stat[w]
            plan.append((weight * most / (most + k0 + kl * fewest), weight, d))
        plan.sort(key=lambda p: -p[0])
        rest = sum(p[0] for p in plan)  # the most the words still to come can add
        if fast:
            return self._top_np(plan, rest, k, among, mask, k0, kl, arrays)
        lens = self.lens
        acc: dict[int, float] = {}
        cut, closed = 0.0, False
        for bound, weight, d in plan:
            if not closed and k and len(acc) >= k:
                theta = heapq.nlargest(k, acc.values())[-1]
                if rest <= theta:  # a note not seen yet can no longer reach the top k
                    closed, cut = True, rest
                    keep = {}
                    for i, s in acc.items():
                        if s + rest >= theta:
                            keep[i] = s
                        elif s + rest > cut:
                            cut = s + rest
                    acc = keep
            if closed:
                if len(acc) <= len(d):
                    for i in acc:
                        tf = d.get(i)
                        if tf:
                            acc[i] += weight * tf / (tf + k0 + kl * lens[i])
                else:
                    for i, tf in d.items():
                        if i in acc:
                            acc[i] += weight * tf / (tf + k0 + kl * lens[i])
            elif among is None:
                for i, tf in d.items():
                    m = lens.get(i)
                    if m is not None:
                        acc[i] = acc.get(i, 0.0) + weight * tf / (tf + k0 + kl * m)
            elif len(among) < len(d):  # a narrow set, such as a span of time: look its notes up
                for i in among:
                    tf = d.get(i)
                    if tf:
                        m = lens.get(i)
                        if m is not None:
                            acc[i] = acc.get(i, 0.0) + weight * tf / (tf + k0 + kl * m)
            else:
                for i, tf in d.items():
                    if i in among:
                        m = lens.get(i)
                        if m is not None:
                            acc[i] = acc.get(i, 0.0) + weight * tf / (tf + k0 + kl * m)
            rest -= bound
        return acc, cut

    # ------------------------------------------------------- numpy scoring
    def _arrays(self, w: str) -> tuple | None:
        """A word's list as (note ids, counts) numpy arrays, in the list's
        order, made straight from the saved bytes when it was never changed."""
        got = self._arr.get(w)
        if got is not None:
            return got
        np = _np
        d = self.post.get(w)
        if d is not None:
            ids = np.fromiter(d.keys(), np.int64, len(d))
            tfs = np.fromiter(d.values(), np.float64, len(d))
        elif self._packed is not None and w in self._packed[0]:
            where, offs, gaps, tfb, most, fewest = self._packed
            i = where[w]
            a, b = offs[i], offs[i + 1]
            ids = np.cumsum(np.frombuffer(gaps[4 * a:4 * b], dtype=np.uint32), dtype=np.int64)
            tfs = np.frombuffer(tfb[a:b], dtype=np.uint8).astype(np.float64)
            if w not in self.stat:
                self.stat[w] = [most[i], fewest[i]]
            pend = self._pend.get(w)
            if pend is not None:
                added, gone = pend
                if gone or added:
                    keep = ~np.isin(ids, np.fromiter(gone | added.keys(), np.int64))
                    ids, tfs = ids[keep], tfs[keep]
                if added:
                    ids = np.concatenate((ids, np.fromiter(added.keys(), np.int64, len(added))))
                    tfs = np.concatenate((tfs, np.fromiter(added.values(), np.float64, len(added))))
        else:
            return None
        got = self._arr[w] = (ids, tfs)
        return got

    def _lens_np(self):
        return self.lens.a

    def _top_np(self, plan, rest, k, among, mask, k0, kl, arrays=False) -> tuple:
        """top() with each word's list scored in one numpy step. It follows the
        plain loop exactly: the same words in the same order, the same sums in
        the same order, the same notes let go at the same point."""
        np = _np
        la = self._lens_np()
        cap = len(la)
        if among is not None:
            if mask is None:
                got = np.fromiter(among, np.int64, len(among))
                mask = np.zeros(cap, dtype=bool)
                mask[got[(got >= 0) & (got < cap)]] = True
            elif len(mask) < cap:
                mask = np.concatenate((mask, np.zeros(cap - len(mask), dtype=bool)))
        sc = self._scratch
        if sc is None or len(sc[0]) < cap:
            sc = self._scratch = (np.zeros(cap), np.zeros(cap, dtype=bool))
        score, seen = sc
        touched: list = []  # the notes met, in the order first met
        n_seen = 0
        cut, closed = 0.0, False
        try:
            for bound, weight, (ids, tfs) in plan:
                if not closed and k and n_seen >= k:
                    met = np.concatenate(touched) if len(touched) > 1 else touched[0]
                    touched = [met]
                    vals = score[met]
                    theta = np.partition(vals, len(vals) - k)[len(vals) - k]
                    if rest <= theta:  # a note not seen yet can no longer reach the top k
                        closed, cut = True, rest
                        reach = vals + rest
                        keep = reach >= theta
                        if not keep.all():
                            out = reach[~keep]
                            most = float(out.max())
                            if most > cut:
                                cut = most
                            gone = met[~keep]
                            score[gone] = 0.0
                            seen[gone] = False
                            touched = [met[keep]]
                new = _kernels.score_words(score, seen, la, ids, tfs, weight, k0, kl, closed, mask)
                if not closed:
                    touched.append(new)
                    n_seen += len(new)
                rest -= bound
            met = (np.concatenate(touched) if len(touched) > 1 else touched[0]) if touched else np.zeros(0, np.int64)
            vals = score[met]
        finally:
            for t in touched:
                score[t] = 0.0
                seen[t] = False
        if arrays:
            return met, vals, cut
        return dict(zip(met.tolist(), vals.tolist())), cut

    def weights(self, query: str, stats: tuple | None = None) -> tuple[dict[str, float], float, float]:
        """Each query word's weight, and the length terms, to score a text
        that is not in the index (an older version of a note) on the same
        scale as :meth:`top` with the same ``stats``."""
        n, total, dfs = stats if stats is not None else (len(self.lens), self.total, None)
        if not n:
            return {}, 0.0, 0.0
        k1 = self.K1
        out = {}
        for w in set(words(query)):
            if dfs is None:
                d = self._arrays(w) if _np is not None else self._list(w)
                df = 0 if d is None else len(d[0]) if _np is not None else len(d)
            else:
                df = dfs.get(w, 0)
            out[w] = math.log(1 + (n - df + 0.5) / (df + 0.5)) * (k1 + 1)
        return out, k1 * (1 - self.B), k1 * self.B / (total / n or 1.0)

    def scores(self, query: str, among: Iterable[int] | None = None) -> dict[int, float]:
        """BM25 score of every note (in ``among``) that shares a word with the query."""
        pool = None if among is None else (among if isinstance(among, (set, frozenset)) else set(among))
        if pool is not None:
            pool = {i for i in pool if i in self.lens}
        return self.top(query, None, pool)[0]

    # --------------------------------------------------------------- disk
    def save(self, path: str, token: str) -> None:
        """Write the index next to the memory file, replacing any older copy."""
        for w in list(self._pend):
            self._list(w)  # fold kept changes into their lists before writing
        lens = self.lens
        names: list[str] = []
        offs, gaps = array("Q", [0]), array("I")
        tfs, most, fewest = bytearray(), array("I"), array("I")
        packed = self._packed
        if packed and not self.dropped and _np is not None and packed[0] and BULK_COPY:
            # words never touched: copy their lists as they are, all at once
            where, poffs, pgaps, ptfs, pmost, pfewest = packed
            idx = _np.fromiter(where.values(), dtype=_np.int64, count=len(where))
            po = _np.frombuffer(poffs, dtype=_np.uint64).astype(_np.int64)
            a, b = po[idx], po[idx + 1]
            size = b - a
            end = _np.cumsum(size)
            at = _np.arange(int(end[-1]), dtype=_np.int64) + _np.repeat(a - (end - size), size)
            names.extend(where)
            gaps.frombytes(_np.frombuffer(pgaps[0:4 * int(po[-1])], dtype=_np.uint32)[at].tobytes())
            tfs.extend(_np.frombuffer(ptfs[0:int(po[-1])], dtype=_np.uint8)[at].tobytes())
            most.frombytes(_np.frombuffer(pmost, dtype=_np.uint32)[idx].tobytes())
            fewest.frombytes(_np.frombuffer(pfewest, dtype=_np.uint32)[idx].tobytes())
            offs.frombytes(end.astype(_np.uint64).tobytes())
            packed = None
        elif packed and not self.dropped:  # words never touched: copy their lists as they are
            where, poffs, pgaps, ptfs, pmost, pfewest = packed
            for w, i in where.items():
                a, b = poffs[i], poffs[i + 1]
                names.append(w)
                g = array("I")
                g.frombytes(pgaps[4 * a:4 * b])
                gaps.extend(g)
                tfs.extend(ptfs[a:b])
                most.append(pmost[i])
                fewest.append(pfewest[i])
                offs.append(len(gaps))
            packed = None
        todo = list(self.post) + (list(packed[0]) if packed else [])
        if _kernels.pack_lists is not None and type(lens) is _Lens and todo:
            lists = [self._list(w) for w in todo]
            g, t, kept = _kernels.pack_lists(lists, lens.a)
            base = len(gaps)
            gaps.frombytes(g)
            tfs.extend(t)
            ends = _np.cumsum(_np.frombuffer(kept, dtype=_np.uint32), dtype=_np.int64) + base
            stat = self.stat
            for w, n, e in zip(todo, array("I", kept), ends.tolist()):
                if n:
                    st = stat[w]
                    names.append(w)
                    most.append(min(st[0], 255))
                    fewest.append(st[1])
                    offs.append(e)
            todo = []
        for w in todo:
            d = self._list(w)
            ids = sorted(i for i in d if i in lens)
            if not ids:
                continue
            st = self.stat[w]
            names.append(w)
            gaps.extend(b - a for a, b in zip([0, *ids], ids))
            tfs.extend(min(d[i], 255) for i in ids)
            most.append(min(st[0], 255))
            fewest.append(st[1])
            offs.append(len(gaps))
        if type(lens) is _Lens:
            got = lens.ids()
            ids = array("I", got.astype(_np.uint32).tobytes())
            lens_bytes = lens.a[got].astype(_np.uint32).tobytes()
        else:
            ids = array("I", lens)
            lens_bytes = array("I", (lens[i] for i in ids)).tobytes()
        head = {
            "token": token, "tokens": TOKENS, "total": self.total, "names": names,
            "offs": offs.tobytes(), "most": most.tobytes(), "fewest": fewest.tobytes(),
            "ids": ids.tobytes(), "lens": lens_bytes,
            "vers": self.vers,
        }
        body = {"head": zlib.compress(pickle.dumps(head, 5), LEVEL),
                "gaps": _Chunked.pack(gaps.tobytes()), "tfs": _Chunked.pack(bytes(tfs))}
        data = MAGIC + pickle.dumps(body, 5)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        self.changes = 0

    @classmethod
    def load(cls, path: str, token: str) -> "Words | None":
        """The saved index, or None if it is missing, damaged or another memory's."""
        try:
            with open(path, "rb") as f:
                data = f.read()
            if not data.startswith(MAGIC):
                return None
            outer = pickle.loads(memoryview(data)[len(MAGIC):])
            body = pickle.loads(zlib.decompress(outer["head"]))
            if body["token"] != token or body.get("tokens") != TOKENS:
                return None
            self = cls()
            ids, lens = array("I"), array("I")
            ids.frombytes(body["ids"])
            lens.frombytes(body["lens"])
            if _np is None:
                self.lens = dict(zip(ids, lens))
            elif len(ids):
                la = _np.full(max(ids) + 1, -1.0)
                la[_np.frombuffer(ids, dtype=_np.uint32).astype(_np.int64)] = _np.frombuffer(lens, dtype=_np.uint32)
                self.lens = _Lens(la, len(ids))
            self.total = body["total"]
            self.vers = body["vers"]
            offs, most, fewest = array("Q"), array("I"), array("I")
            offs.frombytes(body["offs"])
            most.frombytes(body["most"])
            fewest.frombytes(body["fewest"])
            where = {w: i for i, w in enumerate(body["names"])}
            self._packed = (where, offs, _Chunked(outer["gaps"]), _Chunked(outer["tfs"]), most, fewest)
            return self
        except Exception:  # a torn or foreign copy: rebuild instead
            return None
