"""A browser for a memory store: what is in it, how strong each note is, and
why recall finds what it finds.

    python -m engram.viewer path/to/memory.engram      (or: engram-view ...)

opens a page on this computer only (127.0.0.1) with:

* an overview: notes by kind and status, how strength is spread, what is
  pinned and what is fading, and a map of the topics,
* groups: the files and subjects the notes came from (as the Markdown export
  writes them),
* topics: notes that mean alike, found from the meaning vectors when the
  store has them (no model needed to look: the saved vectors are enough),
  with how hot each topic is in each project,
* every note: its text, fields, strength, how often it was said and
  recalled, its versions and its related notes.

It only reads. Nothing is strengthened, and the store is not written: a
session using the memory meanwhile is not disturbed, and what it writes shows
after a reload.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__, _deep
from ._words import _WORD, words
from .export import place_of, safe_path
from .meaning import Vectors, _head_of
from .mind import HEAT_HALF_LIFE, KEEP_KINDS, Mind, _iso
from .query import one_of

try:
    import numpy as _np
except ImportError:  # pragma: no cover - the viewer works without, minus topics
    _np = None

FADING = 0.25  # strength under this: two half-lives or more untouched
FAINT = 0.05  # strength under this: the next sleep pass would forget it
PAGE = 100
SAMPLE = 40  # notes per topic read to name it
TOPICS_ON_THE_FLY = 60_000  # a store without saved topics has them found when this small


class Viewer:
    """What the page shows, worked out from a Mind (read only)."""

    def __init__(self, mind: Mind) -> None:
        self.mind = mind
        self._token = None
        self._reset()

    def _reset(self) -> None:
        self._groups: dict[int, tuple[str, str | None]] | None = None
        self._topics: dict[str, Any] | None = None
        self._vec: Vectors | None = None
        self._vec_done = False

    def fresh(self) -> None:
        """Pick up what another session wrote since the last look."""
        self.mind._fresh()
        if self.mind._cx._token != self._token or self._groups_stale():
            self._token = self.mind._cx._token
            self._reset()

    def _groups_stale(self) -> bool:
        return self._groups is not None and len(self._groups) != len(self.mind._ids())

    # ---------------------------------------------------------- numbers
    def _ids(self) -> list[int]:
        return self.mind._ids()

    def strengths(self) -> Any:
        """Each note's strength now, in the order of :meth:`_ids`."""
        cx, ids, now = self.mind._cx, self._ids(), self.mind.clock()
        pins = self.mind._pins()
        if _np is not None:
            a = _np.asarray(ids, dtype=_np.int64)
            s = _np.frombuffer(cx._str, dtype=_np.float64)[a]
            if cx.half_life:
                t = _np.frombuffer(cx._touch, dtype=_np.float64)[a]
                s = s * 0.5 ** (_np.maximum(0.0, now - t) / cx.half_life)
                if pins:
                    pin = _np.isin(a, _np.fromiter(pins, _np.int64, len(pins)))
                    s[pin] = _np.frombuffer(cx._str, dtype=_np.float64)[a[pin]]
            return s
        return [cx._strength(i, now) for i in ids]

    def _keep(self) -> set[int]:
        m = self.mind
        return m._where(kind=one_of(*KEEP_KINDS)) | m._where(status="open") | m._pins()

    def _scan(self) -> None:
        """One pass over every note: counts by kind and status, and the group
        (file and heading) each note is in."""
        m = self.mind
        names: dict[str, str] = {}
        groups, kinds, status = {}, Counter(), Counter()
        for nid in self._ids():
            n = m._val(nid)
            kinds[n.kind] += 1
            status[n.status] += 1
            name, heading, _ = place_of(n)
            path = safe_path(name)
            groups[nid] = (names.setdefault(path.lower(), path)[:-3], heading)
        self._groups, self._counts = groups, (kinds, status)

    def summary(self) -> dict[str, Any]:
        m = self.mind
        ids = self._ids()
        if self._groups is None:
            self._scan()
        kinds, status = self._counts
        s = self.strengths()
        keep = self._keep()
        fading = faint = 0
        hist = [0] * 10
        for i, x in zip(ids, s.tolist() if _np is not None else s):
            hist[min(9, int(x * 10)) if x < 1 else 9] += 1
            if i in keep:
                continue
            if x < FADING:
                fading += 1
            if x < FAINT:
                faint += 1
        sizes = {}
        for ext in ("", ".words", ".vectors"):
            p = (m.path or "") + ext
            if m.path and os.path.exists(p):
                sizes[ext or ".engram"] = os.path.getsize(p)
        vec = self.vectors()
        places = sorted(vec.heat) if vec is not None else []
        return {"path": m.path, "version": __version__, "notes": len(ids),
                "kinds": dict(kinds.most_common()), "status": dict(status.most_common()),
                "pinned": len(m._pins()), "fading": fading, "faint": faint,
                "strength": hist, "files": sizes, "meaning": vec is not None,
                "model": vec.model if vec is not None else None,
                "topics": self.topics()["count"], "places": places,
                "now": _iso(m.clock())}

    # ---------------------------------------------------------- groups
    def groups_of(self) -> dict[int, tuple[str, str | None]]:
        """note id -> (file, heading): where the Markdown export puts it."""
        if self._groups is None:
            self._scan()
        return self._groups

    def groups(self) -> list[dict[str, Any]]:
        count: Counter = Counter()
        heads: dict[str, set] = {}
        for name, heading in self.groups_of().values():
            count[name] += 1
            heads.setdefault(name, set()).add(heading)
        return [{"name": k, "count": v, "headings": len(heads[k] - {None})}
                for k, v in count.most_common()]

    # ---------------------------------------------------------- topics
    def vectors(self) -> Vectors | None:
        """The saved meaning vectors, when they belong to this store."""
        if not self._vec_done:
            self._vec_done = True
            m = self.mind
            if m._mvec is not None and m._mvec.token == m._cx._token:
                self._vec = m._mvec
            elif m.path:
                head = _head_of(m.path + ".vectors")
                if head and head[1] == m._cx._token:
                    self._vec = Vectors.load(m.path + ".vectors", head[0], head[1])
        return self._vec

    def topics(self) -> dict[str, Any]:
        """Topics: their sizes, names, places on a map and heat."""
        if self._topics is not None:
            return self._topics
        vec = self.vectors()
        empty = {"count": 0, "topics": [], "places": [], "why": None}
        if _np is None:
            self._topics = {**empty, "why": "Topics need numpy."}
            return self._topics
        if vec is None:
            self._topics = {**empty, "why": "Topics come from meaning search: turn it on for this store "
                                            "(a meaning model) and they show here."}
            return self._topics
        np = _np
        deep = vec._deep
        if deep is not None:
            cent, k = deep.cent, deep.k
            member: dict[int, int] = {}
            for t in range(k):
                a, b = int(deep.starts[t]), int(deep.starts[t + 1])
                for nid in deep.ids[a:b].tolist():
                    member[nid] = t
            for nid in list(vec._row):  # notes written since: their nearest topic
                v = np.frombuffer(vec.vector(nid), dtype=np.float32)
                member[nid] = int(np.argmax(cent @ v))
        else:
            ids = [nid for nid in self._ids() if nid in vec._row]
            if len(ids) > TOPICS_ON_THE_FLY or len(ids) < 8:
                self._topics = {**empty, "why": "Too few notes with meaning vectors to group yet."
                                if len(ids) < 8 else "Topics are saved once this store's vectors are "
                                "next written; reopen the store with meaning search on."}
                return self._topics
            dim = vec.dim or 0
            flat = np.frombuffer(vec._flat, dtype=np.float32).reshape(-1, dim)
            rows = flat[[vec._row[i] for i in ids]]
            k = max(2, min(len(ids) // 4, int(round(len(ids) ** 0.5))))
            cent = _deep.train(rows, k)
            lab = _deep.assign(cent, rows)
            member = dict(zip(ids, lab.tolist()))
        live = set(self._ids())
        sizes: Counter = Counter(t for nid, t in member.items() if nid in live)
        names = self._name_topics(member, live, k)
        xy = _map(np.asarray(cent, dtype=np.float32))
        now = self.mind.clock()
        heat: dict[int, dict[str, float]] = {}
        for place, got in vec.heat.items():
            for t, h in got.items():
                t = int(t)
                v = _faded_heat(h, now)
                if v > 0.01:
                    heat.setdefault(t, {})[place] = round(v, 3)
        topics = [{"id": t, "size": sizes.get(t, 0), "name": names.get(t, ""),
                   "x": round(float(xy[t][0]), 4), "y": round(float(xy[t][1]), 4),
                   "heat": heat.get(t, {})} for t in range(k)]
        topics = [t for t in topics if t["size"]]
        self._member = member
        self._topics = {"count": len(topics), "topics": topics, "places": sorted(vec.heat),
                        "why": None, "saved": deep is not None}
        return self._topics

    def _name_topics(self, member: dict[int, int], live: set[int], k: int) -> dict[int, str]:
        """Each topic's three most telling words, from a sample of its notes."""
        by: dict[int, list[int]] = {}
        full, want = 0, len({t for nid, t in member.items() if nid in live})
        for nid in sorted(member, reverse=True):  # newest first, in order, so each page is unpacked once
            if nid not in live:
                continue
            got = by.setdefault(member[nid], [])
            if len(got) < SAMPLE:
                got.append(nid)
                full += len(got) == SAMPLE
                if full == want:
                    break
        stems: dict[str, list[str]] = {}
        text = {nid: place_of(self.mind._val(nid))  # read in id order: each page unpacked once
                for nid in sorted((n for got in by.values() for n in got), reverse=True)}
        tf: dict[int, Counter] = {}
        df: Counter = Counter()
        spelt: Counter = Counter()  # (stem, word) pairs, so a name reads "uncommitted", not "uncommitt"
        for t, nids in by.items():
            c: Counter = Counter()
            for nid in nids:
                _, heading, body = text[nid]
                raws = _WORD.findall(f"{heading or ''} {body}".lower())
                spelt.update(raws)
                got = set()
                for raw in set(raws):
                    if raw not in stems:
                        stems[raw] = [w for w in words(raw) if len(w) > 2 and not any(ch.isdigit() for ch in w)]
                    got.update(stems[raw])
                c.update(got)
            tf[t] = c
            df.update(c.keys())
        seen: dict[str, tuple[int, str]] = {}
        for raw, count in spelt.items():
            for w in stems[raw]:
                if (count, raw) > seen.get(w, (0, "")):
                    seen[w] = (count, raw)
        n_topics = max(1, len(by))
        out = {}
        for t, c in tf.items():
            best = sorted(c.items(), key=lambda kv: (-kv[1] * math.log(1 + n_topics / df[kv[0]]), kv[0]))
            out[t] = " · ".join(seen[w][1] for w, _ in best[:3])
        return out

    # ---------------------------------------------------------- notes
    def notes(self, q: dict[str, str]) -> dict[str, Any]:
        m = self.mind
        ids = self._ids()
        s = self.strengths()
        strength = dict(zip(ids, s.tolist() if _np is not None else s))
        view = q.get("view", "all")
        pick: list[int]
        text = (q.get("q") or "").strip()
        if text:
            pick = [h.id for h in m.recall(text, reinforce=False, limit=500)]
        else:
            pick = list(ids)
        if view == "pinned":
            pins = m._pins()
            pick = [i for i in pick if i in pins]
        elif view in ("fading", "faint"):
            keep, cut = self._keep(), (FADING if view == "fading" else FAINT)
            pick = [i for i in pick if i not in keep and strength.get(i, 1) < cut]
        if q.get("group"):
            g = self.groups_of()
            want = q["group"]
            head = q.get("heading")
            pick = [i for i in pick if g.get(i, ("",))[0] == want
                    and (head is None or (g[i][1] or "") == head)]
        if q.get("topic") not in (None, ""):
            self.topics()
            t = int(q["topic"])
            mem = getattr(self, "_member", {})
            pick = [i for i in pick if mem.get(i) == t]
        for field in ("kind", "status"):
            if q.get(field):
                pick = [i for i in pick if getattr(m._val(i), field) == q[field]]
        sort = q.get("sort") or ("match" if text else "strength")
        if sort == "strength":
            pick.sort(key=lambda i: (-strength.get(i, 0), -i))
        elif sort == "weakest":
            pick.sort(key=lambda i: (strength.get(i, 0), i))
        elif sort == "newest":
            pick.sort(key=lambda i: -i)
        elif sort == "oldest":
            pick.sort()
        page = max(0, int(q.get("page") or 0))
        rows = []
        groups = self._groups
        for i in pick[page * PAGE:(page + 1) * PAGE]:
            n = m._val(i)
            name, heading, body = place_of(n)
            if groups is not None and i in groups:
                name = groups[i][0]
            rows.append({"id": i, "text": body if len(body) <= 280 else body[:277] + "...",
                         "kind": n.kind, "status": n.status, "subject": n.subject,
                         "pinned": n.pinned, "strength": round(strength.get(i, 0), 3),
                         "group": name, "heading": heading})
        return {"total": len(pick), "page": page, "pages": max(1, -(-len(pick) // PAGE)), "rows": rows}

    def note(self, nid: int) -> dict[str, Any]:
        m = self.mind
        hit = m.get(nid)
        cx = m._cx
        out = hit.as_dict()
        name, heading, body = place_of(hit.note)
        g = self.groups_of().get(hit.id) if self._groups is not None else None
        out.update({"said": int(cx._encodings[hit.id]), "recalled": int(cx._recalls[hit.id]),
                    "touched": _iso(cx._touch[hit.id]), "group": g[0] if g else name,
                    "heading": heading, "body": body,
                    "history": m.history(hit.id)[-20:],
                    "related": [{"id": h.id, "text": h.note.text[:160], "kind": h.note.kind,
                                 "score": round(h.score, 3)} for h in m.related(hit.id, limit=8)]})
        t = getattr(self, "_member", {}).get(hit.id) if self._topics is not None else None
        out["topic"] = t
        if t is not None:
            out["topic_name"] = next((x["name"] for x in self._topics["topics"] if x["id"] == t), "")
        keep = hit.note.kind in KEEP_KINDS or hit.note.status == "open" or hit.note.pinned
        out["fate"] = ("pinned: never fades" if hit.note.pinned else
                       "kept: its kind never fades in a sleep pass" if keep else
                       "the next sleep pass would forget it" if hit.strength < FAINT else
                       "fading" if hit.strength < FADING else "holding")
        return out


def _faded_heat(h: Any, now: float) -> float:
    if not h:
        return 0.0
    v, at = h
    return v * 0.5 ** (max(0.0, now - at) / HEAT_HALF_LIFE)


def _map(cent: Any) -> Any:
    """Topic centres laid out flat (their two main directions), scaled to 0..1."""
    np = _np
    if len(cent) < 3:
        return np.full((len(cent), 2), 0.5)
    c = cent - cent.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    xy = c @ vt[:2].T
    lo, hi = xy.min(0), xy.max(0)
    return (xy - lo) / np.where(hi - lo > 0, hi - lo, 1)


# ------------------------------------------------------------------ server
class _Handler(BaseHTTPRequestHandler):
    viewer: Viewer
    lock: threading.Lock
    port: int

    def log_message(self, *a: Any) -> None:  # quiet
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost", "[::1]"):  # another site's page cannot ask
            self._send(403, b"only from this computer", "text/plain")
            return
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self._send(200, PAGE_HTML.encode(), "text/html; charset=utf-8")
                return
            with self.lock:
                v = self.viewer
                v.fresh()
                if url.path == "/api/summary":
                    out: Any = v.summary()
                elif url.path == "/api/groups":
                    out = v.groups()
                elif url.path == "/api/topics":
                    out = v.topics()
                elif url.path == "/api/notes":
                    out = v.notes(q)
                elif url.path == "/api/note":
                    out = v.note(int(q.get("id", "0")))
                else:
                    self._send(404, b"not found", "text/plain")
                    return
            self._send(200, json.dumps(out).encode(), "application/json")
        except KeyError as e:
            self._send(404, json.dumps({"error": str(e)}).encode(), "application/json")
        except (ValueError, TypeError) as e:
            self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")


def serve(mind: Mind, port: int = 8765, open_browser: bool = True) -> HTTPServer:
    """Serve the viewer on 127.0.0.1 (``port`` 0 picks a free one). Returns the
    server; call ``serve_forever()`` on it, or run it in a thread."""
    handler = type("H", (_Handler,), {"viewer": Viewer(mind), "lock": threading.Lock()})
    server = HTTPServer(("127.0.0.1", port), handler)
    if open_browser:
        webbrowser.open(f"http://127.0.0.1:{server.server_address[1]}/")
    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="engram-view", description="Browse a memory store.")
    p.add_argument("store", nargs="?", default=os.environ.get("ENGRAM_PATH") or "memory.engram",
                   help="the store (default: $ENGRAM_PATH or memory.engram)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="do not open a browser")
    a = p.parse_args(argv)
    if not os.path.exists(a.store):
        p.error(f"no store at {a.store}")
    mind = Mind(a.store)
    server = serve(mind, a.port, not a.no_open)
    print(f"Engram viewer for {a.store}: http://127.0.0.1:{server.server_address[1]}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        mind._cx.close()  # only read: nothing to save


from ._viewer_page import PAGE_HTML  # noqa: E402

if __name__ == "__main__":
    main()
