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
import os
import struct
import sys
import zlib
from array import array
from typing import Any, Callable, Iterable, Sequence

try:  # fast search when numpy is there; plain Python otherwise
    import numpy as _np
except ImportError:  # pragma: no cover - depends on the machine
    _np = None

__all__ = ["embedder", "from_spec", "fastembed", "sentence_transformers", "ollama", "Vectors", "name_of",
           "reranker", "reranker_from_spec", "fastembed_reranker"]

_MAGIC = b"ENGRAM-VECTORS 1\n"
TOP = 100  # meaning matches looked at per query
BATCH = 64  # notes embedded per call


def name_of(embed: Callable) -> str:
    """The model's name, to know whether saved vectors came from the same one."""
    name = getattr(embed, "name", None)
    if not name:
        name = "custom:" + getattr(embed, "__qualname__", type(embed).__qualname__)
    return str(name)


def fingerprint(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def _unit(vec: Sequence[float]) -> array:
    v = array("f", (float(x) for x in vec))
    n = math.sqrt(sum(x * x for x in v))
    if n:
        for i in range(len(v)):
            v[i] /= n
    return v


class Vectors:
    """One unit vector per note, for the text it holds now."""

    def __init__(self, model: str, token: str | None = None) -> None:
        self.model = model
        self.token = token  # the store these belong to
        self.dim: int | None = None
        self.by: dict[int, tuple[int, array]] = {}  # note id -> (text fingerprint, vector)
        self.changes = 0
        self._mat: tuple | None = None  # (ids, matrix) for numpy, rebuilt after a change

    def copy(self) -> "Vectors":
        out = Vectors(self.model, self.token)
        out.dim, out.by = self.dim, dict(self.by)
        return out

    def has(self, nid: int, text: str) -> bool:
        got = self.by.get(nid)
        return got is not None and got[0] == fingerprint(text)

    def put(self, nid: int, text: str, vec: Sequence[float]) -> None:
        v = _unit(vec)
        if self.dim is None:
            self.dim = len(v)
        elif len(v) != self.dim:
            raise ValueError(f"the embedder gave {len(v)} numbers, earlier vectors have {self.dim}")
        self.by[nid] = (fingerprint(text), v)
        self.changes += 1
        self._mat = None

    def drop(self, nid: int) -> None:
        if self.by.pop(nid, None) is not None:
            self.changes += 1
            self._mat = None

    def search(self, query: Sequence[float], among: set[int] | None = None,
               top: int = TOP) -> dict[int, float]:
        """Cosine similarity of the ``top`` nearest notes (in ``among``)."""
        if not self.by:
            return {}
        q = _unit(query)
        if self.dim is not None and len(q) != self.dim:
            raise ValueError(f"the query vector has {len(q)} numbers, notes have {self.dim}")
        if _np is not None:
            if self._mat is None:
                ids = _np.fromiter(self.by, dtype=_np.int64, count=len(self.by))
                mat = _np.frombuffer(b"".join(v.tobytes() for _, v in self.by.values()),
                                     dtype=_np.float32).reshape(len(self.by), -1)
                self._mat = (ids, mat)
            ids, mat = self._mat
            sims = mat @ _np.frombuffer(q.tobytes(), dtype=_np.float32)
            if among is not None:
                sims = _np.where(_np.isin(ids, _np.fromiter(among, dtype=_np.int64, count=len(among))),
                                 sims, -2.0)
            k = min(top, len(sims))
            pick = _np.argpartition(-sims, k - 1)[:k]
            return {int(ids[j]): float(sims[j]) for j in pick if sims[j] > -2.0}
        out = []
        for nid, (_, v) in self.by.items():
            if among is None or nid in among:
                out.append((sum(a * b for a, b in zip(q, v)), nid))
        out.sort(reverse=True)
        return {nid: s for s, nid in out[:top]}

    # --------------------------------------------------------------- disk
    def save(self, path: str) -> None:
        """Write beside the store: a line of JSON, then id, fingerprint and
        vector for each note. Written to a temporary file first."""
        head = json.dumps({"model": self.model, "token": self.token, "dim": self.dim or 0,
                           "count": len(self.by)}).encode() + b"\n"
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(_MAGIC + head)
            for nid, (fp, v) in self.by.items():
                f.write(struct.pack("<qI", nid, fp))
                f.write(v.tobytes() if sys.byteorder == "little" else _swapped(v))
        os.replace(tmp, path)
        self.changes = 0

    @classmethod
    def load(cls, path: str, model: str, token: str | None) -> "Vectors | None":
        """The saved vectors, or None when there are none, or they came from
        another model or another store."""
        try:
            with open(path, "rb") as f:
                if f.read(len(_MAGIC)) != _MAGIC:
                    return None
                head = json.loads(f.readline())
                if head.get("model") != model or head.get("token") != token:
                    return None
                out = cls(model, token)
                dim = int(head["dim"]) or None
                out.dim = dim
                size = 4 * (dim or 0)
                for _ in range(int(head["count"])):
                    nid, fp = struct.unpack("<qI", f.read(12))
                    v = array("f")
                    v.frombytes(f.read(size))
                    if sys.byteorder != "little":
                        v.byteswap()
                    out.by[nid] = (fp, v)
                return out
        except (OSError, ValueError, KeyError, struct.error):
            return None


def _swapped(v: array) -> bytes:
    w = array("f", v)
    w.byteswap()
    return w.tobytes()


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
