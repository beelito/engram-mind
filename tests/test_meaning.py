"""Meaning search: vectors kept beside the store, mixed with word matches."""

import json
import math
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import engram.meaning as meaning
from engram import Mind
from engram.meaning import Vectors, embedder

GROUPS = {
    "size": ("big", "huge", "large", "bloated", "size", "mb"),
    "save": ("save", "saving", "disk", "write", "written", "lost", "losing"),
    "colour": ("colour", "color", "thread", "palette"),
}


class Toy:
    """A stand-in model: one number per meaning group, and a count of texts embedded."""

    name = "toy:v1"

    def __init__(self):
        self.calls = 0
        self.queries = 0

    def _vec(self, text):
        ws = {w.strip(".,?!'\"") for w in text.lower().split()}
        return [float(len(ws & set(g))) for g in GROUPS.values()] + [0.05]

    def __call__(self, text):
        self.calls += 1
        return self._vec(text)

    def many(self, texts):
        self.calls += len(texts)
        return [self._vec(t) for t in texts]

    def query(self, text):
        self.queries += 1
        return self._vec(text)


def fill(m):
    return {
        "size": m.remember("undo history is no longer stored, which took files from 100 MB down to 2 MB"),
        "save": m.remember("autosave writes to a temporary file first, then renames it"),
        "colour": m.remember("PES version 6 carries exact thread RGB"),
        "noise1": m.remember("the gallery shows designs as cards with a menu"),
        "noise2": m.remember("why the lettering dialog opens with satin by default"),
    }


def test_finds_a_note_that_shares_no_words_with_the_query(tmp_path):
    m = Mind(tmp_path / "m.engram", embed=Toy())
    ids = fill(m)
    q = "why did the project get so huge"
    assert ids["size"] not in [h.id for h in Mind(tmp_path / "m.engram").recall(q, reinforce=False)]
    assert m.recall(q, reinforce=False)[0].id == ids["size"]


def test_word_matches_still_count(tmp_path):
    class Flat(Toy):  # a useless model: every text means the same
        name = "flat"

        def _vec(self, text):
            return [1.0, 1.0]

    m = Mind(tmp_path / "m.engram", embed=Flat())
    ids = fill(m)
    assert m.recall("lettering dialog satin", reinforce=False)[0].id == ids["noise2"]


def test_vectors_are_kept_beside_the_store_and_reused(tmp_path):
    p = tmp_path / "m.engram"
    toy = Toy()
    with Mind(p, embed=toy) as m:
        fill(m)
        m.recall("huge files", reinforce=False)
    assert toy.calls == 5
    assert (tmp_path / "m.engram.vectors").exists()
    again = Toy()
    with Mind(p, embed=again) as m:
        m.recall("losing work on disk", reinforce=False)
        m.recall("thread colours", reinforce=False)
    assert again.calls == 0 and again.queries == 2


def test_only_changed_text_is_embedded_again(tmp_path):
    toy = Toy()
    m = Mind(tmp_path / "m.engram", embed=toy)
    ids = fill(m)
    m.recall("huge", reinforce=False)
    toy.calls = 0
    m.update(ids["colour"], status="outdated")
    m.update(ids["noise1"], tags="ui")
    m.recall("huge", reinforce=False)
    assert toy.calls == 0
    m.update(ids["noise1"], text="the gallery now saves a big preview of each design")
    m.remember("a new note about thread")
    m.recall("huge", reinforce=False)
    assert toy.calls == 2


def test_forgotten_notes_lose_their_vectors(tmp_path):
    m = Mind(tmp_path / "m.engram", embed=Toy())
    ids = fill(m)
    m.recall("huge", reinforce=False)
    m.forget(ids["size"])
    hits = m.recall("why did the project get so huge", reinforce=False)
    assert ids["size"] not in [h.id for h in hits]
    assert ids["size"] not in m._mvec.by


def test_another_model_or_store_starts_over(tmp_path):
    p = tmp_path / "m.engram"
    with Mind(p, embed=Toy()) as m:
        fill(m)
        m.embed_notes()

    class Other(Toy):
        name = "toy:v2"

    other = Other()
    with Mind(p, embed=other) as m:
        m.recall("huge", reinforce=False)
    assert other.calls == 5
    # vectors of a different store at the same path are not used
    (tmp_path / "m.engram").unlink()
    fresh = Toy()
    with Mind(p, embed=fresh) as m:
        m.remember("a brand new store about large files")
        m.recall("huge", reinforce=False)
    assert fresh.calls == 1


def test_embed_notes_builds_ahead_and_reports_progress(tmp_path):
    toy = Toy()
    seen = []
    with Mind(tmp_path / "m.engram", embed=toy) as m:
        fill(m)
        assert m.embed_notes(progress=lambda d, n: seen.append((d, n))) == 5
        assert m.embed_notes() == 0
    assert seen[-1] == (5, 5)
    with pytest.raises(ValueError):
        Mind(tmp_path / "m.engram").embed_notes()


def test_a_branch_reuses_vectors_and_leaves_the_parent_alone(tmp_path):
    toy = Toy()
    with Mind(tmp_path / "m.engram", embed=toy) as m:
        ids = fill(m)
        m.embed_notes()
        toy.calls = 0
        b = m.branch()
        b.remember("plan: shrink huge exports")
        assert b.recall("big", reinforce=False)
        assert toy.calls == 1  # only the branch's new note
        assert len(m._mvec.by) == 5
        assert ids["size"] in [h.id for h in m.recall("bloated", reinforce=False)]


def test_numpy_and_plain_python_search_agree(monkeypatch):
    v = Vectors("t")
    rows = {1: [1, 0, 0], 2: [0.9, 0.1, 0], 3: [0, 1, 0], 4: [0, 0, 1], 5: [0.5, 0.5, 0.1]}
    for i, r in rows.items():
        v.put(i, str(i), r)
    a = v.search([1, 0.2, 0], among={1, 2, 3, 5}, top=3)
    monkeypatch.setattr(meaning, "_np", None)
    b = v.search([1, 0.2, 0], among={1, 2, 3, 5}, top=3)
    assert a.keys() == b.keys() == {1, 2, 5}
    assert all(abs(a[i] - b[i]) < 1e-5 for i in a)


def test_vector_file_round_trip_and_wrong_sizes(tmp_path):
    v = Vectors("t", token="abc")
    v.put(7, "seven", [3, 4])
    v.save(str(tmp_path / "x.vectors"))
    w = Vectors.load(str(tmp_path / "x.vectors"), "t", "abc")
    assert w is not None and w.has(7, "seven") and not w.has(7, "eight")
    assert abs(w.search([3, 4])[7] - 1.0) < 1e-3  # kept on disk as 16-bit floats
    assert Vectors.load(str(tmp_path / "x.vectors"), "t", "other") is None
    assert Vectors.load(str(tmp_path / "missing"), "t", "abc") is None
    with pytest.raises(ValueError):
        v.put(8, "eight", [1, 2, 3])


def test_embedder_specs():
    assert embedder("ollama").name == "ollama:nomic-embed-text"
    assert embedder("ollama:mxbai-embed-large@http://box:11434").name == "ollama:mxbai-embed-large"
    with pytest.raises(ValueError):
        embedder("word2vec")


def test_missing_package_says_what_to_install(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_fastembed(name, *a, **kw):
        if name == "fastembed":
            raise ImportError("no")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_fastembed)
    import importlib
    monkeypatch.setattr(importlib, "import_module",
                        lambda n, *a: no_fastembed(n) if n == "fastembed" else real(n))
    with pytest.raises(ImportError, match="pip install fastembed"):
        embedder("fastembed")


def test_ollama_embedder_talks_to_the_local_server(tmp_path):
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            got.append(body)
            vecs = [[float("huge" in t or "big" in t), 1.0] for t in body["input"]]
            out = json.dumps({"embeddings": vecs}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        emb = embedder(f"ollama:nomic-embed-text@http://127.0.0.1:{srv.server_port}")
        m = Mind(tmp_path / "m.engram", embed=emb)
        a = m.remember("the exported file was big")
        m.remember("the gallery shows cards")
        assert m.recall("huge", reinforce=False)[0].id == a
    finally:
        srv.shutdown()
    assert got[0]["model"] == "nomic-embed-text"
    assert all(t.startswith("search_document: ") for t in got[0]["input"])
    assert got[-1]["input"] == ["search_query: huge"]


def test_meaning_weight_sets_the_mix(tmp_path):
    q = "why did the project get so huge"
    m = Mind(tmp_path / "m.engram", embed=Toy(), meaning_weight=0.0)
    ids = fill(m)
    assert ids["size"] not in [h.id for h in m.recall(q, reinforce=False)]
    m.meaning_weight = 1.0
    assert m.recall(q, reinforce=False)[0].id == ids["size"]
    with pytest.raises(ValueError):
        Mind(None, meaning_weight=2)


def test_servers_turn_meaning_off_when_the_model_is_missing(capsys):
    from engram.meaning import from_spec
    assert from_spec("") is None and from_spec("off") is None
    assert from_spec("word2vec") is None
    assert "meaning search is off" in capsys.readouterr().err
    assert from_spec("ollama").name == "ollama:nomic-embed-text"


def test_a_long_catch_up_that_stops_keeps_what_it_did(tmp_path, monkeypatch):
    import engram.mind as mind_mod
    monkeypatch.setattr(mind_mod, "SAVE_VECTORS_EVERY", 2)
    monkeypatch.setattr(mind_mod, "_EMBED_BATCH", 2)
    p = tmp_path / "m.engram"
    with Mind(p) as m:
        fill(m)

    class Breaks(Toy):
        def many(self, texts):
            if self.calls >= 4:
                raise KeyboardInterrupt
            return super().many(texts)

    with pytest.raises(KeyboardInterrupt):
        Mind(p, embed=Breaks()).embed_notes()
    again = Toy()
    with Mind(p, embed=again) as m:
        assert m.embed_notes() == 1
    assert again.calls == 1


def test_vector_saves_append_and_replay(tmp_path):
    path = str(tmp_path / "x.vectors")
    v = Vectors("t", token="abc")
    for i in range(1, 51):
        v.put(i, f"note {i}", [i, 1, 0])
    v.save(path)
    first = os.path.getsize(path)
    v.put(51, "new", [0, 0, 1])
    v.put(3, "note 3 changed", [0, 1, 0])
    v.drop(10)
    v.save(path)
    assert os.path.getsize(path) - first < 200  # only the change was written
    for w in (Vectors.load(path, "t", "abc"), v):
        assert w is not None and len(w) == 50 and 10 not in w.by
        assert w.has(51, "new") and w.has(3, "note 3 changed") and w.has(50, "note 50")
        assert next(iter(w.search([0, 1, 0], top=1))) == 3
        assert abs(w.search([0, 0, 1], top=1)[51] - 1.0) < 1e-3
    # once replaced rows outnumber live ones, the file is written whole again
    for i in range(1, 52):
        v.drop(i)
    v.put(99, "last", [1, 0, 0])
    v.save(path)
    w = Vectors.load(path, "t", "abc")
    assert list(w.by) == [99] and os.path.getsize(path) < first / 10


def test_vector_file_cut_short_keeps_what_was_whole(tmp_path):
    path = str(tmp_path / "x.vectors")
    v = Vectors("t", token="abc")
    v.put(1, "a", [1, 0])
    v.save(path)
    v.put(2, "b", [0, 1])
    v.save(path)
    with open(path, "r+b") as f:
        f.truncate(os.path.getsize(path) - 3)
    w = Vectors.load(path, "t", "abc")
    assert w is not None and list(w.by) == [1]


def test_old_vector_files_are_still_read(tmp_path):
    import struct
    path = tmp_path / "old.vectors"
    head = b'{"model": "t", "token": "abc", "dim": 2, "count": 1}\n'
    body = struct.pack("<qI", 5, meaning.fingerprint("five")) + struct.pack("<2f", 0.6, 0.8)
    path.write_bytes(b"ENGRAM-VECTORS 1\n" + head + body)
    w = Vectors.load(str(path), "t", "abc")
    assert w is not None and w.has(5, "five") and abs(w.search([0.6, 0.8])[5] - 1.0) < 2e-3  # 8-bit: within about 0.001


def test_vector_copies_share_rows_until_one_changes():
    v = Vectors("t")
    for i in range(1, 6):
        v.put(i, str(i), [i, 1])
    c = v.copy()
    assert c._flat is v._flat
    v.put(6, "6", [0, 1])  # the parent changes: the copy keeps what it had
    v.drop(1)
    assert len(c) == 5 and 1 in c.by and 6 not in c.by and len(v) == 5
    d = c.copy()
    c.drop(2)
    assert 2 in d.by and 2 not in c.by and 2 in v.by


def test_meaning_search_among_few_and_many():
    v = Vectors("t")
    for i in range(1, 201):
        v.put(i, str(i), [math.cos(i / 100), math.sin(i / 100)])
    q = [1.0, 0.0]
    every = v.search(q, top=5)
    assert list(every) == [1, 2, 3, 4, 5]
    assert set(v.search(q, among=set(range(1, 201)) - {1, 2}, top=3)) == {3, 4, 5}
    assert set(v.search(q, among={150, 199, 7}, top=2)) == {7, 150}
    assert v.search(q, among={999}) == {}


def test_changes_made_without_vectors_are_caught_on_open(tmp_path):
    p = tmp_path / "m.engram"
    with Mind(p, embed=Toy()) as m:
        ids = fill(m)
        m.recall("huge", reinforce=False)
    with Mind(p) as m:  # no model here: the vectors are not touched
        m.update(ids["noise2"], text="the lettering preview is big now")
        m.remember("thread palette ideas")
        m.forget(ids["save"])
    again = Toy()
    with Mind(p, embed=again) as m:
        m.recall("huge", reinforce=False)
        assert again.calls == 2 and ids["save"] not in m._mvec.by
        m.remember("one more about colour")
        m.recall("huge", reinforce=False)
        assert again.calls == 3
