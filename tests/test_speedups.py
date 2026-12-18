"""The 0.13 speedups: Rust recall loops, 8-bit vectors, the reranker's gate,
folding the file at close, and embedding in the background."""

import os
import threading

import pytest

np = pytest.importorskip("numpy")

from engram import Mind, _deep, _kernels, meaning, mind  # noqa: E402
from engram.meaning import Vectors  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data")


# ------------------------------------------------------------- the kernels
def _rng(seed=1):
    return np.random.default_rng(seed)


def test_hamming_top_matches_numpy_with_and_without_dead_rows():
    g = _rng()
    words, n = 4, 5000
    bits = g.integers(0, 2**63, size=(words, n), dtype=np.uint64)
    q = g.integers(0, 2**63, size=words, dtype=np.uint64)
    alive = g.random(n) > 0.1
    for want in (1, 50, 900, n):
        for live in (None, alive):
            got = _kernels.hamming_top(bits, words, q, want, live)
            ref = _kernels.PY["hamming_top"](bits, words, q, want, live)
            assert np.array_equal(got, ref)
            assert len(got) >= min(want, n if live is None else int(alive.sum()))
            if live is not None:
                assert alive[got].all()  # a dead row never comes back


def test_dot_q8_matches_numpy_on_every_row_and_on_some():
    g = _rng(2)
    n, dim = 3000, 48
    q8 = g.integers(-127, 128, size=(n, dim), dtype=np.int8)
    scale = g.random(n, dtype=np.float32)
    q = g.standard_normal(dim).astype(np.float32)
    ref = _kernels.PY["dot_q8"](q8, dim, scale, q)
    tol = 1e-6 * np.abs(ref).max()  # sums added in another order
    assert np.allclose(_kernels.dot_q8(q8, dim, scale, q), ref, rtol=0, atol=tol)
    rows = np.array([5, 0, 2999, 17], dtype=np.int64)
    assert np.allclose(_kernels.dot_q8(q8, dim, scale, q, rows), ref[rows], rtol=0, atol=tol)


def test_decayed_matches_one_note_at_a_time_to_the_last_bit():
    import math
    g = _rng(3)
    s, t = g.random(500) * 9, g.random(500) * 4e6
    ids = np.arange(0, 500, 3, dtype=np.int64)
    got = _kernels.decayed(s, t, ids, 3e6, 2.6e6)
    want = [s[i] * math.pow(0.5, max(0.0, 3e6 - t[i]) / 2.6e6) for i in ids]
    assert got.tolist() == want


@pytest.mark.parametrize("closed", [False, True])
def test_score_words_matches_numpy(closed):
    g = _rng(4)
    n = 2000
    lens = g.integers(-1, 40, size=n).astype(np.float64)
    ids = np.unique(g.integers(0, n + 50, size=600)).astype(np.int64)  # some past the end
    tfs = g.integers(1, 5, size=len(ids)).astype(np.float64)
    mask = g.random(n) > 0.3
    runs = []
    for fn in (_kernels.score_words, _kernels.PY["score_words"]):
        score, seen = np.zeros(n), np.zeros(n, bool)
        seen[::7] = True
        new = fn(score, seen, lens, ids, tfs, 1.7, 1.2, 0.3, closed, mask)
        runs.append((score, seen, None if new is None else sorted(new.tolist())))
    (s1, n1, w1), (s2, n2, w2) = runs
    assert np.array_equal(s1, s2) and np.array_equal(n1, n2) and w1 == w2


def _gists(n, dim=96, seed=8):
    X = _rng(seed).standard_normal((n, dim)).astype(np.float32)
    return X, np.ascontiguousarray(_deep.sketch(X).T)


def test_sign_lut_scores_are_the_query_over_the_signs():
    X, bits = _gists(300)
    q = _rng(9).standard_normal(96).astype(np.float32)
    words = bits.shape[0]
    lut = _kernels.sign_lut(q, words)
    by = bits.view(np.uint8).reshape(words, -1, 8)
    got = sum(lut[(8 * j + k) * 256 + by[j][:, k].astype(np.int64)] for j in range(words) for k in range(8))
    qi = np.rint(q * (_kernels.SIGN_STEPS / np.abs(q).max()))
    assert np.array_equal(got, ((X > 0) * qi).sum(axis=1).astype(np.int64))


@pytest.mark.parametrize("want", [0, 1, 37, 299, 300, 500])
def test_sign_top_matches_numpy(want):
    X, bits = _gists(300)
    words = bits.shape[0]
    lut = _kernels.sign_lut(_rng(10).standard_normal(96), words)
    alive = _rng(11).random(300) > 0.2
    rows = np.sort(_rng(12).choice(300, 120, replace=False))
    for live in (None, alive):
        for some in (None, rows):
            got = _kernels.sign_top(bits, words, lut, want, live, some)
            ref = _kernels.PY["sign_top"](bits, words, lut, want, live, some)
            assert np.array_equal(got, ref)
            pool = np.arange(300) if some is None else rows
            if live is not None:
                pool = pool[alive[pool]]
                assert alive[got].all()
            assert len(got) >= min(want, len(pool)) and set(got.tolist()) <= set(pool.tolist())


def test_signs_find_the_nearest_better_than_bits_that_differ():
    """Vectors near the query, hidden among many: the query's own numbers
    over the signs rank them higher than counting bits that differ."""
    g = _rng(13)
    X = g.standard_normal((20000, 96)).astype(np.float32)
    q = g.standard_normal(96).astype(np.float32)
    X[:50] = q + 1.6 * g.standard_normal((50, 96))  # the 50 true neighbours
    bits = np.ascontiguousarray(_deep.sketch(X).T)
    words = bits.shape[0]
    by_signs = _kernels.sign_top(bits, words, _kernels.sign_lut(q, words), 300)
    qb = _deep.sketch(q[None])[0]
    by_bits = _kernels.hamming_top(bits, words, qb, 300)
    found = lambda rows: int((rows < 50).sum())  # noqa: E731
    assert found(by_signs) >= found(by_bits)
    assert found(by_signs) >= 45


# --------------------------------------------------------- 8-bit vectors
def test_quantize_keeps_each_vector_within_a_little():
    rows = _rng(5).standard_normal((200, 64)).astype(np.float32)
    rows[3] = 0  # an empty row gets scale 1, not a division by zero
    q8, scale = _deep.quantize(rows)
    assert q8.dtype == np.int8 and scale.dtype == np.float32 and scale[3] == 1.0
    back = q8.astype(np.float32) * scale[:, None]
    assert np.abs(back - rows).max() <= scale.max() / 2 + 1e-6


def test_fresh_vectors_are_kept_in_8_bits_and_saved_as_such(tmp_path):
    v = Vectors("m", "t1")
    g = _rng(6)
    vecs = {i: g.standard_normal(24).tolist() for i in range(1, 30)}
    for i, x in vecs.items():
        v.put(i, f"note {i}", x)
    assert v._flat.typecode == "b"
    path = str(tmp_path / "x.vectors")
    v.save(path)
    w = Vectors.load(path, "m", "t1")
    for i, x in vecs.items():
        unit = np.asarray(x, np.float32) / np.linalg.norm(x)
        assert np.allclose(np.frombuffer(w.vector(i), np.float32), unit, atol=0.01)
    q = g.standard_normal(24).tolist()
    assert list(w.search(q, top=5)) == list(v.search(q, top=5))


def test_an_old_16_bit_deep_file_is_still_read(monkeypatch):
    """Written by 0.12: a 16-bit deep layer of 400 vectors, then 10 more
    saved as a change after it."""
    monkeypatch.setattr(meaning, "DEEP_MIN", 300)
    path = os.path.join(DATA, "deep-v3.vectors")
    assert open(path, "rb").read(len(_deep.MAGIC3)) == _deep.MAGIC3
    w = Vectors.load(path, "m", "t1")
    assert w is not None and w._deep is not None and len(w) == 410

    def vec(s):
        return np.random.default_rng(s).standard_normal(32)
    for i in (1, 200, 400, 405, 410):
        unit = vec(i) / np.linalg.norm(vec(i))
        assert np.allclose(np.frombuffer(w.vector(i), np.float32), unit, atol=2e-3)
    monkeypatch.setattr(_deep, "RESCORE", 5000)
    assert next(iter(w.search(vec(405).tolist(), top=3))) == 405
    assert next(iter(w.search(vec(123).tolist(), top=3))) == 123


# ------------------------------------------------------ the reranker's gate
def by_length(query, texts):
    by_length.calls += 1
    return [len(t) for t in texts]


def test_the_reranker_is_skipped_when_one_note_clearly_leads(tmp_path):
    by_length.calls = 0
    m = Mind(tmp_path / "m.engram", rerank=by_length)
    best = m.remember("boiler pressure valve replaced")
    m.remember("the boiler was mentioned once in a very long note about gardens, cars, trips and spring")
    m.remember("another long note that says boiler once among football, music, dinners and friends")
    m.remember("a third long note with the word boiler among holidays, birthdays, shopping and fuel")
    hits = m.recall("boiler pressure valve", limit=3, reinforce=False)
    assert hits[0].id == best and by_length.calls == 0
    m.rerank_gap = None  # ask it every time
    m.recall("valve pressure boiler", limit=3, reinforce=False)
    assert by_length.calls == 1


def test_the_reranker_is_asked_when_the_best_notes_are_close(tmp_path):
    by_length.calls = 0
    m = Mind(tmp_path / "m.engram", rerank=by_length)
    for i in range(6):
        m.remember(f"cat note number {i} " + "x" * i)
    m.recall("cat note", limit=3, reinforce=False)
    assert by_length.calls == 1


# ------------------------------------------------------- folding at close
def test_close_folds_the_saves_into_one_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "m.engram"
    with Mind(path) as m, m.batch():
        for i in range(400):
            m.remember(f"note {i} about topic {i % 7}")
    monkeypatch.setattr(mind, "COMPACT_AT", 0)  # any growth counts as grown
    m = Mind(path)
    for i in range(60):  # one save each: deltas after the snapshot
        m.remember(f"later note {i}")
    disk = m._cx._disk
    assert disk.end > disk.base
    m.close()
    m = Mind(path)
    disk = m._cx._disk
    assert disk.end == disk.base  # nothing to replay
    assert m.recall("later note 59", limit=1, reinforce=False)[0].note.text == "later note 59"
    m.close()


def test_a_small_growth_is_left_for_later(tmp_path, monkeypatch):
    path = tmp_path / "m.engram"
    with Mind(path) as m, m.batch():
        for i in range(400):
            m.remember(f"note {i} about topic {i % 7}")
    monkeypatch.setattr(mind, "COMPACT_AT", 0)
    m = Mind(path)
    m.remember("one more")  # far under a tenth of the file
    m.close()
    m = Mind(path)
    assert m._cx._disk.end > m._cx._disk.base
    m.close()


# --------------------------------------------------- background embedding
class Embed:
    """Counts the texts embedded, and on which thread."""

    name = "count:v1"

    def __init__(self, fail_in_background=False):
        self.where = []
        self.fail = fail_in_background

    def __call__(self, text):
        return self.many([text])[0]

    def many(self, texts):
        here = threading.current_thread().name
        if self.fail and here == "engram-embed":
            raise RuntimeError("model not ready")
        self.where += [here] * len(texts)
        return [[float(len(t)), float(t.count("a")), 1.0] for t in texts]


def test_notes_are_embedded_while_they_are_written(tmp_path):
    e = Embed()
    with Mind(tmp_path / "m.engram", embed=e) as m:
        for i in range(12):
            m.remember(f"note {i} about apples")
        m._bg.wait()
        assert e.where == ["engram-embed"] * 12
        m.recall("apples", reinforce=False)
        assert len(e.where) == 12 + 1  # only the query was embedded at recall
        assert len(m._mvec.by) == 12


def test_a_note_changed_since_is_embedded_again(tmp_path):
    e = Embed()
    with Mind(tmp_path / "m.engram", embed=e) as m:
        nid = m.remember("first words")
        m._bg.wait()
        m._bg.done[nid] = (0, [1.0, 0.0, 0.0])  # as if made from other text
        m.recall("words", reinforce=False)
        assert e.where.count("MainThread") == 2  # the note again, and the query


def test_a_failing_background_embed_falls_back_to_the_catch_up(tmp_path):
    e = Embed(fail_in_background=True)
    with Mind(tmp_path / "m.engram", embed=e) as m:
        for i in range(5):
            m.remember(f"note {i}")
        m._bg.wait()
        assert m.recall("note", reinforce=False)
        assert e.where.count("MainThread") == 5 + 1 and len(m._mvec.by) == 5


def test_it_can_be_switched_off(tmp_path):
    e = Embed()
    with Mind(tmp_path / "m.engram", embed=e, embed_in_background=False) as m:
        m.remember("a note")
        assert m._bg is None and e.where == []


def test_vectors_made_in_the_background_are_kept_at_close(tmp_path):
    e = Embed()
    path = tmp_path / "m.engram"
    with Mind(path, embed=e) as m:
        for i in range(8):
            m.remember(f"note {i}")
        m._bg.wait()  # close itself waits for nothing
    assert os.path.exists(str(path) + ".vectors")
    e2 = Embed()
    with Mind(path, embed=e2, embed_in_background=False) as m:
        m.recall("note", reinforce=False)
        assert len(e2.where) == 1  # just the query


def test_close_does_not_wait_for_the_model(tmp_path):
    gate = threading.Event()

    class Slow(Embed):
        def many(self, texts):
            if threading.current_thread().name == "engram-embed":
                gate.wait(5)
            return super().many(texts)

    e = Slow()
    path = tmp_path / "m.engram"
    m = Mind(path, embed=e)
    m.remember("a note")
    m.close()  # returns while the model is still busy
    gate.set()
    e2 = Embed()
    with Mind(path, embed=e2, embed_in_background=False) as m:
        assert m.recall("note", reinforce=False)
        assert len(e2.where) == 2  # the note, then the query


@pytest.mark.parametrize("signs", [True, False])
def test_the_deep_layer_searches_by_either_gist_ranking(tmp_path, monkeypatch, signs):
    monkeypatch.setattr(meaning, "DEEP_MIN", 300)
    monkeypatch.setattr(_deep, "SIGNS", signs)
    g = _rng(14)
    v = Vectors("m", "t1")
    rows = g.standard_normal((1200, 32)).astype(np.float32)
    for i, r in enumerate(rows, 1):
        v.put(i, f"note {i}", r.tolist())
    path = str(tmp_path / "x.vectors")
    v.save(path)
    w = Vectors.load(path, "m", "t1")
    assert w._deep is not None
    monkeypatch.setattr(_deep, "RESCORE", 600)  # half of them reread
    unit = np.array([np.frombuffer(w.vector(i), np.float32) for i in range(1, 1201)])  # as kept: 8-bit
    hit = 0
    for s in range(30):
        q = g.standard_normal(32)
        exact = int(np.argmax(unit @ q)) + 1
        hit += next(iter(w.search(q.tolist(), top=5))) == exact
        among = set(range(1, 1201, 2)) | {exact}
        assert exact in w.search(q.tolist(), among, top=5)
    assert hit == 30
