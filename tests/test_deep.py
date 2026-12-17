"""The deep layer: vectors on disk sorted into topics, a gist of each in memory."""

import zlib

import pytest

np = pytest.importorskip("numpy")

from engram import Mind, meaning  # noqa: E402
from engram import _deep  # noqa: E402
from engram.meaning import Vectors  # noqa: E402

DIM = 32


def vec(seed: int) -> list[float]:
    return np.random.default_rng(seed).standard_normal(DIM).tolist()


@pytest.fixture
def small_deep(monkeypatch):
    """A deep layer from 300 vectors on (instead of 50,000)."""
    monkeypatch.setattr(meaning, "DEEP_MIN", 300)


def filled(n: int, token: str = "t1") -> Vectors:
    v = Vectors("m", token)
    for i in range(1, n + 1):
        v.put(i, f"note {i}", vec(i))
    return v


def plain_search(v: Vectors, q, among=None, top=10):
    """The same search with every vector in memory, scored in full."""
    ids = list(v.by)
    rows = np.array([np.frombuffer(v.vector(i), dtype=np.float32) for i in ids])
    qv = np.frombuffer(meaning._unit(q), dtype=np.float32)
    sims = rows @ qv
    out = sorted(((s, i) for s, i in zip(sims.tolist(), ids) if among is None or i in among), reverse=True)
    return {i: s for s, i in out[:top]}


def test_a_large_set_is_saved_as_a_deep_layer_and_searched_the_same(tmp_path, small_deep, monkeypatch):
    path = str(tmp_path / "x.vectors")
    v = filled(1000)
    v.save(path)
    assert open(path, "rb").read(len(_deep.MAGIC)) == _deep.MAGIC
    assert v._deep is not None and not v._row and len(v) == 1000  # all moved to the deep layer
    w = Vectors.load(path, "m", "t1")
    assert w._deep is not None and len(w) == 1000 and w.topic_count() == _deep.topics_for(1000)
    monkeypatch.setattr(_deep, "RESCORE", 5000)  # read every vector in full: exactly the plain search
    for s in range(20):
        q = vec(10_000 + s)
        got, want = w.search(q, top=10), plain_search(w, q)
        assert list(got) == list(want)
        assert got == pytest.approx(want, abs=1e-6)
    # with a filter, few notes and many
    few, many = set(range(1, 60)), set(range(1, 1001)) - {3, 4, 5}
    q = vec(99)
    assert list(w.search(q, few, top=5)) == list(plain_search(w, q, few, top=5))
    assert list(w.search(q, many, top=5)) == list(plain_search(w, q, many, top=5))


def test_the_gist_finds_nearly_all_of_the_best(tmp_path, small_deep, monkeypatch):
    path = str(tmp_path / "x.vectors")
    centres = np.random.default_rng(7).standard_normal((30, 384))

    def big(seed):  # notes and queries near one of 30 themes, as real text is
        r = np.random.default_rng(seed)
        return (centres[seed % 30] + 0.8 * r.standard_normal(384)).tolist()
    v = Vectors("m", "t1")
    for i in range(1, 3001):
        v.put(i, f"note {i}", big(i))
    v.save(path)
    w = Vectors.load(path, "m", "t1")
    monkeypatch.setattr(_deep, "RESCORE", 300)  # a tenth of the notes read in full
    found = 0
    for s in range(30):
        q = big(20_000 + s)
        found += len(set(w.search(q, top=10)) & set(plain_search(w, q)))
    assert found >= 0.9 * 300


def test_changes_after_the_deep_layer_survive_save_and_reopen(tmp_path, small_deep):
    path = str(tmp_path / "x.vectors")
    v = filled(1000)
    v.save(path)
    v.put(5, "note 5 changed", vec(5005))  # replaces a deep row
    v.put(2001, "new note", vec(2001))  # a new one
    v.drop(7)  # drops a deep row
    v.drop(2001)
    v.put(2002, "another", vec(2002))
    assert v.has(5, "note 5 changed") and not v.has(5, "note 5") and 7 not in v.by
    v.save(path)  # appended, not consolidated: 3 changes in 1000
    assert v._deep is not None and set(v._row) == {5, 2002}
    w = Vectors.load(path, "m", "t1")
    assert len(w) == len(v) == 1000
    assert set(w.by) == set(v.by)
    assert w.has(5, "note 5 changed") and w.has(2002, "another") and 7 not in w.by and 2001 not in w.by
    for i in (1, 5, 500, 2002):
        assert list(w.vector(i)) == pytest.approx(list(v.vector(i)), abs=1e-3)
    q = vec(5005)  # note 5's new vector: found as itself
    assert next(iter(w.search(q, top=3))) == 5


def test_a_big_enough_change_consolidates(tmp_path, small_deep):
    path = str(tmp_path / "x.vectors")
    v = filled(1000)
    v.save(path)
    for i in range(1001, 1201):
        v.put(i, f"note {i}", vec(i))
    v.save(path)  # 200 fresh of 1200: past a tenth, written again as one deep layer
    assert not v._row and v._deep.n == 1200
    w = Vectors.load(path, "m", "t1")
    assert len(w) == 1200 and w.has(1100, "note 1100")


def test_a_copy_shares_the_deep_layer_until_it_changes(tmp_path, small_deep):
    path = str(tmp_path / "x.vectors")
    v = filled(1000)
    v.save(path)
    c = v.copy()
    c.drop(3)
    c.put(4, "changed in the copy", vec(444))
    assert 3 in v.by and v.has(4, "note 4")
    assert 3 not in c.by and c.has(4, "changed in the copy")
    v.drop(9)
    assert 9 in c.by


def test_heat_learns_a_places_topics_fades_and_is_kept(tmp_path, small_deep):
    path = str(tmp_path / "x.vectors")
    v = filled(1000)
    v.save(path)
    day = 86400.0
    t = v.topics_of([10])[0]
    for _ in range(3):
        v.heat_up("kiln", [t], 0.0, 14 * day)
    v.heat_up("kiln", [t + 1 if t + 1 < v.topic_count() else 0], 0.0, 14 * day)
    hot = v.hot("kiln", 14 * day, 14 * day)
    assert hot[0][0] == t and hot[0][1] == pytest.approx(1.5)  # three uses, halved after two weeks
    assert v.hot("harbor", 0.0, 14 * day) == []
    v.save(path)
    w = Vectors.load(path, "m", "t1")
    assert w.hot("kiln", 14 * day, 14 * day) == hot
    assert w.warm_up("kiln", 14 * day, 14 * day, top=1) == [t]
    assert t in w._deep.resident_topics()


def test_letting_go_of_topics_past_the_limit(tmp_path, small_deep, monkeypatch):
    path = str(tmp_path / "x.vectors")
    filled(2000).save(path)
    w = Vectors.load(path, "m", "t1")
    monkeypatch.setattr(_deep, "KEEP_MB", 0)  # keep only the last topic read
    for s in range(5):
        w.search(vec(30_000 + s), top=5)
    assert len(w._deep.resident_topics()) == 1


class _Embed:
    name = "test-words-32"

    def _one(self, text):
        v = np.zeros(DIM)
        for word in text.lower().split():
            v += np.random.default_rng(zlib.crc32(word.encode())).standard_normal(DIM)
        return v.tolist()

    def many(self, texts):
        return [self._one(t) for t in texts]

    def __call__(self, text):
        return self._one(text)


WORDS = ("garden hose shed light timer bike lock passport drawer kitchen tap dentist "
         "tuesday invoice client kiln screen colour button settings stitch preview").split()


def _notes(n):
    rng = np.random.default_rng(1)
    return [" ".join(rng.choice(WORDS, 6).tolist()) + f" item {i}" for i in range(n)]


def test_recall_through_the_deep_layer_matches_memory(tmp_path, monkeypatch):
    texts = _notes(1200)
    clock = [1_700_000_000.0]
    path = str(tmp_path / "m.engram")
    with Mind(path, embed=_Embed(), clock=lambda: clock[0], place="kiln") as m:
        with m.batch():
            for t in texts:
                m.remember(t)
        m.embed_notes()
        queries = ["where is the garden hose", "kiln settings screen", "dentist on tuesday"]
        before = [[h.id for h in m.recall(q, reinforce=False, limit=5)] for q in queries]
        assert m._mvec._deep is None  # small: every vector in memory
    monkeypatch.setattr(meaning, "DEEP_MIN", 300)
    monkeypatch.setattr(_deep, "RESCORE", 5000)
    with Mind(path, embed=_Embed(), clock=lambda: clock[0], place="kiln") as m:
        m.recall("anything", reinforce=False)
        m._mvec.changes += 1
        m._save_vectors()  # written as a deep layer
        assert m._mvec._deep is not None
    with Mind(path, embed=_Embed(), clock=lambda: clock[0], place="kiln") as m:
        after = [[h.id for h in m.recall(q, reinforce=False, limit=5)] for q in queries]
        assert after == before
        m.recall("kiln settings screen")  # a real use: its topics warm up for this place
        assert m.hot_topics() and m.hot_topics()[0]["heat"] > 0
        assert m.hot_topics("harbor") == []
        assert m.focus("kiln", "the settings screen") > 0
        new = m.remember("the stitch preview lags on the tablet")
        assert m.recall("stitch preview lags tablet", reinforce=False, limit=1)[0].id == new
    with Mind(path, embed=_Embed(), clock=lambda: clock[0], place="kiln") as m:
        assert m.hot_topics()  # kept beside the store
        assert m.recall("stitch preview lags tablet", reinforce=False, limit=1)[0].note.text.startswith("the stitch")
