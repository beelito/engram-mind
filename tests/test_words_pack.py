"""The word index's copy on disk is byte for byte the same whether its lists
are packed by the compiled core or by Python, and whether untouched lists
are copied all at once or one by one."""
import random
from types import SimpleNamespace

import pytest

from engram import _kernels, _words

pytest.importorskip("numpy")

VOCAB = [f"w{i}" for i in range(400)] + ["deploy", "server", "meteor", "tablet"]


def _note(g):
    return SimpleNamespace(text=" ".join(g.choice(VOCAB) for _ in range(g.randint(1, 30))),
                           subject=g.choice(["", "Meteor"]), kind="fact", tags="")


def _index(seed):
    g = random.Random(seed)
    idx, notes = _words.Words(), {}
    for nid in range(1, 3000):
        notes[nid] = _note(g)
        idx.put(nid, notes[nid])
    for nid in g.sample(sorted(notes), 100):  # changed
        new = _note(g)
        idx.put(nid, new, notes[nid])
        notes[nid] = new
    for nid in g.sample(sorted(notes), 200):  # forgotten, words left in the lists
        idx.drop(nid)
    return idx, g


def _bytes(idx, path, *, pack, bulk, monkeypatch):
    monkeypatch.setattr(_kernels, "pack_lists", pack)
    monkeypatch.setattr(_words, "BULK_COPY", bulk)
    idx.save(str(path), "t")
    return path.read_bytes()


@pytest.mark.parametrize("seed", range(4))
def test_pack_lists_matches_python(seed, tmp_path, monkeypatch):
    core = _kernels.pack_lists
    if core is None:
        pytest.skip("compiled core without WORDS")
    idx, g = _index(seed)
    assert _bytes(idx, tmp_path / "a", pack=core, bulk=True, monkeypatch=monkeypatch) == \
        _bytes(idx, tmp_path / "b", pack=None, bulk=True, monkeypatch=monkeypatch)
    # read back with notes forgotten since: every list is unpacked and packed again
    back = _words.Words.load(str(tmp_path / "a"), "t")
    back.drop(5)
    for nid in range(3000, 3050):
        back.put(nid, _note(g))
    assert _bytes(back, tmp_path / "c", pack=core, bulk=True, monkeypatch=monkeypatch) == \
        _bytes(back, tmp_path / "d", pack=None, bulk=True, monkeypatch=monkeypatch)


@pytest.mark.parametrize("seed", range(3))
def test_untouched_lists_copied_all_at_once(seed, tmp_path, monkeypatch):
    idx, g = _index(seed)
    idx.save(str(tmp_path / "a"), "t")
    one = _words.Words.load(str(tmp_path / "a"), "t")
    two = _words.Words.load(str(tmp_path / "a"), "t")
    for nid in range(3000, 3040):  # new notes touch some words; the rest stay packed
        note = _note(g)
        one.put(nid, note)
        two.put(nid, note)
    fast = _bytes(one, tmp_path / "fast", pack=_kernels.pack_lists, bulk=True, monkeypatch=monkeypatch)
    slow = _bytes(two, tmp_path / "slow", pack=None, bulk=False, monkeypatch=monkeypatch)
    assert fast == slow
    back = _words.Words.load(str(tmp_path / "fast"), "t")
    assert back is not None and back.scores("deploy server") == two.scores("deploy server")


def _index_both(seed, monkeypatch, texts=None):
    g = random.Random(seed)
    notes = []
    for nid in range(1, 2500):
        n = _note(g)
        if g.random() < 0.1:
            n.text += g.choice([" caf\u00e9", " \u212a", " ING things", " Testing CODES", " 42 4.2 a_b"])
        if g.random() < 0.05:
            n.subject = None
        notes.append((nid, n))
    out = []
    for core in (_kernels.Indexer, None):
        monkeypatch.setattr(_kernels, "Indexer", core)
        idx = _words.Words()
        for nid, n in notes:
            idx.put(nid, n, version=1 + (nid % 7 == 0))
        out.append(idx)
    return out


@pytest.mark.parametrize("seed", range(4))
def test_indexer_matches_python(seed, monkeypatch, tmp_path):
    if _kernels.Indexer is None:
        pytest.skip("compiled core without WORDS")
    a, b = _index_both(seed, monkeypatch)
    assert list(a.post.items()) == list(b.post.items())  # the same lists, in the same order
    assert a.stat == b.stat and a.lens == b.lens and a.total == b.total and a.vers == b.vers
    assert a.changes == b.changes
    monkeypatch.setattr(_kernels, "pack_lists", None)
    a.save(str(tmp_path / "a"), "t")
    b.save(str(tmp_path / "b"), "t")
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
