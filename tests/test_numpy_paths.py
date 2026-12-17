"""The numpy paths give the same answers, to the last bit, as the plain
Python ones: word scores, kept changes beside packed lists, and recall."""
import random

import pytest

import engram._words as words_mod
import engram.mind as mind_mod
from engram import Mind
from engram.mind import Note
from engram._words import Words

np = pytest.importorskip("numpy")

VOCAB = [f"w{i}" for i in range(300)] + ["passport", "garden", "hose", "bike", "lock", "keys"]


def text(rng):
    return " ".join(rng.choice(VOCAB) for _ in range(rng.randint(3, 14)))


def note(rng):
    return Note(text(rng))


def both(monkeypatch, fn):
    fast = fn()
    with monkeypatch.context() as mp:
        mp.setattr(words_mod, "_np", None)
        mp.setattr(mind_mod._meaning_mod, "_np", None)
        slow = fn()
    return fast, slow


@pytest.mark.parametrize("seed", [1, 2])
def test_kept_changes_score_the_same_as_unpacked_lists(tmp_path, monkeypatch, seed):
    rng = random.Random(seed)
    idx = Words()
    notes = {i: note(rng) for i in range(1, 3000)}
    for nid, t in notes.items():
        idx.put(nid, t)
    path = str(tmp_path / "w.words")
    idx.save(path, "tok")
    back = Words.load(path, "tok")
    ref = Words.load(path, "tok")  # the same, with every list unpacked first
    for w in list(ref._packed[0]):
        ref._list(w)
    nxt = 3000
    for _ in range(600):  # new notes, changed notes, notes dropped with and without their words
        roll = rng.random()
        if roll < 0.4:
            notes[nxt] = note(rng)
            back.put(nxt, notes[nxt])
            ref.put(nxt, notes[nxt])
            nxt += 1
        elif roll < 0.75:
            nid = rng.choice(list(notes))
            new = note(rng)
            back.put(nid, new, old=notes[nid])
            ref.put(nid, new, old=notes[nid])
            notes[nid] = new
        elif roll < 0.9:
            nid = rng.choice(list(notes))
            back.drop(nid, old=notes[nid])
            ref.drop(nid, old=notes.pop(nid))
        else:
            nid = rng.choice(list(notes))
            notes.pop(nid)
            back.drop(nid)
            ref.drop(nid)
    assert back._pend  # changes are being kept beside packed lists
    queries = [text(rng) for _ in range(40)]
    among = set(rng.sample(sorted(notes), 900))
    for q in queries:
        for k in (None, 20, 3):
            for am in (None, among):
                kept, slow = both(monkeypatch, lambda: back.top(q, k, am))
                assert kept == slow
                assert kept == ref.top(q, k, am)
    back.save(path, "tok")
    ref.save(path + "2", "tok")
    again, ref2 = Words.load(path, "tok"), Words.load(path + "2", "tok")
    assert not back._pend
    for q in queries:  # saved, the lists are the same as if unpacked from the start
        assert again.top(q, 10) == ref2.top(q, 10)
        assert again.top(q, None) == ref2.top(q, None)


def test_recall_is_the_same_with_numpy_or_without(monkeypatch):
    t = [1_000_000.0]
    rng = random.Random(7)
    m = Mind(None, clock=lambda: t[0])
    with m.batch():
        for i in range(6000):
            t[0] += 600.0
            m.remember(text(rng), pinned=(i % 1500 == 0))
    for nid in m._ids()[50:2000:29]:
        m._cx._reinforce(nid, t[0], 1.5)
    t[0] += 86400.0 * 3
    start, end = 1_000_000.0 + 600 * 1000, 1_000_000.0 + 600 * 5000
    for q in ["passport", "garden hose", "bike lock keys", "w7 w19 w200", None]:
        for span in ({}, {"since": start, "until": end}):
            fast, slow = both(monkeypatch, lambda: [(h.id, h.score) for h in
                                                    m.recall(q, reinforce=False, limit=8, **span)])
            assert fast == slow


class _Embed:
    """A small fixed meaning model for tests: each word a fixed direction."""
    name, dim = "test-16", 16

    def __call__(self, text):
        v = [0.0] * self.dim
        for w in text.lower().split():
            r = random.Random(w)
            for j in range(self.dim):
                v[j] += r.uniform(-1, 1)
        return v

    def many(self, texts):
        return [self(t) for t in texts]


def test_meaning_mixed_on_arrays_matches_the_plain_steps():
    t = [1_000_000.0]
    rng = random.Random(11)
    m = Mind(None, clock=lambda: t[0], embed=_Embed())
    with m.batch():
        for i in range(3000):
            t[0] += 600.0
            m.remember(text(rng))
    ids = m._candidates(None, None, None)
    now = t[0] + 86400.0
    for q in ["passport", "garden hose", "bike lock keys", "w7 w19 w200", "zzz nothing", "w3"]:
        fast = m._scored_np(q, ids, None, now)
        rel, cut = m._relevance(q, ids, None)
        slow = (m._mixed(rel, now), cut)
        assert list(fast[0].items()) == list(slow[0].items()) and fast[1] == slow[1]
