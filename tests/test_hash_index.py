"""A file opened with saved changes finds values by its saved hash table,
without building whole dictionaries, and gives the same answers as one that
builds them."""
import random

import pytest

from engram import Cortex
from engram import _disk
from engram import _store as store_mod
from engram._store import stable_hash
from models import Pet

np = pytest.importorskip("numpy")
N = 5000  # past one page of values, so the column is saved in pages with a hash table


def tick():
    t = [1000.0]

    def clock():
        t[0] += 1.0
        return t[0]
    return clock


def built(col):
    try:
        return object.__getattribute__(col, "lookup")
    except AttributeError:
        return None


def test_equal_values_hash_alike():
    assert stable_hash(1) == stable_hash(1.0) == stable_hash(True)
    assert stable_hash(0) == stable_hash(0.0) == stable_hash(False)
    assert stable_hash(-0.0) != stable_hash(0.0)
    assert stable_hash("1") != stable_hash(1)
    assert stable_hash(None) is not None
    assert stable_hash(float("nan")) is None
    assert stable_hash((1, 2)) is None


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_changes_after_opening_match_a_full_dictionary(tmp_path, seed):
    rng = random.Random(seed)
    path = str(tmp_path / "pets.engram")
    brain = Cortex.open(path, clock=tick())
    refs = [brain.encode(Pet(f"p{i}", "pug", i % 12, float(i))) for i in range(N)]
    brain.save(compact=True)

    back = Cortex.open(path, clock=tick())
    (store,) = back._stores.values()
    name = store.cols[0]
    assert name._hidx is not None
    # Repeat old names, add new ones, drop some, and reuse dropped names.
    for _ in range(400):
        roll = rng.random()
        if roll < 0.3:
            refs.append(back.encode(Pet(f"p{rng.randrange(N)}", "beagle", 1, 0.5)))
        elif roll < 0.6:
            refs.append(back.encode(Pet(f"new{rng.randrange(200)}", "pug", 2, 1.5)))
        elif roll < 0.85:
            r = refs.pop(rng.randrange(len(refs)))
            if r in back:
                back.forget(r)
        else:
            r = rng.choice(refs)
            if r in back:
                back.update(r, name=f"p{rng.randrange(N)}")
    back.save()
    assert built(name) is None  # all of it found by the hash table

    lazy = Cortex.open(path, clock=tick())
    with pytest.MonkeyPatch.context() as mp:  # the same file read the old way: whole dictionaries
        mp.setattr(store_mod.Column, "_probe", lambda self, value, k: store_mod._ALL)
        mp.setattr(store_mod.Column, "codes_for", lambda self, vals: [self.code_for(v) for v in vals])
        full = Cortex.open(path, clock=tick())
        for st in full._stores.values():
            for col in st.cols:
                col.lookup  # noqa: B018 - built now
    for b in (lazy, full):
        b.encode(Pet("p7", "pug", 3, 0.0))
        b.encode(Pet("brand new", "pug", 3, 0.0))
    for probe in ["p7", "p4999", "new3", "brand new", "missing"]:
        assert lazy.count(Pet, name=probe) == full.count(Pet, name=probe) == back.count(Pet, name=probe) + (probe in ("p7", "brand new"))
        assert set(lazy.find(Pet, name=probe)) == set(full.find(Pet, name=probe))
    (ls,) = lazy._stores.values()
    (fs,) = full._stores.values()
    for lc, fc in zip(ls.cols, fs.cols):
        assert list(lc.codes) == list(fc.codes)
        assert sorted(lc.free) == sorted(fc.free)
        assert lc.lookup == fc.lookup  # building it late gives the same dictionary
    lazy.save(compact=True)
    again = Cortex.open(path)
    assert len(again) == len(full)


def test_without_numpy_no_table_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(_disk, "_np", None)
    path = str(tmp_path / "pets.engram")
    brain = Cortex.open(path)
    for i in range(N):
        brain.encode(Pet(f"p{i}", "pug", 1, 0.0))
    brain.save(compact=True)
    back = Cortex.open(path)
    (store,) = back._stores.values()
    assert store.cols[0]._hidx is None
    back.encode(Pet("p3", "pug", 2, 0.0))
    assert back.count(Pet, name="p3") == 2
