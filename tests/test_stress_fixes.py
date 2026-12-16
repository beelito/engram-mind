"""Regression tests for problems the stress test found (stress/ has the runs)."""
import enum
import os
import random

import pytest

from engram import Cortex, DamagedFile, FileChanged
from engram import _disk
from engram._store import build_lookup, key
from models import Pet


class Perm(enum.IntFlag):
    READ = 1
    WRITE = 2
    RUN = 4


def tick():
    t = [1000.0]

    def clock():
        t[0] += 1.0
        return t[0]
    return clock


def test_combined_int_flags_round_trip(tmp_path):
    brain = Cortex()
    both = brain.encode([Perm.READ | Perm.WRITE, Perm.RUN, Perm(0)])
    assert brain.recall(both) == [Perm.READ | Perm.WRITE, Perm.RUN, Perm(0)]
    brain.save(tmp_path / "f.engram")
    assert Cortex.open(tmp_path / "f.engram").recall(both) == [Perm.READ | Perm.WRITE, Perm.RUN, Perm(0)]


def test_build_lookup_matches_the_plain_version():
    rng = random.Random(3)
    pool = [0, 0.0, -0.0, False, True, 1, 1.0, None, "", "a", b"a", 2, 2.0, (), "0"]
    for _ in range(3000):
        values = [rng.choice(pool) for _ in range(rng.randrange(0, 12))]
        free = {i for i in range(len(values)) if rng.random() < 0.3}
        plain = {key(v): i for i, v in enumerate(values) if i not in free}
        got = build_lookup(values, free)
        assert got == plain


def test_small_changes_after_reopening_keep_exact_values(tmp_path):
    path = tmp_path / "f.engram"
    brain = Cortex(clock=tick())
    refs = [brain.encode(Pet(f"p{i}", "pug", i, 0.0)) for i in range(50)]
    brain.save(path)
    brain = Cortex.open(path, clock=tick())
    brain.update(refs[3], weight=-0.0)
    brain.update(refs[4], name=None)
    brain.update(refs[5], age=True)
    brain.save()
    back = Cortex.open(path)
    w = back.recall(refs[3]).weight
    assert w == 0.0 and str(w) == "-0.0"
    assert back.recall(refs[4]).name is None
    assert back.recall(refs[5]).age is True
    assert back.recall(refs[6]) == Pet("p6", "pug", 6, 0.0)
    assert len(back.find(Pet, breed="pug")) == 50


def test_changing_an_opened_store_copies_its_columns(tmp_path):
    path = tmp_path / "f.engram"
    brain = Cortex()
    refs = [brain.encode(Pet(f"p{i}", "pug", i, 1.0)) for i in range(200)]
    brain.save(path)
    brain = Cortex.open(path)
    brain.update(refs[0], age=99)
    assert [brain.recall(r).age for r in refs[:5]] == [99, 1, 2, 3, 4]
    assert brain.recall(refs[199]) == Pet("p199", "pug", 199, 1.0)


def test_saves_write_only_new_history(tmp_path):
    path = tmp_path / "f.engram"
    brain = Cortex(clock=tick())
    ref = brain.encode(Pet("rex", "pug", 0, 1.0))
    other = brain.encode(Pet("max", "pug", 0, 1.0))
    brain.save(path)
    for i in range(1, 2001):
        brain.update(ref, age=i)
    brain.save()
    before = os.path.getsize(path)
    for i in range(50):
        brain.update(ref, name=f"rex{i}")
        brain.save()
    grown = os.path.getsize(path) - before
    assert grown < 50 * 2000  # each save adds a few hundred bytes, not the whole history
    back = Cortex.open(path)
    assert len(back.history(ref)) == 2051
    assert back.recall(ref, as_of=1000).age == 999
    assert back.recall(ref).name == "rex49"
    back.forget(other)
    back.update(ref, age=-1)
    back.save()
    again = Cortex.open(path)
    assert len(again.history(ref)) == 2052 and len(again.memories(Pet)) == 1


def test_two_writers_on_one_file_cannot_lose_a_save(tmp_path):
    path = tmp_path / "f.engram"
    a = Cortex()
    a.encode(Pet("a", "pug", 1, 1.0))
    a.save(path)
    b = Cortex.open(path)
    a.encode(Pet("a2", "pug", 1, 1.0))
    a.save()
    b.encode(Pet("b", "pug", 1, 1.0))
    with pytest.raises(FileChanged):
        b.save()
    with pytest.raises(FileChanged):
        b.save(compact=True)
    back = Cortex.open(path)
    names = sorted(back.recall(r).name for r in back.memories(Pet))
    assert names == ["a", "a2"]
    fresh = Cortex.open(tmp_path / "new.engram")
    Cortex().save(tmp_path / "new.engram")
    with pytest.raises(FileChanged):
        fresh.save()


def saved_three_times(path):
    brain = Cortex()
    brain.encode_many(Pet(f"p{i}", "pug", i, 1.0) for i in range(100))
    brain.save(path)
    for k in range(2):
        brain.encode(Pet(f"later{k}", "beagle", k, 1.0))
        brain.save()
    return open(path, "rb").read()


def test_a_crash_cut_save_is_dropped_but_finished_saves_stay(tmp_path):
    path = tmp_path / "f.engram"
    data = saved_three_times(path)
    with open(path, "wb") as f:
        f.write(data[:-7])  # the last save cut short
    back = Cortex.open(path)
    assert [back.recall(r).name for r in back.find(Pet, breed="beagle")] == ["later0"]
    back.encode(Pet("after", "beagle", 9, 1.0))
    back.save()  # drops the torn bytes and appends
    again = Cortex.open(path)
    assert len(again.find(Pet, breed="beagle")) == 2


def test_damage_raises_instead_of_returning_wrong_data(tmp_path):
    path = tmp_path / "f.engram"
    data = saved_three_times(path)
    good = {f"p{i}" for i in range(100)} | {"later0", "later1"}
    rng = random.Random(5)
    raised = 0
    for _ in range(80):
        blob = bytearray(data)
        blob[rng.randrange(len(_disk.MAGIC), len(blob))] ^= 1 << rng.randrange(8)
        with open(path, "wb") as f:
            f.write(blob)
        try:
            back = Cortex.open(path)
        except DamagedFile:
            raised += 1
            continue
        # Opened: a flip in padding, or in the last save, which then reads as
        # cut short by a crash. Either way the data is a state really saved.
        names = {back.recall(r).name for r in back.memories(Pet)}
        assert names in (good, good - {"later1"})
    assert raised > 60
    with open(path, "wb") as f:
        f.write(b"not an engram file at all")
    with pytest.raises(DamagedFile):
        Cortex.open(path)


@pytest.mark.parametrize("old", [4, 5])
def test_older_format_files_still_open_and_save(tmp_path, monkeypatch, old):
    path = tmp_path / "old.engram"
    old_magic = next(m for m, v in _disk.MAGICS.items() if v == old)
    monkeypatch.setattr(_disk, "MAGIC", old_magic)
    real = _disk._Writer.__init__
    monkeypatch.setattr(_disk._Writer, "__init__", lambda self, f, at, version=old: real(self, f, at, old))
    monkeypatch.setattr(_disk, "_attach", lambda cx, p, end, maps, version=old,
                        _a=_disk._attach: _a(cx, p, end, maps, old))
    brain = Cortex()
    ref = brain.encode(Pet("old", "pug", 1, 1.0))
    brain.encode_many(Pet(f"p{i}", "beagle", i, 1.0) for i in range(500))
    brain.save(path)
    monkeypatch.undo()
    assert open(path, "rb").read(len(old_magic)) == old_magic
    back = Cortex.open(path)
    assert back.recall(ref) == Pet("old", "pug", 1, 1.0)
    back.update(ref, age=2)
    back.encode_many(Pet(f"q{i}", "beagle", i, 1.0) for i in range(500))
    back.save()  # appended in the file's own format
    assert open(path, "rb").read(len(old_magic)) == old_magic
    again = Cortex.open(path)
    assert again.recall(ref).age == 2 and len(again.find(Pet, breed="beagle")) == 1000
    again.save(compact=True)  # a new snapshot is written in the current format
    assert open(path, "rb").read(len(_disk.MAGIC)) == _disk.MAGIC
    last = Cortex.open(path)
    assert last.recall(ref).age == 2 and len(last.find(Pet, breed="beagle")) == 1000


def test_blocks_and_saves_are_compressed(tmp_path):
    brain = Cortex()
    text = "the same few words again and again in a long note "
    refs = brain.encode_many(Pet(f"{text}{i}", "beagle", i % 7, 1.0) for i in range(3000))
    brain.save(tmp_path / "z.engram")
    raw = sum(len(f"{text}{i}") for i in range(3000))
    assert (tmp_path / "z.engram").stat().st_size < raw / 2
    brain.encode_many(Pet(f"{text}more {i}", "pug", 1, 1.0) for i in range(2000))
    brain.save()  # a large save, appended compressed
    back = Cortex.open(tmp_path / "z.engram")
    assert back.recall(refs[1234]).name == f"{text}1234"
    assert len(back.find(Pet, breed="pug")) == 2000


def test_large_columns_are_saved_in_pages_read_one_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(_disk, "PAGE", 64)
    brain = Cortex()
    refs = brain.encode_many(Pet(f"pet {i}", ["beagle", "pug"][i % 2], i % 9, 1.0) for i in range(1000))
    brain.save(tmp_path / "p.engram")
    back = Cortex.open(tmp_path / "p.engram")
    names = [c for st in back._stores.values() for c in st.cols if len(c.values) > 64]
    assert names and all(type(c.values) is _disk._Paged for c in names)
    assert back.recall(refs[777]).name == "pet 777"
    assert sum(g is not None for g in names[0].values._got) <= 2  # only the pages read
    back.update(refs[5], name="renamed")
    new = back.encode_many(Pet(f"late {i}", "pug", 1, 1.0) for i in range(100))
    assert len(back.find(Pet, breed="pug")) == 600
    back.save()
    again = Cortex.open(tmp_path / "p.engram")
    assert again.recall(refs[5]).name == "renamed"
    assert again.recall(new[99]).name == "late 99"
    assert [again.recall(r).name for r in refs[::97]] == [f"pet {i}" for i in range(0, 1000, 97)]
    again.save(compact=True)
    last = Cortex.open(tmp_path / "p.engram")
    assert last.recall(refs[999]).name == "pet 999" and last.recall(refs[5]).name == "renamed"
    assert len(last.find(Pet, name="pet 500")) == 1
