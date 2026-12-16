"""Saving to an append-only file and opening it by mapping it."""
import os

import pytest

from engram import Cortex, gt
from engram import _bits
from models import Address, Dog, Person, Pet


def tick():
    t = [1000.0]

    def clock():
        t[0] += 1.0
        return t[0]
    return clock


def fill(brain, n=300):
    breeds = ["pitbull", "beagle", "pug"]
    return [brain.encode(Pet(f"p{i}", breeds[i % 3], i % 12, float(i))) for i in range(n)]


@pytest.mark.parametrize("index", [True, False])
def test_save_and_open_round_trip(tmp_path, index):
    path = tmp_path / "pets.engram"
    brain = Cortex(index=index, clock=tick())
    refs = fill(brain)
    ada = brain.encode(Person("Ada", 36, Address("1 Elm", "Leeds"), [Dog("Rex", "brown")]))
    brain.update(refs[5], age=99)
    brain.save(str(path))
    back = Cortex.open(str(path), clock=tick())
    assert back.recall(refs[7]) == brain.recall(refs[7])
    assert back.recall(ada) == brain.recall(ada)
    assert back.recall(refs[5], as_of=1).age == 5
    assert back.find(Pet, breed="pug", age__gt=9) == brain.find(Pet, breed="pug", age__gt=9)
    assert back.complete(name="p3", top=1)[0].ref == refs[3]
    assert len(back) == len(brain)
    assert back.stats()["indexed"] is index


def test_opening_maps_columns_and_loads_values_lazily(tmp_path):
    path = str(tmp_path / "pets.engram")
    brain = Cortex()
    refs = fill(brain)
    brain.save(path)
    back = Cortex.open(path)
    (store,) = back._stores.values()
    assert store.frozen
    assert all(isinstance(c.codes, memoryview) for c in store.cols)
    name_col = store.cols[0]
    with pytest.raises(AttributeError):
        object.__getattribute__(name_col, "values")  # not read yet
    assert back.recall(refs[1]).name == "p1"
    assert object.__getattribute__(name_col, "values")[1] == "p1"


def test_later_saves_append_only_the_changes(tmp_path):
    path = str(tmp_path / "pets.engram")
    brain = Cortex.open(path, clock=tick())  # a new file
    refs = fill(brain, 2000)
    brain.save()
    first = os.path.getsize(path)
    brain.update(refs[10], age=50)
    new = brain.encode(Pet("late", "pug", 3))
    brain.forget(refs[11])
    brain.save()
    grew = os.path.getsize(path) - first
    assert 0 < grew < first / 20
    brain.save()  # nothing changed: nothing written
    assert os.path.getsize(path) - first == grew

    back = Cortex.open(path, clock=tick())
    assert back.recall(refs[10]).age == 50
    assert back.recall(refs[10], as_of=1).age == 10
    assert back.recall(new).name == "late"
    assert refs[11] not in back
    assert back.count(Pet, breed="pug") == brain.count(Pet, breed="pug")

    back.update(refs[12], name="twelve")
    back.save()
    again = Cortex.open(path)
    assert again.recall(refs[12]).name == "twelve"
    assert again.recall(refs[10]).age == 50


def test_links_history_and_parents_survive_deltas(tmp_path):
    path = str(tmp_path / "people.engram")
    brain = Cortex.open(path, clock=tick())
    with brain.episode():
        ada = brain.encode(Person("Ada", 36, Address("1 Elm", "Leeds")))
        bob = brain.encode(Person("Bob", 40))
    brain.save()
    brain.update(ada, home=Address("9 Oak", "York"))
    brain.associate(ada, bob, 2.0)
    brain.save()
    back = Cortex.open(path, clock=tick())
    assert back.recall(ada).home.city == "York"
    assert back.recall(ada, as_of=1).home.city == "Leeds"
    assert back.associations(ada)[0].ref == bob
    home = back.engram(ada).values[2]
    assert back.contexts(home) == [ada]


def test_a_torn_last_frame_is_ignored(tmp_path):
    path = str(tmp_path / "pets.engram")
    brain = Cortex.open(path)
    refs = fill(brain, 50)
    brain.save()
    brain.update(refs[0], age=77)
    brain.save()
    with open(path, "ab") as f:
        f.write(b"EGF1\x03partial")  # a crash halfway through the next save
    back = Cortex.open(path)
    assert back.recall(refs[0]).age == 77
    back.update(refs[1], age=78)
    back.save()  # writes over the torn bytes
    assert Cortex.open(path).recall(refs[1]).age == 78


def test_compact_rewrites_without_dead_rows(tmp_path):
    path = str(tmp_path / "pets.engram")
    brain = Cortex.open(path)
    refs = fill(brain, 400)
    for r in refs[:300]:
        brain.forget(r)
    brain.save()
    big = os.path.getsize(path)
    brain.save(compact=True)
    assert os.path.getsize(path) < big
    back = Cortex.open(path)
    (store,) = back._stores.values()
    assert len(store.eids) == 100
    assert back.recall(refs[350]).name == "p350"
    assert back.find(Pet, age=gt(10)) == brain.find(Pet, age=gt(10))


def test_branches_and_pickles_of_opened_stores(tmp_path):
    import pickle
    path = str(tmp_path / "pets.engram")
    brain = Cortex(clock=tick())
    refs = fill(brain, 30)
    brain.save(path)
    back = Cortex.open(path)
    b = back.fork()
    b.update(refs[0], age=40)
    back.merge(b)
    assert back.recall(refs[0]).age == 40
    assert pickle.loads(pickle.dumps(back)).recall(refs[2]).name == "p2"


def test_a_file_saved_with_other_bitmaps_rebuilds_its_index(tmp_path, monkeypatch):
    path = str(tmp_path / "pets.engram")
    brain = Cortex()
    fill(brain, 90)
    brain.save(path)
    real = _bits.BACKEND
    monkeypatch.setattr(_bits, "BACKEND", "something-else")
    back = Cortex.open(path)
    monkeypatch.setattr(_bits, "BACKEND", real)
    assert back.count(Pet, breed="pug") == 30


def test_not_an_engram_file(tmp_path):
    p = tmp_path / "x.engram"
    p.write_bytes(b"hello world, not engram")
    with pytest.raises(ValueError):
        Cortex.open(str(p))
