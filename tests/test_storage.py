"""Compact storage: records are packed field by field, not kept as objects."""
import pickle
from array import array

import pytest

from engram import Cortex
from models import Dog, Person


def kennel(brain, n=200):
    colors = ["brown", "white", "black"]
    return [brain.encode(Dog(f"dog{i}", colors[i % 3], "bark")) for i in range(n)]


def test_each_field_is_a_packed_array_of_codes():
    brain = Cortex()
    kennel(brain)
    (store,) = brain._stores.values()
    names, colors, sounds = store.cols
    assert all(isinstance(c.codes, array) for c in store.cols)
    assert len(colors.codes) == 200
    assert colors.values == ["brown", "white", "black"]  # each value kept once
    assert sounds.values == ["bark"]


def test_no_python_object_per_record():
    brain = Cortex()
    kennel(brain)
    assert not hasattr(brain, "_engrams")
    assert isinstance(brain._flags, array) and isinstance(brain._str, array)


def test_index_on_and_off_find_the_same_records():
    on, off = Cortex(), Cortex(index=False)
    for brain in (on, off):
        kennel(brain, 60)
        brain.forget(brain.complete(name="dog3")[0].ref)
    for cue in ({"color": "white"}, {"name": "dog7"}, {"name": "dog3"}):
        assert [r.ref for r in on.complete(cue, top=None)] == \
               [r.ref for r in off.complete(cue, top=None)]
    assert off._stores[1].cols[0].first is None  # no row lists without the index


def test_repeats_merge_with_and_without_the_index():
    for index in (True, False):
        brain = Cortex(index=index)
        a = brain.encode(Dog("Rex", "brown"))
        brain.encode(Dog("Bo", "brown"))
        assert brain.encode(Dog("Rex", "brown")) == a
        assert len(brain) == 2


def test_forgotten_rows_are_reused_by_nothing_and_packed_on_pickle():
    brain = Cortex()
    refs = kennel(brain, 30)
    for ref in refs[:10]:
        brain.forget(ref)
    (store,) = brain._stores.values()
    assert len(store.eids) == 30 and store.live == 20
    copy = pickle.loads(pickle.dumps(brain))
    (packed,) = copy._stores.values()
    assert len(packed.eids) == 20 and len(packed.cols[0].values) == 20
    assert [copy.recall(r) for r in refs[10:]] == [brain.recall(r) for r in refs[10:]]
    assert copy.complete(color="white", top=None)[0].ref in refs


def test_numbers_and_negative_zero_keep_their_exact_value():
    brain = Cortex()
    a = brain.encode({"x": 0.0})
    b = brain.encode({"x": -0.0})
    assert a != b
    assert str(brain.recall(b)["x"]) == "-0.0"
    big = brain.encode({"n": 2**70, "f": 1.5, "flag": True, "none": None})
    assert brain.recall(big) == {"n": 2**70, "f": 1.5, "flag": True, "none": None}


def test_engram_is_a_snapshot():
    brain = Cortex()
    rex = brain.encode(Dog("Rex", "brown"))
    snap = brain.engram(rex)
    snap.strength = 99
    assert brain.strength(rex) == pytest.approx(1.0)


def test_nested_records_pack_into_their_own_shapes():
    brain = Cortex()
    from models import Address
    brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    brain.encode(Person("Bob", 40, Address("2 Oak St", "Springfield")))
    kinds = {p.kind.rpartition(":")[2]: brain._stores[p.id].live for p in brain.pathways()}
    assert kinds["Person"] == 2 and kinds["Address"] == 2
