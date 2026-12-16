"""Time travel: updates keep only what changed, and any version comes back."""
import datetime
import pickle

import pytest

from engram import CannotRecall, Cortex, EngramRef, MemoryInUse
from models import Address, Dog, Node, Person


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def brain(clock):
    return Cortex(clock=clock)


def test_update_keeps_the_id_and_recalls_the_new_version(brain, clock):
    rex = brain.encode(Dog("Rex", "brown"))
    clock.t = 200.0
    assert brain.update(rex, color="black") == rex
    assert brain.recall(rex) == Dog("Rex", "black")
    assert len(brain) == 1


def test_any_version_comes_back_by_number_or_time(brain, clock):
    rex = brain.encode(Dog("Rex", "brown"))
    clock.t = 200.0
    brain.update(rex, color="black")
    clock.t = 300.0
    brain.update(rex, name="Max", sound="woof")
    assert brain.recall(rex, as_of=1) == Dog("Rex", "brown")
    assert brain.recall(rex, as_of=2) == Dog("Rex", "black")
    assert brain.recall(rex, as_of=-1) == Dog("Rex", "black")
    assert brain.recall(rex, as_of=3) == Dog("Max", "black", "woof")
    assert brain.recall(rex, as_of=150.0) == Dog("Rex", "brown")
    assert brain.recall(rex, as_of=250.0) == Dog("Rex", "black")
    assert brain.recall(rex, as_of=1e9) == Dog("Max", "black", "woof")
    when = datetime.datetime.fromtimestamp(250.0)
    assert brain.recall(rex, as_of=when) == Dog("Rex", "black")
    with pytest.raises(CannotRecall):
        brain.recall(rex, as_of=50.0)  # before it was first recorded
    with pytest.raises(ValueError):
        brain.recall(rex, as_of=4)


def test_only_changed_fields_are_kept(brain, clock):
    rex = brain.encode(Dog("Rex", "brown"))
    brain.update(rex, color="black")
    assert brain._history[rex.id] == (100.0, 1, "brown")  # time, position, old value
    brain.update(rex, name="Max", sound="woof")
    assert brain._history[rex.id][1] == (100.0, (0, 2), ("Rex", "bark"))


def test_an_update_that_changes_nothing_adds_no_version(brain):
    rex = brain.encode(Dog("Rex", "brown"))
    brain.update(rex, color="brown")
    brain.update(rex, Dog("Rex", "brown"))
    assert len(brain.history(rex)) == 1
    assert brain.stats()["updates"] == 0


def test_history_lists_each_version_and_what_it_changed(brain, clock):
    rex = brain.encode(Dog("Rex", "brown"))
    clock.t = 200.0
    brain.update(rex, color="black")
    clock.t = 300.0
    brain.update(rex, name="Max")
    v1, v2, v3 = brain.history(rex)
    assert (v1.number, v1.at, v1.before) == (1, 100.0, {})
    assert v1.changed == {"name": "Rex", "color": "brown", "sound": "bark"}
    assert (v2.at, v2.changed, v2.before) == (200.0, {"color": "black"}, {"color": "brown"})
    assert (v3.changed, v3.before) == ({"name": "Max"}, {"name": "Rex"})
    assert brain.engram(rex).versions == 3


def test_update_with_a_whole_object(brain, clock):
    ada = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    clock.t = 200.0
    brain.update(ada, Person("Ada", 37, Address("1 Main St", "Springfield")))
    v2 = brain.history(ada)[1]
    assert v2.changed == {"age": 37}  # the unchanged address is the same record
    with pytest.raises(ValueError):
        brain.update(ada, Dog("Rex", "brown"))
    with pytest.raises(TypeError):
        brain.update(ada)


def test_changing_a_type_moves_the_record_to_a_new_shape(brain, clock):
    ada = brain.encode(Person("Ada", 36))
    clock.t = 200.0
    brain.update(ada, home=Address("1 Main St", "Springfield"))
    assert brain.recall(ada).home == Address("1 Main St", "Springfield")
    assert brain.recall(ada, as_of=1) == Person("Ada", 36)
    assert brain.pathway_of(ada).types[2] == "ref"
    assert brain.history(ada)[1].changed == {"home": brain.complete(city="Springfield")[0].ref}


def test_nested_parts_come_back_as_they_were(brain, clock):
    ada = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    clock.t = 200.0
    brain.update(ada, home=Address("9 Elm St", "Shelbyville"))
    assert brain.recall(ada, as_of=1).home == Address("1 Main St", "Springfield")
    assert brain.recall(ada).home.city == "Shelbyville"
    # A part that was itself updated comes back as it was at that time.
    home = brain.complete(city="Shelbyville")[0].ref
    clock.t = 300.0
    brain.update(home, street="10 Elm St")
    assert brain.recall(ada, as_of=250.0).home.street == "9 Elm St"
    assert brain.recall(ada).home.street == "10 Elm St"


def test_cues_match_the_current_version_only(brain, clock):
    rex = brain.encode(Dog("Rex", "brown"))
    brain.update(rex, color="black")
    assert brain.complete(color="brown") == []
    assert brain.complete(color="black")[0].ref == rex


def test_history_protects_old_parts_and_forget_takes_it_all(brain, clock):
    ada = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    old_home = brain.complete(city="Springfield")[0].ref
    brain.update(ada, home=Address("9 Elm St", "Shelbyville"))
    with pytest.raises(MemoryInUse):  # version 1 still needs it
        brain.forget(old_home)
    removed = brain.forget(ada)  # its history goes too, so the old home is free
    assert ada in removed and old_home in removed
    assert len(brain) == 0


def test_record_and_replay_as_of(brain, clock):
    rex = brain.encode(Dog("Rex", "brown"))
    clock.t = 200.0
    brain.update(rex, color="black")
    assert brain.record(rex)["values"] == ["Rex", "black", "bark"]
    assert brain.record(rex)["version"] == 2
    assert brain.record(rex, as_of=1)["values"] == ["Rex", "brown", "bark"]
    assert [f.value for f in brain.replay(rex, as_of=1)][1:] == ["Rex", "brown", "bark"]


def test_lists_change_as_a_whole(brain, clock):
    ref = brain.encode([1, 2, 3])
    with pytest.raises(TypeError):
        brain.update(ref, x=1)
    brain.update(ref, [1, 2, 3, 4])
    assert brain.recall(ref) == [1, 2, 3, 4]
    assert brain.recall(ref, as_of=1) == [1, 2, 3]


def test_cycles_survive_updates(brain, clock):
    a = Node("a")
    a.next = a
    ref = brain.encode(a)
    b = Node("b")
    b.next = b
    brain.update(ref, b)
    now = brain.recall(ref)
    assert now.label == "b" and now.next is now
    then = brain.recall(ref, as_of=1)
    assert then.label == "a" and then.next is then


def test_failed_update_leaves_no_trace(brain):
    ada = brain.encode(Person("Ada", 36))
    before = brain.stats()
    with pytest.raises(Exception):
        brain.update(ada, home={"ok": Address("x", "y"), "bad": print})
    assert brain.stats() == before
    assert brain.recall(ada) == Person("Ada", 36)


def test_history_survives_pickling(brain, clock):
    rex = brain.encode(Dog("Rex", "brown"))
    clock.t = 200.0
    brain.update(rex, color="black")
    copy = pickle.loads(pickle.dumps(brain))
    assert copy.recall(rex, as_of=1) == Dog("Rex", "brown")
    assert copy.recall(rex) == Dog("Rex", "black")
    assert [v.changed for v in copy.history(rex)] == [v.changed for v in brain.history(rex)]


def test_an_update_counts_as_an_experience(brain, clock):
    rex = brain.encode(Dog("Rex", "brown"))
    brain.update(rex, color="black")
    assert brain.strength(rex) == pytest.approx(1.5)
    other = brain.encode(Dog("Bo", "grey"))
    with brain.episode():
        brain.update(rex, color="grey")
        brain.recall(other)
    assert brain.associations(rex)[0].ref == other


def test_new_encoding_of_the_updated_values_merges_into_it(brain):
    rex = brain.encode(Dog("Rex", "brown"))
    brain.update(rex, color="black")
    assert brain.encode(Dog("Rex", "black")) == rex
    assert isinstance(brain.encode(Dog("Rex", "brown")), EngramRef)
    assert len(brain) == 2
