"""Branches: fork a store, change it, compare it and merge it back."""
import pytest

from engram import Cortex, EngramRef, MergeConflict
from models import Address, Dog, Person, Pet


def tick():
    t = [1000.0]

    def clock():
        t[0] += 1.0
        return t[0]
    return clock


def setup():
    brain = Cortex(clock=tick())
    rex = brain.encode(Pet("Rex", "pitbull", 4))
    max_ = brain.encode(Pet("Max", "beagle", 2))
    ziggy = brain.encode(Pet("Ziggy", "pug", 8))
    return brain, rex, max_, ziggy


def test_a_branch_is_independent():
    brain, rex, *_ = setup()
    b = brain.fork()
    b.update(rex, age=5)
    assert brain.recall(rex).age == 4
    assert b.recall(rex).age == 5
    assert not brain.diff(b) is None


def test_diff_lists_added_removed_and_changed_fields():
    brain, rex, max_, ziggy = setup()
    b = brain.fork()
    b.update(rex, age=5, breed="mix")
    b.forget(ziggy)
    luna = b.encode(Pet("Luna", "husky", 1))
    d = b.diff()
    assert d.added == [luna]
    assert d.removed == [ziggy]
    assert d.changed == {rex: {"age": (4, 5), "breed": ("pitbull", "mix")}}
    assert brain.diff(b) == d
    assert not brain.fork().diff()


def test_an_update_undone_on_the_branch_is_no_change():
    brain, rex, *_ = setup()
    b = brain.fork()
    b.update(rex, age=9)
    b.update(rex, age=4)
    assert not b.diff()


def test_merge_brings_changes_back_and_renumbers_new_records():
    brain, rex, max_, ziggy = setup()
    b = brain.fork()
    b.update(rex, age=5)
    b.forget(ziggy)
    luna_b = b.encode(Pet("Luna", "husky", 1))
    mine = brain.encode(Pet("Mine", "pug", 3))  # takes the same next id here
    assert mine.id == luna_b.id
    result = brain.merge(b)
    (luna,) = result.added
    assert luna != mine
    assert brain.recall(luna).name == "Luna"
    assert brain.recall(mine).name == "Mine"
    assert brain.recall(rex).age == 5
    assert ziggy not in brain
    assert result.removed == [ziggy]
    assert result.changed == {rex: {"age": (4, 5)}}
    assert len(brain.history(rex)) == 2  # the merge is one new version
    with pytest.raises(ValueError):
        brain.merge(b)


def test_different_fields_merge_and_the_same_field_conflicts():
    brain, rex, max_, _ = setup()
    b = brain.fork()
    b.update(rex, age=5)
    brain.update(rex, breed="mix")
    brain.merge(b)
    assert brain.recall(rex) == Pet("Rex", "mix", 5)

    b = brain.fork()
    b.update(max_, age=7)
    brain.update(max_, age=3)
    with pytest.raises(MergeConflict) as err:
        brain.merge(b)
    assert err.value.conflicts == [(max_, "age", 3, 7)]
    assert brain.recall(max_).age == 3  # nothing changed
    brain.merge(b, prefer="theirs")
    assert brain.recall(max_).age == 7


def test_prefer_ours_keeps_this_side():
    brain, rex, *_ = setup()
    b = brain.fork()
    b.update(rex, age=11)
    brain.update(rex, age=12)
    brain.merge(b, prefer="ours")
    assert brain.recall(rex).age == 12


def test_changed_here_but_forgotten_there_is_a_conflict():
    brain, rex, *_ = setup()
    b = brain.fork()
    b.forget(rex)
    brain.update(rex, age=6)
    with pytest.raises(MergeConflict):
        brain.merge(b)
    brain.merge(b, prefer="ours")
    assert brain.recall(rex).age == 6


def test_nested_records_added_on_the_branch_are_linked_up():
    brain = Cortex(clock=tick())
    ada = brain.encode(Person("Ada", 36, Address("1 Elm", "Leeds")))
    b = brain.fork()
    b.update(ada, home=Address("9 Oak", "York"))
    rex = b.encode(Pet("Rex", "pitbull", 4, owner=Person("Bob", 50)))
    out = brain.merge(b)
    assert brain.recall(ada).home == Address("9 Oak", "York")
    assert brain.recall(ada, as_of=1).home == Address("1 Elm", "Leeds")
    new_rex = [r for r in out.added if brain.pathway_of(r).kind.endswith(":Pet")]
    assert brain.recall(new_rex[0]).owner == Person("Bob", 50)


def test_merge_refuses_links_to_memories_forgotten_here():
    brain = Cortex(clock=tick())
    ada = brain.encode(Person("Ada", 36))
    b = brain.fork()
    rex = b.encode(Pet("Rex", "pitbull", 4, owner=Person("Ada", 36)))  # the same Ada record
    assert b.engram(rex).values[-1] == ada.id
    brain.forget(ada)
    with pytest.raises(MergeConflict):
        brain.merge(b)


def test_only_the_parent_can_merge():
    brain, *_ = setup()
    other = Cortex()
    with pytest.raises(ValueError):
        other.merge(brain.fork())
    with pytest.raises(ValueError):
        brain.diff()
