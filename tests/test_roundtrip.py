import datetime
from decimal import Decimal
from uuid import UUID

import pytest

from engram import KIND, CannotSense, Cortex, EngramRef
from models import (
    Address, Color, Dog, Node, Pair, Person, Plain, PlainSlots, Point,
    Secretive, Slotted, Validated,
)


@pytest.fixture
def brain():
    return Cortex()


@pytest.mark.parametrize("obj", [
    Dog("Rex", "brown"),
    Point(1, 2),
    Slotted(3, "x"),
    {"a": 1, "b": [1, 2, {"c": None}]},
    [1, "two", 3.0, (4, 5)],
    (1, (2, (3,))),
    {1, 2, 3},
    frozenset({"a", "b"}),
    Pair(1, "x"),
    Person("Ada", 36, Address("1 Main St", "Springfield"), [Dog("Rex", "brown")]),
    {"when": datetime.date(2026, 12, 13), "price": Decimal("9.99"),
     "id": UUID(int=7), "color": Color.RED, "n": True, "z": 1j, "raw": b"\x00"},
])
def test_roundtrip(brain, obj):
    ref = brain.encode(obj)
    again = brain.recall(ref)
    assert again == obj
    assert type(again) is type(obj)


def test_recall_is_a_new_object_not_the_original(brain):
    dog = Dog("Rex", "brown")
    ref = brain.encode(dog)
    again = brain.recall(ref)
    assert again is not dog
    again.name = "Max"  # changing the recollection does not change the memory
    assert brain.recall(ref).name == "Rex"


def test_plain_objects_and_slots(brain):
    p = Plain("notes", ["a", "b"])
    p.seen = 3
    q = brain.recall(brain.encode(p))
    assert (q.title, q.tags, q.seen) == ("notes", ["a", "b"], 3)
    s = brain.recall(brain.encode(PlainSlots(1, 2)))
    assert (s.left, s.right) == (1, 2)


def test_recall_calls_the_constructor(brain):
    v = Validated(5)
    assert v.calls == 1
    # the recorded calls=1 goes back into the constructor, then __post_init__ runs
    assert brain.recall(brain.encode(v)).calls == 2


def test_restore_mode_skips_the_constructor():
    brain = Cortex(rebuild="restore")
    assert brain.recall(brain.encode(Validated(5))).calls == 1


class NeedsExtra:
    def __init__(self, a, extra_required):
        self.a = a


def test_falls_back_to_restore_when_constructor_cannot_take_the_fields(brain):
    obj = NeedsExtra.__new__(NeedsExtra)
    obj.a = 1
    back = brain.recall(brain.encode(obj))
    assert back.a == 1 and type(back) is NeedsExtra


def test_record_keeps_simple_values_as_themselves(brain):
    import datetime
    ref = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    rec = brain.record(ref)
    assert rec["class"] == "models:Person"
    assert rec["fields"] == ["name", "age", "home", "pets"]
    assert rec["types"] == ["str", "int", "ref", "ref"]
    assert rec["values"][:2] == ["Ada", 36]
    assert isinstance(rec["values"][2], int)  # the id of the Address record
    when = brain.record(brain.encode({"d": datetime.date(2026, 12, 13), "ok": True, "x": 1.5}))
    assert when["values"] == ["2026-12-13", True, 1.5]
    assert when["types"] == ["date", "bool", "float"]


def test_only_what_the_object_exposes_is_remembered(brain):
    ref = brain.encode(Secretive("hello", "password"))
    fields = [f.field for f in brain.replay(ref)]
    assert fields == [KIND, "public"]
    back = brain.recall(ref)
    assert back.public == "hello" and back.secret == "<not remembered>"


def test_replay_fires_kind_first_then_fields_in_order(brain):
    ref = brain.encode(Dog("Rex", "brown", "woof"))
    firings = [(f.field, f.value) for f in brain.replay(ref)]
    assert firings == [
        (KIND, "models:Dog"), ("name", "Rex"), ("color", "brown"), ("sound", "woof"),
    ]


def test_nested_objects_become_their_own_engrams(brain):
    ref = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    home = dict((f.field, f.value) for f in brain.replay(ref))["home"]
    assert isinstance(home, EngramRef)
    assert brain.recall(home) == Address("1 Main St", "Springfield")
    assert brain.contexts(home) == [ref]


def test_order_is_part_of_the_memory(brain):
    a = brain.encode({"x": 1, "y": 2})
    b = brain.encode({"y": 2, "x": 1})
    assert a != b
    assert list(brain.recall(b)) == ["y", "x"]


def test_values_are_typed(brain):
    a = brain.recall(brain.encode({"v": True}))
    b = brain.recall(brain.encode({"v": 1}))
    c = brain.recall(brain.encode({"v": 1.0}))
    assert type(a["v"]) is bool and type(b["v"]) is int and type(c["v"]) is float


def test_cycles(brain):
    a, b = Node("a"), Node("b")
    a.next, b.next = b, a
    back = brain.recall(brain.encode(a))
    assert back.label == "a" and back.next.label == "b"
    assert back.next.next is back

    loop = [1]
    loop.append(loop)
    again = brain.recall(brain.encode(loop))
    assert again[1] is again


def test_equal_parts_do_not_come_back_as_one_shared_object(brain):
    pts = [Point(0, 0), Point(0, 0)]
    pts_back = brain.recall(brain.encode(pts))
    assert pts_back == pts
    people = [Person("A", 1), Person("A", 1)]
    back = brain.recall(brain.encode(people))
    back[0].age = 99
    assert back[1].age == 1


def test_cannot_sense(brain):
    with pytest.raises(CannotSense):
        brain.encode("just a string")
    with pytest.raises(CannotSense):
        brain.encode({"f": lambda: 1})
    with pytest.raises(CannotSense):
        brain.encode({("tuple", "key"): 1})


def test_failed_encode_leaves_no_trace(brain):
    brain.encode(Dog("Rex", "brown"))
    before = brain.stats()
    with pytest.raises(CannotSense):
        brain.encode({"ok": Address("x", "y"), "bad": print})
    assert brain.stats() == before


def test_pickle_roundtrip(brain):
    import pickle

    ref = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    copy = pickle.loads(pickle.dumps(brain))
    assert copy.recall(ref) == brain.recall(ref)
    assert copy.complete(name="Ada")[0].ref == ref
