"""The recall cache, the quick rebuild plans and range orders kept up to date
after changes."""
import os
import pickle
import random
from dataclasses import dataclass, field
from typing import NamedTuple

import pytest

from engram import Cortex, Forgotten, between, ge, gt, le, lt
from engram._store import Store


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass
class Box:
    label: str
    size: int


@dataclass(frozen=True)
class Crate:
    name: str
    box: Box


class Pair(NamedTuple):
    a: str
    b: float


BUILT = []


@dataclass(frozen=True)
class Counted:
    n: int

    def __post_init__(self):
        BUILT.append(self.n)


def test_frozen_objects_come_from_the_cache():
    cx = Cortex()
    p = cx.encode(Point(1, 2))
    first = cx.recall(p)
    assert cx.recall(p) is first
    assert cx.recall(cx.encode(Pair("x", 1.5))) == Pair("x", 1.5)


def test_mutable_objects_are_new_each_time_unless_shared():
    cx = Cortex()
    b = cx.encode(Box("a", 1))
    one, two = cx.recall(b), cx.recall(b)
    assert one == two and one is not two
    one.size = 99  # changing what we got changes nothing stored
    assert cx.recall(b).size == 1
    s = cx.recall(b, shared=True)
    assert cx.recall(b, shared=True) is s
    assert cx.recall(b) is not s  # a plain recall still gets its own copy


def test_update_and_forget_clear_the_entry():
    cx = Cortex()
    p = cx.encode(Point(1, 2))
    cx.recall(p)
    cx.update(p, x=5)
    assert cx.recall(p) == Point(5, 2)
    cx.forget(p)
    with pytest.raises(Forgotten):
        cx.recall(p)


def test_a_change_to_a_part_reaches_a_shared_whole():
    cx = Cortex()
    c = cx.encode(Crate("c", Box("b", 1)))
    before = cx.recall(c, shared=True)
    assert cx.recall(c, shared=True) is before
    child = cx.engram(c).values[1]
    cx.update(child, size=7)
    after = cx.recall(c, shared=True)
    assert after.box.size == 7 and before.box.size == 1


def test_time_travel_does_not_use_the_cache():
    cx = Cortex()
    p = cx.encode(Point(1, 2))
    cx.update(p, x=3)
    now = cx.recall(p)
    assert cx.recall(p, as_of=1) == Point(1, 2)
    assert cx.recall(p) is now


def test_fork_and_merge_keep_their_own_caches():
    cx = Cortex()
    p = cx.encode(Point(1, 2))
    cx.recall(p)
    branch = cx.fork()
    branch.update(p, y=9)
    assert cx.recall(p) == Point(1, 2)
    assert branch.recall(p) == Point(1, 9)
    cx.update(p, x=4)
    assert branch.recall(p) == Point(1, 9)
    cx.merge(branch)
    assert cx.recall(p) == Point(4, 9)


def test_reopen_and_pickle_start_with_no_cache(tmp_path):
    cx = Cortex()
    p = cx.encode(Point(1, 2))
    cx.recall(p)
    path = os.path.join(tmp_path, "c.engram")
    cx.save(path)
    back = Cortex.open(path)
    assert back._cache == {} and back.recall(p) == Point(1, 2)
    again = pickle.loads(pickle.dumps(cx))
    assert again._cache == {} and again.recall(p) == Point(1, 2)
    assert "_cache" not in cx.__getstate__()


def test_cache_size_is_a_limit():
    cx = Cortex(cache=2)
    refs = [cx.encode(Point(i, i)) for i in range(5)]
    for r in refs:
        cx.recall(r)
    assert len(cx._cache) == 2
    assert set(cx._cache) == {refs[3].id, refs[4].id}
    none = Cortex(cache=0)
    r = none.encode(Point(1, 1))
    assert none.recall(r) is not none.recall(r)


def test_switching_rebuild_mode_drops_the_cache():
    cx = Cortex()
    r = cx.encode(Counted(1))
    BUILT.clear()
    cx.recall(r)
    cx.recall(r)
    assert BUILT == [1]
    cx.rebuild = "restore"
    cx.recall(r)
    assert BUILT == [1]  # restore skips the constructor
    cx.rebuild = "construct"
    cx.recall(r)
    assert BUILT == [1, 1]


def test_quick_rebuild_matches_the_general_one(monkeypatch):
    """Every built-in kind rebuilds the same way with and without plans."""
    from datetime import date
    from decimal import Decimal

    @dataclass
    class Extra:
        a: int
        b: str = "x"
        c: list = field(default_factory=list)
        hidden: int = field(default=0, init=False)

    class Plain:
        def __init__(self, a, b=2):
            self.a, self.b = a, b

        def __eq__(self, other):
            return vars(self) == vars(other)

    e = Extra(1, "y", [1, 2])
    e.hidden = 5
    objs = [Point(1, 2), Box("b", 3), Pair("p", 2.5), {"k": 1, 2: "two"}, [1, "a", 2.0],
            (1, 2), frozenset({1, 2}), {3, 4}, e, Plain(1, 3),
            {"when": date(2026, 1, 2), "cost": Decimal("1.50")}, Crate("c", Box("b", 1))]
    cx = Cortex()
    refs = [cx.encode(o) for o in objs]
    quick = [cx.recall(r) for r in refs]
    import engram.cortex as C
    monkeypatch.setattr(C, "_maker", lambda *a: None)
    slow = Cortex()
    sref = [slow.encode(o) for o in objs]
    assert all(slow._rplans.get(pid) is None or slow._rplans[pid][0] is None
               for pid in slow._pathways)
    for o, got, r in zip(objs, quick, sref):
        assert got == o and type(got) is type(o)
        assert slow.recall(r) == got and type(slow.recall(r)) is type(got)


def test_a_failed_encode_leaves_no_stale_plan():
    cx = Cortex()

    @dataclass
    class Holder:
        x: int
        f: object

    with pytest.raises(Exception):
        cx.encode(Holder(1, lambda: 0))
    r = cx.encode(Point(3, 4))
    assert cx.recall(r) == Point(3, 4)


# ------------------------------------------------------------ range orders
@pytest.mark.parametrize("postings", [True, False])
@pytest.mark.parametrize("kind", ["int", "float", "str"])
def test_range_after_changes_matches_a_scan(postings, kind):
    rng = random.Random(hash((postings, kind)) & 0xFFFF)

    def val():
        n = rng.randint(0, 60)
        return n if kind == "int" else (n / 4 if kind == "float" else f"v{n:03}")

    st = Store(1, postings)
    rows = {}
    for i in range(1, 300):
        rows[st.add(i, (val(),))] = None
    bounds = [None] + [val() for _ in range(6)]
    for step in range(400):
        op = rng.random()
        live = [r for r, e in enumerate(st.eids) if e]
        if op < 0.5 and live:
            st.set(rng.choice(live), 0, val())
        elif op < 0.7:
            st.add(1000 + step, (val(),))
        elif live:
            st.kill(rng.choice(live))
        if step % 7 == 0:
            lo, hi = rng.choice(bounds), rng.choice(bounds)
            li, hinc = rng.random() < .5, rng.random() < .5
            col = st.cols[0]
            want = sorted(r for r, e in enumerate(st.eids) if e and _inside(
                col.values[col.codes[r]], lo, hi, li, hinc))
            assert sorted(st.range(0, lo, hi, li, hinc)) == want
            assert st.range_count(0, lo, hi, li, hinc) == len(want)
    st.sorted(0)  # an exact order after all that


def _inside(v, lo, hi, lo_inc, hi_inc):
    if lo is not None and (v < lo if lo_inc else v <= lo):
        return False
    return not (hi is not None and (v > hi if hi_inc else v >= hi))


def test_first_range_after_an_update_keeps_the_order():
    cx = Cortex()
    refs = [cx.encode(Box(f"b{i}", i)) for i in range(200)]
    assert len(cx.find(Box, size__gt=150)) == 49
    st = cx._stores[cx._pid[refs[0].id]]
    built = st.cols[1].order
    cx.update(refs[5], size=1000)
    cx.forget(refs[199])
    new = cx.encode(Box("n", 500))
    assert st.cols[1].order is built  # patched, not rebuilt
    got = cx.find(Box, size__gt=150)
    assert refs[5] in got and new in got and refs[199] not in got and len(got) == 50
    assert cx.count(Box, size=between(10, 20)) == 11
    assert cx.find(Box, size=lt(2)) == [refs[0], refs[1]]
    assert cx.count(Box, size=ge(1000)) == 1 and cx.count(Box, size=le(-1)) == 0
    assert cx.count(Box, size=gt(999)) == 1
