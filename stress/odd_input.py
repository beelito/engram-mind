"""Odd input: does every value come back the same, before and after a save?
Run: python stress/odd_input.py   Prints one line per case: ok, or what went wrong."""
import datetime as dt
import enum
import math
import os
import sys
import tempfile
import traceback
from collections import namedtuple
from dataclasses import dataclass, field, make_dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import PurePosixPath
from typing import Any, NamedTuple
from uuid import UUID

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from engram import Cortex  # noqa: E402


@dataclass
class Box:
    value: Any
    label: str = ""


@dataclass
class Node:
    name: str
    next: Any = None


@dataclass(frozen=True)
class Frozen:
    a: Any
    b: Any = None


@dataclass
class KwOnly:
    a: int
    _: dict = field(default_factory=dict)


class Shade(enum.Enum):
    DARK = 1
    LIGHT = 2


class Flag(enum.IntFlag):
    A = 1
    B = 2


class Pair(NamedTuple):
    left: Any
    right: Any


Old = namedtuple("Old", "x y")


class NoInit:
    __slots__ = ()


class Strange:
    """Its constructor arguments are not its attributes."""

    def __init__(self, total):
        self.parts = [total // 2, total - total // 2]


Wide = make_dataclass("Wide", [(f"f{i}", int) for i in range(500)])
Wide.__module__ = __name__
globals()["Wide"] = Wide


def same(a, b, seen=None):
    """Equal, treating nan as equal to nan and -0.0 as distinct from 0.0."""
    seen = seen if seen is not None else set()
    if id(a) in seen:
        return True
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a):
            return math.isnan(b)
        return a == b and math.copysign(1, a) == math.copysign(1, b)
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        seen.add(id(a))
        return len(a) == len(b) and all(same(x, y, seen) for x, y in zip(a, b))
    if isinstance(a, dict):
        seen.add(id(a))
        return a.keys() == b.keys() and all(same(a[k], b[k], seen) for k in a)
    if isinstance(a, (set, frozenset)):
        return a == b
    if hasattr(a, "__dataclass_fields__"):
        seen.add(id(a))
        return all(same(getattr(a, f), getattr(b, f), seen) for f in a.__dataclass_fields__)
    return a == b


def cases():
    loop = Node("a")
    loop.next = loop
    two = Node("x", Node("y"))
    two.next.next = two
    lst = []
    lst.append(lst)
    deep = None
    for i in range(3000):
        deep = Node(f"n{i}", deep)
    return {
        "empty string": Box(""),
        "emoji and accents": Box("🧵 Café naïve 漢字 עברית ‍́"),
        "nul and control chars": Box("a\x00b\x01\n\t\r"),
        "lone surrogate": Box("\ud800"),
        "huge string 20 MB": Box("x" * 20_000_000),
        "None": Box(None),
        "True vs 1": Box(True),
        "1 vs True": Box(1),
        "0.0": Box(0.0),
        "-0.0": Box(-0.0),
        "nan": Box(float("nan")),
        "inf": Box(float("inf")),
        "huge int 2**200": Box(2 ** 200),
        "negative huge int": Box(-(2 ** 70)),
        "complex": Box(3 + 4j),
        "bytes with zeros": Box(b"\x00\xff" * 10),
        "Decimal": Box(Decimal("1.10")),
        "Decimal nan": Box(Decimal("NaN")),
        "Fraction": Box(Fraction(1, 3)),
        "UUID": Box(UUID(int=7)),
        "aware datetime": Box(dt.datetime(2026, 12, 13, 8, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5)))),
        "date": Box(dt.date(1, 1, 1)),
        "timedelta negative": Box(dt.timedelta(days=-3, microseconds=5)),
        "enum": Box(Shade.DARK),
        "int flag combo": Box(Flag.A | Flag.B),
        "path": Box(PurePosixPath("/a/b c")),
        "list": Box([1, "two", None, 3.5]),
        "empty list": Box([]),
        "tuple": Box((1, (2, 3))),
        "dict with str keys": Box({"a": 1, "b": [2]}),
        "dict with int keys": Box({1: "one", 2: "two"}),
        "dict with tuple keys": Box({(1, 2): "pair"}),
        "dict with None key": Box({None: 1}),
        "set": Box({1, 2, 3}),
        "frozenset": Box(frozenset({"a"})),
        "set of tuples": Box({(1, 2), (3, 4)}),
        "list of 100k ints": Box(list(range(100_000))),
        "self loop": loop,
        "two-node cycle": two,
        "list containing itself": Box(lst),
        "deep chain 3000": deep,
        "frozen with list": Frozen([1, 2], {"k": (1,)}),
        "namedtuple": Box(Pair(1, [2])),
        "old namedtuple": Box(Old(1, 2)),
        "kw dict field": KwOnly(1, {"x": 1}),
        "wide 500 fields": Wide(*range(500)),
        "plain dict object": {"name": "Rex", "tags": ["a"]},
        "dict with object values": {"box": Box(1)},
        "no-init object": NoInit(),
        "constructor args not attributes": Strange(10),
        "a bare str (should be refused)": "just a string",
        "a function (should be refused)": len,
    }


def check(name, obj, path):
    brain = Cortex(rebuild="construct")
    try:
        ref = brain.encode(obj)
    except Exception as e:
        return f"encode raised {type(e).__name__}: {str(e)[:120]}"
    try:
        back = brain.recall(ref, reinforce=False)
    except Exception as e:
        return f"recall raised {type(e).__name__}: {str(e)[:120]}"
    if not same(obj, back):
        return f"recall changed it: {str(back)[:120]}"
    try:
        brain.save(path)
        brain.close()
        b2 = Cortex.open(path)
        again = b2.recall(ref, reinforce=False)
        b2.close()
    except Exception as e:
        return f"save/open raised {type(e).__name__}: {str(e)[:160]}"
    finally:
        if os.path.exists(path):
            os.remove(path)
    if not same(obj, again):
        return f"after save/open it changed: {str(again)[:120]}"
    return "ok"


def find_checks():
    out = {}
    brain = Cortex()
    a = brain.encode(Box(True))
    b = brain.encode(Box(1))
    c = brain.encode(Box(1.0))
    d = brain.encode(Box(None))
    e = brain.encode(Box(float("nan")))
    got = {k: [r.id for r in brain.find(Box, value=v)] for k, v in
           [("True", True), ("1", 1), ("1.0", 1.0), ("None", None), ("nan", float("nan"))]}
    out["find value=True only finds True"] = "ok" if got["True"] == [a.id] else f"got {got['True']}"
    out["find value=1 does not find True"] = "ok" if a.id not in got["1"] else f"got {got['1']}"
    out["find value=None"] = "ok" if got["None"] == [d.id] else f"got {got['None']}"
    out["find value=nan"] = "ok" if got["nan"] == [e.id] else f"got {got['nan']} (nan != nan)"
    try:
        r = brain.find(Box, value__gt=0)
        out["range over mixed bool/int/float/None"] = f"ok ({len(r)} hits)"
    except Exception as ex:
        out["range over mixed bool/int/float/None"] = f"raised {type(ex).__name__}: {ex}"
    try:
        brain.find(Box, value=[1, 2])
        out["find with an unhashable value"] = "ok"
    except TypeError as ex:
        out["find with an unhashable value"] = f"clean TypeError: {ex}"
    except Exception as ex:
        out["find with an unhashable value"] = f"raised {type(ex).__name__}: {ex}"
    try:
        out["update to an unhashable value"] = check_update(brain, b)
    except Exception as ex:
        out["update to an unhashable value"] = f"raised {type(ex).__name__}: {ex}"
    del c
    return out


def check_update(brain, ref):
    brain.update(ref, value=[1, {"a": 2}])
    back = brain.recall(ref, reinforce=False)
    return "ok" if back.value == [1, {"a": 2}] else f"got {back.value}"


def main():
    d = tempfile.mkdtemp()
    bad = 0
    sys.setrecursionlimit(20000)
    for name, obj in cases().items():
        try:
            res = check(name, obj, os.path.join(d, "x.engram"))
        except RecursionError:
            res = "RecursionError"
        except Exception:
            res = "crashed: " + traceback.format_exc().splitlines()[-1]
        refused = "refused" in name
        if refused:
            res = "ok (refused)" if res.startswith("encode raised") else f"NOT refused: {res}"
        bad += not res.startswith("ok")
        print(f"{name:40} {res}")
    for name, res in find_checks().items():
        bad += not res.startswith("ok") and not res.startswith("clean")
        print(f"{name:40} {res}")
    print(f"\n{bad} problems")


if __name__ == "__main__":
    main()
