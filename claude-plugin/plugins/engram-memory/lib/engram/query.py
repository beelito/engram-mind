"""Conditions for :meth:`Cortex.find`: equal to, in a range, or one of.

``cx.find(Dog, breed="pitbull", age=gt(3))`` and
``cx.find(Dog, breed="pitbull", age__gt=3)`` mean the same thing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Condition:
    """One test on one field. ``op`` is "eq", "range" or "in"."""

    op: str
    value: Any = None  # eq: the value; in: a tuple of values
    lo: Any = None
    hi: Any = None
    lo_inc: bool = True
    hi_inc: bool = True

    def __repr__(self) -> str:
        if self.op == "eq":
            return f"== {self.value!r}"
        if self.op == "in":
            return f"in {list(self.value)!r}"
        parts = []
        if self.lo is not None:
            parts.append(f"{'>=' if self.lo_inc else '>'} {self.lo!r}")
        if self.hi is not None:
            parts.append(f"{'<=' if self.hi_inc else '<'} {self.hi!r}")
        return " and ".join(parts) or "any"


def eq(value: Any) -> Condition:
    return Condition("eq", value)


def gt(value: Any) -> Condition:
    return Condition("range", lo=value, lo_inc=False)


def ge(value: Any) -> Condition:
    return Condition("range", lo=value)


def lt(value: Any) -> Condition:
    return Condition("range", hi=value, hi_inc=False)


def le(value: Any) -> Condition:
    return Condition("range", hi=value)


def between(lo: Any, hi: Any, *, inclusive: bool = True) -> Condition:
    """lo <= field <= hi (or strictly between, with ``inclusive=False``)."""
    return Condition("range", lo=lo, hi=hi, lo_inc=inclusive, hi_inc=inclusive)


def one_of(*values: Any) -> Condition:
    return Condition("in", tuple(values))


_SUFFIX = {"gt": gt, "ge": ge, "gte": ge, "lt": lt, "le": le, "lte": le,
           "in": lambda v: one_of(*v), "between": lambda v: between(*v), "eq": eq}


def parse(name: str, value: Any) -> tuple[str, Condition]:
    """``("age__gt", 3)`` -> ``("age", gt(3))``; a plain value means equal."""
    field, sep, op = name.rpartition("__")
    if sep and op in _SUFFIX and field:
        return field, _SUFFIX[op](value)
    if isinstance(value, Condition):
        return name, value
    return name, eq(value)
