"""Turns simple values into what a record stores, and back.

Strings, numbers, booleans and None are stored as themselves. Every other
simple type (dates, decimals, enums, bytes...) is stored as a string. Each
field's type lives once on the shape (the Pathway) as a short tag, so a
record of ``Person("Ada", 36)`` is just ``("Ada", 36)`` and the shape knows
how to turn each value back.
"""
from __future__ import annotations

import datetime
import importlib
from decimal import Decimal
from enum import Enum, Flag
from fractions import Fraction
from pathlib import PurePath
from typing import Any, Callable
from uuid import UUID

REF = "ref"  # tag for a nested memory: the stored value is the other record's id


def _qual(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _resolve(name: str) -> Any:
    module, _, qualname = name.partition(":")
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _td_to(v: datetime.timedelta) -> str:
    return f"{v.days},{v.seconds},{v.microseconds}"


def _td_from(s: str) -> datetime.timedelta:
    d, sec, us = (int(x) for x in s.split(","))
    return datetime.timedelta(days=d, seconds=sec, microseconds=us)


def _same(v: Any) -> Any:
    return v


# exact type -> (tag, to_stored, from_stored)
_BY_TYPE: dict[type, tuple[str, Callable[[Any], str], Callable[[str], Any]]] = {
    # stored as themselves: no conversion, no loss
    str: ("str", _same, _same),
    int: ("int", _same, _same),
    float: ("float", _same, _same),
    bool: ("bool", _same, _same),
    type(None): ("none", _same, _same),
    # stored as strings
    complex: ("complex", repr, complex),
    bytes: ("bytes", bytes.hex, bytes.fromhex),
    Decimal: ("decimal", str, Decimal),
    Fraction: ("fraction", str, Fraction),
    UUID: ("uuid", str, UUID),
    datetime.datetime: ("datetime", datetime.datetime.isoformat, datetime.datetime.fromisoformat),
    datetime.date: ("date", datetime.date.isoformat, datetime.date.fromisoformat),
    datetime.time: ("time", datetime.time.isoformat, datetime.time.fromisoformat),
    datetime.timedelta: ("timedelta", _td_to, _td_from),
}
_BY_TAG = {tag: frm for tag, _, frm in _BY_TYPE.values()}


def register_leaf(cls: type, to_str: Callable[[Any], str],
                  from_str: Callable[[str], Any], tag: str | None = None) -> None:
    """Teach engram to keep another simple type as a single string value."""
    tag = tag or f"leaf:{_qual(cls)}"
    _BY_TYPE[cls] = (tag, to_str, from_str)
    _BY_TAG[tag] = from_str


def is_leaf(value: Any) -> bool:
    return type(value) in _BY_TYPE or isinstance(value, (Enum, PurePath))


def to_text(value: Any) -> tuple[str, Any]:
    """(type tag, stored form) for a simple value."""
    entry = _BY_TYPE.get(type(value))
    if entry is not None:
        tag, to, _ = entry
        return tag, to(value)
    if isinstance(value, Flag):  # a combination like A|B has no single name
        return f"flag:{_qual(type(value))}", value.value
    if isinstance(value, Enum):
        return f"enum:{_qual(type(value))}", value.name
    if isinstance(value, PurePath):
        return f"path:{_qual(type(value))}", str(value)
    raise TypeError(f"{type(value).__qualname__} is not a simple value")


def from_text(tag: str, text: Any) -> Any:
    frm = _BY_TAG.get(tag)
    if frm is not None:
        return frm(text)
    kind, _, name = tag.partition(":")
    if kind == "enum":
        return _resolve(name)[text]
    if kind == "flag":
        return _resolve(name)(text)
    if kind == "path":
        return _resolve(name)(text)
    raise ValueError(f"unknown type tag {tag!r}")
