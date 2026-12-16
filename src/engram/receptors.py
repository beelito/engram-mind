"""Receptors decide what the computer can sense about an object, and how to
rebuild an object from those senses.

A receptor has four jobs:

* ``accepts(obj)``  - can I sense this kind of object?
* ``senses(obj)``   - the (field, value) pairs it exposes, in firing order
* ``construct(cls, items)`` - recompose the object by calling its
  constructor with the recorded values (the normal way back)
* ``begin(cls)`` / ``finish(cls, shell, items)`` - the fallback: make an
  empty shell and restore the values into it, used for cycles and for
  classes whose constructor cannot take their own fields
"""
from __future__ import annotations

import dataclasses
import inspect
import io
import types
from typing import Any, Hashable, Iterable

from ._types import MEMBER, CannotRecall, CannotSense
from .codec import is_leaf, register_leaf  # noqa: F401  (re-exported)

Items = list[tuple[Hashable, Any]]


class Receptor:
    name = "receptor"
    #: None for fixed shapes; "position" or "member" for variable-length ones
    variadic: str | None = None

    def accepts(self, obj: Any) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def senses(self, obj: Any) -> Iterable[tuple[Hashable, Any]]:  # pragma: no cover
        raise NotImplementedError

    def construct(self, cls: type, items: Items) -> Any:
        return NOT_POSSIBLE

    def begin(self, cls: type) -> Any | None:
        return None

    def finish(self, cls: type, shell: Any, items: Items) -> Any:  # pragma: no cover
        raise NotImplementedError


NOT_POSSIBLE = object()


def call_constructor(cls: type, items: Items, only: set | None = None) -> Any:
    """Call ``cls(**fields)`` with the recorded fields its signature accepts,
    then set any remaining recorded fields. NOT_POSSIBLE if it cannot bind."""
    plan = _constructor_plan(cls)
    if plan is None:
        return NOT_POSSIBLE
    accepted, required = plan
    values = dict(items)
    kwargs = {k: v for k, v in values.items()
              if k in accepted and (only is None or k in only)}
    if not required <= kwargs.keys():
        return NOT_POSSIBLE
    try:
        obj = cls(**kwargs)
    except Exception as exc:
        raise CannotRecall(f"{cls.__qualname__}(...) failed while recalling") from exc
    for k, v in values.items():
        if k not in kwargs:
            object.__setattr__(obj, k, v)
    return obj


_plans: dict[type, tuple[frozenset, frozenset] | None] = {}


def _constructor_plan(cls: type) -> tuple[frozenset, frozenset] | None:
    """Names the constructor accepts by keyword, and the ones it requires.
    Worked out once per class."""
    if cls in _plans:
        return _plans[cls]
    try:
        params = inspect.signature(cls).parameters.values()
    except (TypeError, ValueError):
        plan = None
    else:
        P = inspect.Parameter
        if any(p.kind == P.POSITIONAL_ONLY and p.default is P.empty for p in params):
            plan = None
        else:
            named = [p for p in params if p.kind in (P.POSITIONAL_OR_KEYWORD, P.KEYWORD_ONLY)]
            plan = (frozenset(p.name for p in named),
                    frozenset(p.name for p in named if p.default is P.empty))
    _plans[cls] = plan
    return plan


def _new(cls: type) -> Any:
    return cls.__new__(cls)


def _set_all(obj: Any, items: Items) -> Any:
    for f, v in items:
        object.__setattr__(obj, f, v)  # works for frozen dataclasses and slots
    return obj


class ProtocolReceptor(Receptor):
    """Objects that declare what they expose with ``__senses__()``.

    Optionally they rebuild themselves with ``@classmethod __recall__(cls, senses)``.
    """

    name = "protocol"

    def accepts(self, obj):
        return callable(getattr(type(obj), "__senses__", None))

    def senses(self, obj):
        return list(obj.__senses__().items())

    def construct(self, cls, items):
        recall = getattr(cls, "__recall__", None)
        if recall is not None:
            return recall(dict(items))
        return call_constructor(cls, items)

    def finish(self, cls, shell, items):
        return _set_all(_new(cls), items)


_FIELD_NAMES: dict[type, tuple] = {}  # a dataclass's field names, worked out once


class DataclassReceptor(Receptor):
    """Dataclasses: senses are the declared fields, in declaration order.

    Recall calls the constructor with the ``init`` fields, so
    ``__post_init__`` and any validation run again, then sets the rest.
    """

    name = "dataclass"

    def accepts(self, obj):
        return dataclasses.is_dataclass(obj) and not isinstance(obj, type)

    def senses(self, obj):
        names = _FIELD_NAMES.get(type(obj))
        if names is None:
            names = _FIELD_NAMES[type(obj)] = tuple(f.name for f in dataclasses.fields(obj))
        return [(n, getattr(obj, n)) for n in names]

    def construct(self, cls, items):
        init = {f.name for f in dataclasses.fields(cls) if f.init}
        return call_constructor(cls, items, only=init)

    def begin(self, cls):
        return _new(cls)

    def finish(self, cls, shell, items):
        return _set_all(shell, items)


class NamedTupleReceptor(Receptor):
    name = "namedtuple"

    def accepts(self, obj):
        return isinstance(obj, tuple) and hasattr(type(obj), "_fields")

    def senses(self, obj):
        return list(zip(type(obj)._fields, obj))

    def construct(self, cls, items):
        return cls(*(v for _, v in items))

    def finish(self, cls, shell, items):
        return cls(*(v for _, v in items))


class DictReceptor(Receptor):
    name = "dict"

    def accepts(self, obj):
        return type(obj) is dict

    def senses(self, obj):
        return list(obj.items())

    def construct(self, cls, items):
        return dict(items)

    def begin(self, cls):
        return {}

    def finish(self, cls, shell, items):
        shell.update(items)
        return shell


class ListReceptor(Receptor):
    name = "list"
    variadic = "position"

    def accepts(self, obj):
        return type(obj) is list

    def senses(self, obj):
        return list(enumerate(obj))

    def construct(self, cls, items):
        return [v for _, v in items]

    def begin(self, cls):
        return []

    def finish(self, cls, shell, items):
        shell.extend(v for _, v in items)
        return shell


class TupleReceptor(Receptor):
    name = "tuple"
    variadic = "position"

    def accepts(self, obj):
        return type(obj) is tuple

    def senses(self, obj):
        return list(enumerate(obj))

    def construct(self, cls, items):
        return tuple(v for _, v in items)

    def finish(self, cls, shell, items):
        return tuple(v for _, v in items)


class SetReceptor(Receptor):
    """Sets fire one ``∈=value`` neuron per element, in a stable order."""

    name = "set"
    variadic = "member"

    def accepts(self, obj):
        return type(obj) in (set, frozenset)

    def senses(self, obj):
        ordered = sorted(obj, key=lambda v: (type(v).__qualname__, repr(v)))
        return [(MEMBER, v) for v in ordered]

    def construct(self, cls, items):
        return cls(v for _, v in items)

    def finish(self, cls, shell, items):
        return cls(v for _, v in items)


_UNSENSABLE = (
    type, types.FunctionType, types.BuiltinFunctionType, types.MethodType,
    types.ModuleType, types.GeneratorType, types.CoroutineType, io.IOBase,
)


class ObjectReceptor(Receptor):
    """Plain objects: their ``__slots__`` values, then ``__dict__`` items."""

    name = "object"

    def accepts(self, obj):
        if isinstance(obj, _UNSENSABLE):
            return False
        return hasattr(obj, "__dict__") or _slot_names(type(obj))

    def senses(self, obj):
        items: Items = []
        for name in _slot_names(type(obj)):
            if hasattr(obj, name):
                items.append((name, getattr(obj, name)))
        if hasattr(obj, "__dict__"):
            items.extend(vars(obj).items())
        return items

    def construct(self, cls, items):
        return call_constructor(cls, items)

    def begin(self, cls):
        return _new(cls)

    def finish(self, cls, shell, items):
        return _set_all(shell, items)


def _slot_names(cls: type) -> list[str]:
    names: list[str] = []
    for klass in reversed(cls.__mro__):
        slots = klass.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for s in slots:
            if s not in ("__dict__", "__weakref__") and s not in names:
                names.append(s)
    return names


def default_receptors() -> list[Receptor]:
    """The built-in receptors, most specific first."""
    return [
        ProtocolReceptor(), DataclassReceptor(), NamedTupleReceptor(),
        DictReceptor(), ListReceptor(), TupleReceptor(), SetReceptor(),
        ObjectReceptor(),
    ]


__all__ = [
    "NOT_POSSIBLE", "Receptor", "call_constructor", "default_receptors", "is_leaf", "register_leaf",
    "CannotSense", "CannotRecall",
]
