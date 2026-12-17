"""The Cortex: learns shapes, keeps records, and recomposes objects from them.

Every object is remembered as two parts:

* a **Pathway**, the generic shape, learned once per shape: ``Dog(breed, name)``
  with the class name, field order and field types;
* an **Engram**, the record of one specific object: the pathway it fires
  through and its values, ``("pitbull", "Rex")``. Strings, numbers,
  booleans and None are stored as themselves; other simple types as strings.

Records are not kept as one Python object each. Each shape packs its
records field by field (see ``_store``): one small code per value in a
packed array, and each distinct value once. An update keeps only the fields
that changed, so any older version can be rebuilt.

The object that went in is never kept. Recall reads the record, turns each
value back using the pathway's types, and calls the class's constructor.
"""
from __future__ import annotations

import bisect
import datetime
import importlib
import math
from itertools import compress
import time
import uuid
from array import array
from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from functools import partial
from typing import Any, Callable, Hashable, Iterable, Iterator

from ._types import (
    KIND, MEMBER, Association, CannotRecall, CannotSense, Diff, Engram, EngramRef, Firing,
    Forgotten, MemoryInUse, MergeConflict, Pathway, Recollection, Version,
)
from . import _bits, _kernels
from ._bits import Bitmap, union
from ._store import SMALL, Store, key as _vkey
from .query import Condition, parse as _parse_condition
from .codec import _BY_TAG, REF, from_text, is_leaf, to_text
from .receptors import (NOT_POSSIBLE, DataclassReceptor, DictReceptor, ListReceptor,
                        NamedTupleReceptor, ObjectReceptor, ProtocolReceptor, Receptor,
                        SetReceptor, TupleReceptor, _constructor_plan, default_receptors)

_BUILDING = object()  # marks a record being rebuilt that has no shell yet
# Types stored exactly as they are (a fast path past the codec).
_NATIVE = {str: "str", int: "int", float: "float", bool: "bool", type(None): "none"}
RELATED_SCAN = 5000  # notes weighed at most when finding what is related to one note


def backends() -> dict[str, str]:
    """Which optional speed-ups are in use: "roaring" or "python" bitmaps,
    and a "rust" or "python" core."""
    return {"bitmaps": _bits.BACKEND, "core": _kernels.BACKEND}


def kind_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _fkey(field: Hashable) -> tuple:
    """Field names are typed, so a dict key 1 and "1" stay different."""
    return (type(field), field)


class _Pending:
    __slots__ = ("eid", "backref")

    def __init__(self, eid: int) -> None:
        self.eid = eid
        self.backref = False


LIVE, ROOT, CYCLIC = 1, 2, 4  # bits of a record's flags

# One update, kept as a reverse delta so older versions can be rebuilt.
# It is the smallest tuple that says what the record held before:
#   (time, position, old value)        one field changed
#   (time, positions, old values)      several fields changed
#   (time, None, (shape, values, cyclic))  the whole record before, when the
#                                       update changed its shape (types) or cycle
# A record updated once keeps that one tuple; after that, a list of them.
_Change = tuple


class Cortex:
    """A store that remembers objects as records of simple values.

    Args:
        rebuild: ``"construct"`` (default) recalls an object by calling its
            constructor with the recorded values, so validation runs again.
            ``"restore"`` skips the constructor and sets the values directly.
        merge_repeats: when True (default), recording the exact same values
            through the same shape again strengthens the existing record
            instead of adding a second one.
        index: keep, for each stored value, the list of records holding it,
            so partial-cue recall jumps straight to them. Every value is
            already kept once in its field's dictionary; this adds about 4
            bytes per value. With False, cues scan the packed columns.
        half_life: seconds for an untouched memory's strength to halve.
            ``None`` (the default) means memories never fade.
        learning_rate: strength added each time a memory is recalled,
            recorded again or updated.
        hebbian_rate: link strength added between memories active in the
            same :meth:`episode`.
        clock: a function returning the current time in seconds.
        cache: how many recalled objects to keep ready (0 for none). Only
            objects that cannot change are handed out again by default:
            frozen dataclasses, named tuples, tuples and frozensets of simple
            values. ``recall(ref, shared=True)`` hands out any object from the
            cache, for callers that promise not to change what they get.
    """

    def __init__(
        self,
        *,
        rebuild: str = "construct",
        merge_repeats: bool = True,
        index: bool = True,
        half_life: float | None = None,
        learning_rate: float = 0.5,
        hebbian_rate: float = 0.25,
        clock: Callable[[], float] = time.time,
        receptors: Iterable[Receptor] | None = None,
        cache: int = 4096,
    ) -> None:
        if rebuild not in ("construct", "restore"):
            raise ValueError("rebuild must be 'construct' or 'restore'")
        self.rebuild = rebuild
        self.merge_repeats = merge_repeats
        self.half_life = half_life
        self.learning_rate = learning_rate
        self.hebbian_rate = hebbian_rate
        self.clock = clock
        self._receptors: list[Receptor] = list(receptors or default_receptors())
        self._indexed = index

        self._pathways: dict[int, Pathway] = {}
        self._pathway_ids: dict[tuple, int] = {}
        self._stores: dict[int, Store] = {}  # pathway id -> packed records
        # Per-record facts, packed in arrays indexed by record id.
        self._pid = array("I", [0])  # its shape
        self._row = array("I", [0])  # its row in that shape's store
        self._str = array("d", [0.0])  # strength when last touched
        self._enc = array("d", [0.0])  # first recorded at
        self._touch = array("d", [0.0])  # last touched at
        self._recalls = array("I", [0])
        self._encodings = array("I", [0])
        self._flags = array("B", [0])  # LIVE | ROOT | CYCLIC
        self._count = 0
        self._history: dict[int, Any] = {}  # only records ever updated
        self._parents: dict[int, set[int]] = defaultdict(set)  # now or in history
        self._links: dict[int, dict[int, float]] = defaultdict(dict)
        self._kinds: dict[str, type] = {}
        self._where: dict[tuple, list[tuple[int, int]]] = {}
        self._refpos: dict[int, tuple] = {}  # shape -> positions holding nested records
        self._next_pathway = 1
        self._next_engram = 1
        self._episode: list[int] | None = None
        self._token = uuid.uuid4().hex  # names this cortex for fork and merge
        self._base: _Base | None = None  # set on a branch: the fork point
        self._disk = None  # the file this cortex saves to, once saved or opened
        self._dirty: set[int] | None = None  # records changed since the last save
        self._pdirty: set[int] | None = None  # records whose parents changed
        self._hnew: dict[int, int] = {}  # history entries added since the last save
        self.cache_size = cache
        self._reset_caches()

    def _reset_caches(self) -> None:
        """Start with no recalled objects and no rebuild plans kept."""
        self.__dict__.setdefault("cache_size", 4096)
        # Set by Mind: a function returning the records whose strength does not
        # decay (pinned notes). Not saved; whoever opens the store sets it again.
        self.__dict__.setdefault("_frozen", None)
        self._cache: dict[int, tuple] = {}  # eid -> (object, write count or None, safe)
        self._rplans: dict[int, tuple] = {}  # shape -> how to rebuild it quickly
        self._rtypes: dict[type, Receptor] = {}  # class -> the built-in receptor for it
        self._wgen = 0  # bumped by every change to a record
        # Off (None) unless a reader turns it on with a list: the ids of the
        # records added, changed or forgotten since that reader last looked,
        # so it can catch up without going over every record. Not saved.
        self.__dict__.setdefault("_changed", None)
        self._cache_mode = self.rebuild

    # ------------------------------------------------------------------ setup
    def register(self, receptor: Receptor, *, first: bool = True) -> None:
        """Add a receptor. By default it is tried before the built-in ones."""
        if first:
            self._receptors.insert(0, receptor)
        else:
            self._receptors.insert(len(self._receptors) - 1, receptor)
        self._reset_caches()

    def _receptor_for(self, obj: Any) -> Receptor:
        found = self._rtypes.get(type(obj))
        if found is not None:
            return found
        by_type = True  # built-in receptors decide by the object's type alone
        for r in self._receptors:
            by_type = by_type and type(r) in _BUILTIN_RECEPTORS
            if r.accepts(obj):
                if by_type:
                    self._rtypes[type(obj)] = r
                return r
        raise CannotSense(f"cannot sense {type(obj).__qualname__!s} objects")

    def _receptor_named(self, name: str) -> Receptor:
        for r in self._receptors:
            if r.name == name:
                return r
        raise CannotRecall(f"no receptor named {name!r} is registered")

    def _resolve_kind(self, kind: str) -> type:
        cls = self._kinds.get(kind)
        if cls is not None:
            return cls
        module, _, qualname = kind.partition(":")
        try:
            obj: Any = importlib.import_module(module)
            for part in qualname.split("."):
                obj = getattr(obj, part)
        except (ImportError, AttributeError) as exc:
            raise CannotRecall(f"cannot find the class {kind}") from exc
        self._kinds[kind] = obj
        return obj

    # -------------------------------------------------------------- pathways
    def _pathway(self, kind: str, receptor: Receptor, fields: tuple, types: tuple) -> Pathway:
        if not receptor.variadic:  # the usual case: named fields seen before
            pid = self._pathway_ids.get((kind, receptor.name, fields, types))
            if pid is not None:  # only all-text field names are kept as they are
                return self._pathways[pid]
        if receptor.variadic:
            shape = None
        elif all(type(f) is str for f in fields):
            shape = fields
        else:  # typed, so dict keys 1, 1.0 and True make different shapes
            shape = tuple(_fkey(f) for f in fields)
        key = (kind, receptor.name, shape, types)
        pid = self._pathway_ids.get(key)
        if pid is None:
            pid = self._next_pathway
            self._next_pathway += 1
            self._pathway_ids[key] = pid
            self._pathways[pid] = Pathway(
                pid, kind, receptor.name,
                None if receptor.variadic else fields, types, receptor.variadic,
            )
            self._where.clear()
        return self._pathways[pid]

    def _store(self, pid: int) -> Store:
        store = self._stores.get(pid)
        if store is None:
            store = self._stores[pid] = Store(len(self._pathways[pid].types), self._indexed)
        return store

    def pathways(self, kind: type | str | None = None) -> list[Pathway]:
        """The generic shapes this cortex has learned."""
        kname = None if kind is None else (kind_name(kind) if isinstance(kind, type) else kind)
        return [p for p in self._pathways.values() if kname is None or p.kind == kname]

    def pathway_of(self, ref: EngramRef | int) -> Pathway:
        return self._pathways[self._pid[self._eid(ref)]]

    def _pairs(self, pid: int, values: tuple) -> Iterator[tuple]:
        """(field, type tag, stored value) for each value of a record."""
        p = self._pathways[pid]
        for i, stored in enumerate(values):
            yield p.field_at(i), p.types[i], stored

    # ----------------------------------------------------------- records
    def _eid(self, ref: EngramRef | int) -> int:
        eid = ref.id if isinstance(ref, EngramRef) else ref
        if type(eid) is int and 0 < eid < len(self._flags) and self._flags[eid] & LIVE:
            return eid
        raise Forgotten(ref)

    def _values(self, eid: int) -> tuple:
        return self._stores[self._pid[eid]].values(self._row[eid])

    def _live(self) -> Iterator[int]:
        flags = self._flags
        return (eid for eid in range(1, len(flags)) if flags[eid] & LIVE)

    def _grow(self, eid: int) -> None:
        n = eid + 1 - len(self._flags)
        if n == 1:
            for arr in (self._pid, self._row, self._recalls, self._encodings, self._flags):
                arr.append(0)
            for arr in (self._str, self._enc, self._touch):
                arr.append(0.0)
        elif n > 0:
            for arr in (self._pid, self._row, self._recalls, self._encodings):
                arr.extend([0] * n)
            for arr in (self._str, self._enc, self._touch):
                arr.extend([0.0] * n)
            self._flags.extend([0] * n)

    def _insert(self, eid: int, pid: int, values: tuple, now: float, cyclic: bool) -> None:
        row = self._store(pid).add(eid, values)
        self._grow(eid)
        if self._cache:
            self._cache.pop(eid, None)
        self._pid[eid], self._row[eid] = pid, row
        self._str[eid], self._enc[eid], self._touch[eid] = 1.0, now, now
        self._recalls[eid], self._encodings[eid] = 0, 1
        self._flags[eid] = LIVE | (CYCLIC if cyclic else 0)
        self._count += 1
        pdirty = self._pdirty
        if pdirty is not None:
            self._dirty.add(eid)
        for i in self._ref_positions(pid):
            self._parents[values[i]].add(eid)
            if pdirty is not None:
                pdirty.add(values[i])

    def _ref_positions(self, pid: int) -> tuple:
        found = self._refpos.get(pid)
        if found is None:
            found = self._refpos[pid] = tuple(
                i for i, t in enumerate(self._pathways[pid].types) if t == REF)
        return found

    def _refs(self, eid: int) -> list[int]:
        """Records this one points at, now or in any older version."""
        out = [s for _, t, s in self._pairs(self._pid[eid], self._values(eid)) if t == REF]
        for _, opid, positions, olds, _ in self._backward(eid):
            types = self._pathways[opid].types
            where = enumerate(olds) if positions is None else zip(positions, olds)
            out.extend(old for i, old in where if types[i] == REF)
        return out

    # --------------------------------------------------------------- lookups
    def _ikey(self, field: Hashable, tag: str, stored: Any) -> tuple:
        return (_fkey(field), tag, stored)

    def _columns(self, fkey: tuple, tag: str) -> list[tuple[int, int]]:
        """(shape, position) of every column that holds this field and type."""
        found = self._where.get((fkey, tag))
        if found is None:
            found = []
            for p in self._pathways.values():
                if p.fields is not None:
                    found += [(p.id, i) for i, f in enumerate(p.fields)
                              if p.types[i] == tag and _fkey(f) == fkey]
                elif p.variadic == "member":
                    if fkey == _fkey(MEMBER):
                        found += [(p.id, i) for i, t in enumerate(p.types) if t == tag]
                elif fkey[0] is int and 0 <= fkey[1] < len(p.types) and p.types[fkey[1]] == tag:
                    found.append((p.id, fkey[1]))
            self._where[(fkey, tag)] = found
        return found

    def _matches(self, key: tuple) -> set[int]:
        """Records whose current values contain this (field, type, stored value)."""
        fkey, tag, stored = key
        found: set[int] = set()
        for pid, pos in self._columns(fkey, tag):
            store = self._stores.get(pid)
            if store is not None:
                found.update(store.eids_with(pos, stored))
        return found

    def _idf(self, df: int) -> float:
        """How distinctive a value is: rare values count for more."""
        return math.log((1 + self._count) / (1 + df)) + 1.0

    # -------------------------------------------------------------- strength
    def _strength(self, eid: int, now: float | None = None) -> float:
        frozen = self._frozen
        if self.half_life is None or (frozen is not None and eid in frozen()):
            return self._str[eid]
        now = self.clock() if now is None else now
        return self._str[eid] * 0.5 ** (max(0.0, now - self._touch[eid]) / self.half_life)

    def _reinforce(self, eid: int, now: float, amount: float | None = None) -> None:
        self._str[eid] = self._strength(eid, now) + (self.learning_rate if amount is None else amount)
        self._touch[eid] = now
        if self._dirty is not None:
            self._dirty.add(eid)

    def strength(self, ref: EngramRef | int) -> float:
        """Current strength, after any decay."""
        return self._strength(self._eid(ref))

    def strengthen(self, ref: EngramRef | int, amount: float | None = None) -> float:
        eid = self._eid(ref)
        self._reinforce(eid, self.clock(), amount)
        return self._str[eid]

    # ---------------------------------------------------------------- encode
    def encode(self, obj: Any) -> EngramRef:
        """Record how to recompose an object. The object itself is not kept."""
        if is_leaf(obj):
            raise CannotSense(
                "a single value is a sensation, not an experience; "
                "wrap it in an object or a dict"
            )
        start = self._next_engram, self._next_pathway
        try:
            eid = self._encode(obj, {}, self.clock())
        except BaseException:
            self._undo(*start)
            raise
        self._flags[eid] |= ROOT
        if self._dirty is not None:
            self._dirty.add(eid)
        if self._changed is not None:
            self._changed.append(eid)
        self._activate(eid)
        return EngramRef(eid)

    def encode_many(self, objs: Iterable[Any]) -> list[EngramRef]:
        return [self.encode(o) for o in objs]

    def _undo(self, start_e: int, start_p: int) -> None:
        """Remove what a failed encode or update half-formed."""
        for eid in range(start_e, len(self._flags)):
            if self._flags[eid] & LIVE:
                self._drop(eid)
        for key, pid in list(self._pathway_ids.items()):
            if pid >= start_p:
                del self._pathway_ids[key], self._pathways[pid]
                self._stores.pop(pid, None)
                self._rplans.pop(pid, None)
        self._where.clear()

    def _sense(self, obj: Any, receptor: Receptor, pending: _Pending,
               stack: dict[int, _Pending], now: float) -> tuple[Pathway, tuple]:
        """Sense an object's fields; nested objects are recorded first."""
        cls = type(obj)
        kind = kind_name(cls)
        self._kinds.setdefault(kind, cls)
        stack[id(obj)] = pending
        try:
            fields, types, values = [], [], []
            for field, value in receptor.senses(obj):
                if type(field) is not str and not is_leaf(field):
                    raise CannotSense(f"field names must be simple values, got {field!r}")
                tag = _NATIVE.get(type(value))
                if tag is not None:
                    stored = value
                elif is_leaf(value):
                    tag, stored = to_text(value)
                else:
                    tag, stored = REF, self._encode(value, stack, now)
                fields.append(field)
                types.append(tag)
                values.append(stored)
        finally:
            del stack[id(obj)]
        return self._pathway(kind, receptor, tuple(fields), tuple(types)), tuple(values)

    def _encode(self, obj: Any, stack: dict[int, _Pending], now: float) -> int:
        oid = id(obj)
        if oid in stack:  # a cycle: point back at the record being formed
            pending = stack[oid]
            pending.backref = True
            return pending.eid
        receptor = self._receptor_for(obj)
        pending = _Pending(self._next_engram)
        self._next_engram += 1
        pathway, values = self._sense(obj, receptor, pending, stack, now)
        if self.merge_repeats and not pending.backref:
            existing = self._same(pathway.id, values)
            if existing is not None:  # the same experience again
                self._reinforce(existing, now)
                self._encodings[existing] += 1
                return existing
        self._insert(pending.eid, pathway.id, values, now, pending.backref)
        return pending.eid

    def _same(self, pid: int, values: tuple) -> int | None:
        """The oldest record holding exactly these values through this shape."""
        store = self._stores.get(pid)
        if store is None:
            return None
        flags = self._flags
        eids = [store.eids[r] for r in store.find(values)]
        eids = [e for e in eids if not flags[e] & CYCLIC]
        return min(eids) if eids else None

    # ---------------------------------------------------------------- update
    def update(self, ref: EngramRef | int, obj: Any = None, /, **changes: Any) -> EngramRef:
        """Record a new version of a memory, keeping only what changed.

        ``update(rex, name="Max")`` changes one field. ``update(rex, new_dog)``
        senses a whole new object of the same class. The record keeps its id,
        so every reference to it sees the new version, while :meth:`recall`
        with ``as_of`` can still rebuild any older one. An update that changes
        nothing adds no version. Returns the same reference.
        """
        eid = self._eid(ref)
        if (obj is None) == (not changes):
            raise TypeError("give either a new object or field=value changes, not both")
        p = self._pathways[self._pid[eid]]
        now = self.clock()
        start = self._next_engram, self._next_pathway
        try:
            if obj is None:
                pathway, values, cyclic = self._patch(eid, p, changes, now)
            else:
                if kind_name(type(obj)) != p.kind:
                    raise ValueError(f"{EngramRef(eid)} remembers a {p.kind}, "
                                     f"not a {kind_name(type(obj))}")
                pending = _Pending(eid)
                pathway, values = self._sense(obj, self._receptor_for(obj), pending, {}, now)
                cyclic = pending.backref
        except BaseException:
            self._undo(*start)
            raise
        self._apply(eid, pathway.id, values, cyclic, now)
        return EngramRef(eid)

    def _patch(self, eid: int, p: Pathway, changes: dict, now: float) -> tuple[Pathway, tuple, bool]:
        """New values for a record with some fields changed by name."""
        if p.fields is None:
            raise TypeError("lists, tuples and sets change as a whole: update(ref, new_object)")
        unknown = set(changes) - set(p.fields)
        if unknown:
            raise ValueError(f"{p!r} has no field(s) {sorted(unknown)}")
        if self.rebuild == "construct":  # let the constructor check the new values
            pid = self._pid[eid]
            plan = self._rplans.get(pid) or self._plan(pid)
            if plan[0] is not None and not self._flags[eid] & CYCLIC:
                trial = list(self._values(eid))
                for i, fn in plan[1]:
                    trial[i] = self._rebuild(trial[i], {}) if fn is None else fn(trial[i])
                for i, f in enumerate(p.fields):
                    if f in changes:
                        trial[i] = changes[f]
                plan[0](trial)
            else:
                self.imagine(eid, **changes)
        types, values = list(p.types), list(self._values(eid))
        for i, f in enumerate(p.fields):
            if f in changes:
                v = changes[f]
                if is_leaf(v):
                    types[i], values[i] = to_text(v)
                else:
                    types[i], values[i] = REF, self._encode(v, {}, now)
        types = tuple(types)
        pathway = p if types == p.types else self._pathway(
            p.kind, self._receptor_named(p.receptor), p.fields, types)
        return pathway, tuple(values), bool(self._flags[eid] & CYCLIC)

    def _apply(self, eid: int, pid: int, values: tuple, cyclic: bool, now: float) -> None:
        self._wgen += 1
        self._cache.pop(eid, None)
        old_pid, row = self._pid[eid], self._row[eid]
        old = self._values(eid)
        was_cyclic = bool(self._flags[eid] & CYCLIC)
        if pid == old_pid:
            changed = tuple(i for i, (a, b) in enumerate(zip(old, values))
                            if a is not b and (a != b or type(a) is not type(b)
                                               or _vkey(a) != _vkey(b)))
            if not changed and cyclic == was_cyclic:
                return  # nothing new
        if self._changed is not None:
            self._changed.append(eid)
        if pid == old_pid:
            store = self._stores[pid]
            for i in changed:
                store.set(row, i, values[i])
            if cyclic != was_cyclic:
                change = (now, None, (old_pid, old, was_cyclic))
            elif len(changed) == 1:
                change = (now, changed[0], old[changed[0]])
            else:
                change = (now, changed, tuple(old[i] for i in changed))
        else:  # the types changed, so the record moves to another shape
            self._stores[old_pid].kill(row)
            self._row[eid] = self._store(pid).add(eid, values)
            self._pid[eid] = pid
            change = (now, None, (old_pid, old, was_cyclic))
        kept = self._history.get(eid)
        if kept is None:
            self._history[eid] = change
        elif type(kept) is list:
            kept.append(change)
        else:
            self._history[eid] = [kept, change]
        if self._dirty is not None:
            self._hnew[eid] = self._hnew.get(eid, 0) + 1
        self._flags[eid] = (self._flags[eid] & ~CYCLIC) | (CYCLIC if cyclic else 0)
        for i in self._ref_positions(pid):
            stored = values[i]
            self._parents[stored].add(eid)
            if self._pdirty is not None:
                self._pdirty.add(stored)
        self._reinforce(eid, now)
        self._activate(eid)

    # ---------------------------------------------------------- versions
    def _changes(self, eid: int) -> list[_Change]:
        kept = self._history.get(eid)
        if kept is None:
            return []
        return kept if type(kept) is list else [kept]

    def _backward(self, eid: int, stop: int = 0) -> Iterator[tuple]:
        """Updates newest first, down to update number ``stop`` (0-based), each
        as (time, shape before, positions or None, old values, cyclic before)."""
        pid, cyclic = self._pid[eid], bool(self._flags[eid] & CYCLIC)
        changes = self._changes(eid)
        for k in range(len(changes) - 1, stop - 1, -1):
            at, where, old = changes[k]
            if where is None:
                pid, values, cyclic = old
                yield at, pid, None, values, cyclic
            elif type(where) is int:
                yield at, pid, (where,), (old,), cyclic
            else:
                yield at, pid, where, old, cyclic

    def _times(self, eid: int) -> list[float]:
        return [self._enc[eid], *(c[0] for c in self._changes(eid))]

    def _version(self, eid: int, as_of: Any) -> int:
        """Which version ``as_of`` names: a number, or a time."""
        times = self._times(eid)
        n = len(times)
        if isinstance(as_of, bool):
            raise TypeError("as_of takes a version number, a time in seconds or a datetime")
        if isinstance(as_of, int):
            v = n + as_of if as_of < 0 else as_of  # -1 is the version before this one
            if not 1 <= v <= n:
                raise ValueError(f"{EngramRef(eid)} has versions 1 to {n} "
                                 f"(pass a float or a datetime for a time)")
            return v
        if isinstance(as_of, datetime.datetime):
            as_of = as_of.timestamp()
        if not isinstance(as_of, float):
            raise TypeError("as_of takes a version number, a time in seconds or a datetime")
        v = bisect.bisect_right(times, as_of)
        if v == 0:
            raise CannotRecall(f"{EngramRef(eid)} was first recorded after that time")
        return v

    def _state(self, eid: int, version: int | None = None) -> tuple[int, tuple, bool]:
        """(shape, values, cyclic) of one version; the current one by default."""
        pid, values = self._pid[eid], self._values(eid)
        cyclic = bool(self._flags[eid] & CYCLIC)
        if version is None:
            return pid, values, cyclic
        vals = list(values)
        for _, opid, positions, olds, ocyc in self._backward(eid, version - 1):
            if positions is None:
                vals = list(olds)
            else:
                for i, o in zip(positions, olds):
                    vals[i] = o
            pid, cyclic = opid, ocyc
        return pid, tuple(vals), cyclic

    def history(self, ref: EngramRef | int) -> list[Version]:
        """Every version of a memory, oldest first, with what each changed."""
        eid = self._eid(ref)
        times = self._times(eid)
        states = [self._state(eid)]
        pid, vals, _ = states[0]
        for _, opid, positions, olds, ocyc in self._backward(eid):
            vals = list(olds) if positions is None else list(vals)
            if positions is not None:
                for i, o in zip(positions, olds):
                    vals[i] = o
            states.append((opid, tuple(vals), ocyc))
        states.reverse()

        def fields(pid: int, vals: tuple) -> dict:
            p = self._pathways[pid]
            names = p.fields if p.fields is not None else range(len(vals))
            return {f: (t, s) for f, t, s in zip(names, p.types, vals)}

        def shown(tag: str, stored: Any) -> Any:
            return EngramRef(stored) if tag == REF else from_text(tag, stored)

        out, before = [], {}
        for n, ((pid, vals, _), at) in enumerate(zip(states, times), 1):
            now = fields(pid, vals)
            changed = {f: shown(*ts) for f, ts in now.items() if before.get(f) != ts}
            was = {f: shown(*before[f]) for f in before
                   if f in before and (f not in now or f in changed)}
            out.append(Version(n, at, changed, was))
            before = now
        return out

    # ---------------------------------------------------------------- recall
    def __contains__(self, ref: object) -> bool:
        try:
            self._eid(ref)  # type: ignore[arg-type]
        except Forgotten:
            return False
        return True

    def recall(self, ref: EngramRef | int, *, reinforce: bool = True, as_of: Any = None,
               shared: bool = False) -> Any:
        """Read the record and recompose a new object from it.

        ``as_of`` rebuilds an older version instead: a version number (1 is
        the first, -1 the one before the current), or a time as a float of
        seconds on the cortex clock or a datetime. Nested memories are rebuilt
        as they were at that time.

        Objects that cannot change (frozen dataclasses, named tuples, tuples
        and frozensets of simple values) come from a small cache once rebuilt.
        ``shared=True`` lets any object come from it: the same object is
        handed out until the record changes, so the caller must not change it.
        """
        eid = ref.id if isinstance(ref, EngramRef) else ref
        flags = self._flags
        if not (type(eid) is int and 0 < eid < len(flags) and flags[eid] & LIVE):
            raise Forgotten(ref)
        if as_of is None:
            cache = self._cache
            hit = cache.get(eid)
            if hit is not None and (shared or hit[2]) and (hit[1] is None or hit[1] == self._wgen) \
                    and self._cache_mode is self.rebuild:
                obj = hit[0]
                del cache[eid]
                cache[eid] = hit  # most recently used last
            else:
                pid = self._pid[eid]
                plan = self._rplans.get(pid) or self._plan(pid)
                cyclic = flags[eid] & CYCLIC
                if plan[0] is not None and not cyclic and self.rebuild == "construct":
                    values = self._stores[pid].values(self._row[eid])
                    if plan[1]:
                        values = list(values)
                        for i, fn in plan[1]:
                            values[i] = self._rebuild(values[i], {}) if fn is None else fn(values[i])
                    obj = plan[0](values)
                else:
                    obj = self._rebuild(eid, {})
                if (plan[2] or shared) and not cyclic and self.cache_size > 0:
                    self._keep(eid, obj, plan)
        else:
            version = self._version(eid, as_of)
            obj = self._rebuild(eid, {}, self._times(eid)[version - 1], version)
        if reinforce:
            now = self.clock()
            if self.half_life is None and self._dirty is None:
                self._str[eid] += self.learning_rate
                self._touch[eid] = now
            else:
                self._reinforce(eid, now)
            self._recalls[eid] += 1
            if self._episode is not None:
                self._activate(eid)
        return obj

    def _keep(self, eid: int, obj: Any, plan: tuple) -> None:
        """Keep a rebuilt object to hand out again."""
        if self._cache_mode is not self.rebuild:
            self._cache.clear()
            self._cache_mode = self.rebuild
        cache = self._cache
        if len(cache) >= self.cache_size:
            del cache[next(iter(cache))]  # the least recently used
        # A record holding others is good until anything changes; a flat one
        # until it changes itself.
        cache[eid] = (obj, self._wgen if plan[1] and any(f is None for _, f in plan[1]) else None,
                      plan[2])

    def _plan(self, pid: int) -> tuple:
        """(maker, decode, safe) for one shape, worked out once.

        ``maker(values)`` builds the object straight from the stored values
        when the constructor can take them as they are (None otherwise).
        ``decode`` lists the positions whose stored value needs turning back
        (``(i, function)``, or ``(i, None)`` for a nested record). ``safe``
        says the rebuilt object cannot change, so a cached one may be shared.
        """
        p = self._pathways[pid]
        cls = self._resolve_kind(p.kind)
        receptor = self._receptor_named(p.receptor)
        decode = tuple((i, None if t == REF else _BY_TAG.get(t, partial(from_text, t)))
                       for i, t in enumerate(p.types) if t not in _PLAIN)
        maker = _maker(cls, receptor, p)
        immutable = (type(receptor) in (NamedTupleReceptor, TupleReceptor)
                     or (type(receptor) is SetReceptor and cls is frozenset)
                     or (type(receptor) is DataclassReceptor
                         and cls.__dataclass_params__.frozen))
        safe = immutable and all(t != REF and not t.startswith("leaf:") for t in p.types)
        plan = self._rplans[pid] = (maker, decode, safe)
        return plan

    def _decode(self, tag: str, stored: Any, building: dict[int, Any], at: float | None) -> Any:
        if tag == REF:
            return self._rebuild(stored, building, at)
        return from_text(tag, stored)

    def _rebuild(self, eid: int, building: dict[int, Any],
                 at: float | None = None, version: int | None = None) -> Any:
        if version is None and (at is None or eid not in self._history) \
                and not self._flags[eid] & CYCLIC and self.rebuild == "construct":
            pid = self._pid[eid]
            plan = self._rplans.get(pid) or self._plan(pid)
            maker = plan[0]
            if maker is not None:
                values = self._stores[pid].values(self._row[eid])
                decode = plan[1]
                if decode:
                    values = list(values)
                    for i, fn in decode:
                        values[i] = (self._rebuild(values[i], building, at) if fn is None
                                     else fn(values[i]))
                return maker(values)
        if eid in building:
            shell = building[eid]
            if shell is _BUILDING:
                raise CannotRecall("this cycle runs through an immutable container")
            return shell
        if at is not None and version is None and eid in self._history:
            version = max(1, bisect.bisect_right(self._times(eid), at))
        pid, values, cyclic = self._state(eid, version)
        p = self._pathways[pid]
        cls = self._resolve_kind(p.kind)
        receptor = self._receptor_named(p.receptor)

        if not cyclic:
            items = [(f, self._decode(t, s, building, at)) for f, t, s in self._pairs(pid, values)]
            return self._compose(cls, receptor, items)

        # A record in a cycle: its parts point back at it, so it needs an
        # empty shell to exist before they are rebuilt.
        shell = receptor.begin(cls)
        building[eid] = _BUILDING if shell is None else shell
        try:
            items = [(f, self._decode(t, s, building, at)) for f, t, s in self._pairs(pid, values)]
            return receptor.finish(cls, shell, items)
        finally:
            del building[eid]

    def _compose(self, cls: type, receptor: Receptor, items: list) -> Any:
        if self.rebuild == "construct":
            obj = receptor.construct(cls, items)
            if obj is not NOT_POSSIBLE:
                return obj
        return receptor.finish(cls, receptor.begin(cls), items)

    def replay(self, ref: EngramRef | int, *, as_of: Any = None) -> Iterator[Firing]:
        """Yield the record's firings in order: the class first, then each
        field with its stored value and the value it turns back into."""
        eid = self._eid(ref)
        pid, values, _ = self._state(eid, None if as_of is None else self._version(eid, as_of))
        p = self._pathways[pid]
        yield Firing(0, KIND, p.kind, p.kind, "class")
        for pos, (field, tag, stored) in enumerate(self._pairs(pid, values), 1):
            value = EngramRef(stored) if tag == REF else from_text(tag, stored)
            yield Firing(pos, field, value, stored, tag)

    def record(self, ref: EngramRef | int, *, as_of: Any = None) -> dict[str, Any]:
        """The raw stored record, joined with its shape."""
        eid = self._eid(ref)
        version = len(self._times(eid)) if as_of is None else self._version(eid, as_of)
        pid, values, _ = self._state(eid, None if as_of is None else version)
        p = self._pathways[pid]
        return {
            "class": p.kind,
            "fields": [str(f) for f in p.fields_for(len(values))],
            "types": list(p.types),
            "values": list(values),  # str, int, float, bool or None
            "version": version,
        }

    # ------------------------------------------------------------- imagine
    def imagine(self, source: EngramRef | int | type | str, /, **values: Any) -> Any:
        """Make a new object from a learned shape, without recording it.

        ``imagine(rex_ref, name="Max")`` recomposes Rex's record with a
        different name. ``imagine(Dog, breed="beagle", name="Max")`` uses the
        learned ``Dog(breed, name)`` shape with all-new values.
        """
        if isinstance(source, (EngramRef, int)):
            eid = self._eid(source)
            pid = self._pid[eid]
            p = self._pathways[pid]
            items = [(f, self._decode(t, s, {}, None))
                     for f, t, s in self._pairs(pid, self._values(eid))]
            names = [f for f, _ in items]
            unknown = set(values) - set(names)
            if unknown:
                raise ValueError(f"{p!r} has no field(s) {sorted(unknown)}")
            items = [(f, values.get(f, v)) for f, v in items]
        else:
            p = self._shape_for(source, set(values))
            missing = [f for f in p.fields if f not in values]
            if missing:
                raise ValueError(f"{p!r} also needs {missing}")
            items = [(f, values[f]) for f in p.fields]
        cls = self._resolve_kind(p.kind)
        return self._compose(cls, self._receptor_named(p.receptor), items)

    def _shape_for(self, kind: type | str, names: set) -> Pathway:
        kname = kind_name(kind) if isinstance(kind, type) else kind
        fits = [p for p in self.pathways(kname)
                if p.fields is not None and set(p.fields) == names]
        fits = fits or [p for p in self.pathways(kname)
                        if p.fields is not None and names <= set(p.fields)]
        if not fits:
            raise CannotRecall(f"no learned shape of {kname} takes {sorted(names)}")

        def used(p: Pathway) -> int:
            store = self._stores.get(p.id)
            return store.live if store else 0

        return max(fits, key=lambda p: (used(p), -p.id))

    # ------------------------------------------------- partial-cue recall
    def complete(
        self,
        cue: Mapping | Iterable[tuple[Hashable, Any]] | None = None,
        /,
        *,
        kind: type | str | None = None,
        top: int | None = 5,
        strict: bool = False,
        ordered: bool = False,
        min_strength: float = 0.0,
        **fields: Any,
    ) -> list[Recollection]:
        """Pattern completion: find the records a few remembered fields point to.

        A dotted field such as ``"owner.name"`` reaches into nested records,
        and a value may be an :class:`EngramRef`. Rare values weigh more than
        common ones. Results are sorted by how much of the cue matched, then
        by strength, then newest first. Cues match current versions only.

        Args:
            strict: only return records that match every cue.
            ordered: only fields that fired in the same order as the cue count.
            kind: only return records of this class.
        """
        if cue is None:
            pairs: list[tuple[Hashable, Any]] = []
        elif isinstance(cue, Mapping):
            pairs = list(cue.items())
        else:
            pairs = [tuple(p) for p in cue]  # type: ignore[misc]
        pairs.extend(fields.items())
        kname = None
        if kind is not None:
            kname = kind_name(kind) if isinstance(kind, type) else kind
        now = self.clock()

        hits: dict[int, dict[int, tuple[float, int]]] = defaultdict(dict)
        total = 0.0
        if not pairs:
            if kname is None:
                raise ValueError("give at least one cue or a kind")
            for eid in self._live():
                hits[eid] = {}
        if strict and pairs and not ordered:
            return self._complete_strict(pairs, kname, top, min_strength, now)
        for i, (field, value) in enumerate(pairs):
            weight, keys = self._cue(field, value)
            total += weight
            for key, found in keys:
                for eid in found:
                    hits[eid][i] = (weight, self._position(eid, key) if ordered else 0)

        results = []
        for eid, matches in hits.items():
            if kname is not None and self._pathways[self._pid[eid]].kind != kname:
                continue
            strength = self._strength(eid, now)
            if strength < min_strength:
                continue
            if ordered and matches:
                matches = _in_order(matches)
            if strict and len(matches) < len(pairs):
                continue
            got = sum(w for w, _ in matches.values())
            score = 1.0 if total == 0 else got / total
            matched = tuple(pairs[i][0] for i in sorted(matches))
            results.append(Recollection(EngramRef(eid), score, strength, matched, self))
        results.sort(key=lambda r: (-r.score, -r.strength, -r.ref.id))
        return results if top is None else results[:top]

    def _position(self, eid: int, key: tuple) -> int:
        for pos, pr in enumerate(self._pairs(self._pid[eid], self._values(eid))):
            if self._ikey(*pr) == key:
                return pos
        return -1

    def _cue(self, field: Hashable, value: Any) -> tuple[float, list[tuple]]:
        """How much one cue weighs, and the (index key, matching records)
        pairs it activates."""
        if isinstance(value, EngramRef):
            tag, stored = REF, value.id
        elif is_leaf(value):
            tag, stored = to_text(value)
        else:
            return self._idf(0), []
        key = self._ikey(field, tag, stored)
        found = self._matches(key)
        if found:
            return self._idf(len(found)), [(key, found)]
        if isinstance(field, str) and "." in field:
            head, rest = field.split(".", 1)
            weight, inner = self._cue(rest, value)
            children = {eid for _, f in inner for eid in f}
            keys = [self._ikey(head, REF, c) for c in children]
            return weight, [(k, self._matches(k)) for k in keys]
        return self._idf(0), []  # nothing matches; still part of the cue

    def _maps(self, key: tuple) -> dict[int, Bitmap]:
        """Rows, per shape, whose current values contain this index key."""
        fkey, tag, stored = key
        out: dict[int, Bitmap] = {}
        for pid, pos in self._columns(fkey, tag):
            store = self._stores.get(pid)
            if store is None:
                continue
            rows = store.bitmap(pos, stored)
            if rows:
                out[pid] = out[pid] | rows if pid in out else rows
        return out

    def _cue_maps(self, field: Hashable, value: Any) -> tuple[float, dict[int, Bitmap]]:
        """Like :meth:`_cue`, as row bitmaps per shape instead of record sets."""
        if isinstance(value, EngramRef):
            tag, stored = REF, value.id
        elif is_leaf(value):
            tag, stored = to_text(value)
        else:
            return self._idf(0), {}
        maps = self._maps(self._ikey(field, tag, stored))
        if maps:
            return self._idf(sum(len(m) for m in maps.values())), maps
        if isinstance(field, str) and "." in field:
            head, rest = field.split(".", 1)
            weight, inner = self._cue_maps(rest, value)
            acc: dict[int, list] = defaultdict(list)
            for pid, rows in inner.items():
                eids = self._stores[pid].eids
                for row in rows:
                    for opid, m in self._maps(self._ikey(head, REF, eids[row])).items():
                        acc[opid].append(m)
            return weight, {pid: union(ms) for pid, ms in acc.items()}
        return self._idf(0), {}

    def _complete_strict(self, pairs: list, kname: str | None, top: int | None,
                         min_strength: float, now: float) -> list[Recollection]:
        """Strict cues: AND the row bitmaps of every cue, shape by shape."""
        found: dict[int, Bitmap] | None = None
        for field, value in pairs:
            _, maps = self._cue_maps(field, value)
            if found is None:
                found = maps
            else:
                found = {pid: rows & maps[pid] for pid, rows in found.items() if pid in maps}
                found = {pid: rows for pid, rows in found.items() if rows}
            if not found:
                return []
        matched = tuple(f for f, _ in pairs)
        results = []
        for pid, rows in found.items():
            if kname is not None and self._pathways[pid].kind != kname:
                continue
            eids = self._stores[pid].eids
            for row in rows:
                eid = eids[row]
                strength = self._strength(eid, now)
                if strength >= min_strength:
                    results.append(Recollection(EngramRef(eid), 1.0, strength, matched, self))
        results.sort(key=lambda r: (-r.strength, -r.ref.id))
        return results if top is None else results[:top]

    # ------------------------------------------------- field searches
    _ORDERED = {"int": "num", "float": "num", "str": "str", "date": "date",
                "datetime": "datetime", "time": "time"}

    def find(self, kind: type | str | None = None, /, *, limit: int | None = None,
             **conditions: Any) -> list[EngramRef]:
        """Every record whose current version meets all the conditions.

        ``find(Dog, breed="pitbull", age__gt=3)`` or, the same,
        ``find(Dog, breed="pitbull", age=gt(3))``. A condition is a value
        (equal), a range (``gt``, ``ge``, ``lt``, ``le``, ``between``, or the
        suffixes ``__gt``, ``__ge``, ``__lt``, ``__le``, ``__between``) or
        ``one_of(...)`` / ``__in``. Dotted names reach into nested records:
        ``find(Dog, owner__name="Ada")`` is written ``**{"owner.name": "Ada"}``.

        The planner estimates how many records each condition keeps, starts
        from the rarest, and checks the rest with bitmap ANDs (or row by row
        once only a few candidates are left). Results are oldest first.
        """
        kname = None if kind is None else (kind_name(kind) if isinstance(kind, type) else kind)
        conds = [_parse_condition(name, value) for name, value in conditions.items()]
        if not conds and kname is None:
            raise ValueError("give at least one condition or a kind")
        found = self._find(kname, conds)
        found.sort()
        if limit is not None:
            found = found[:limit]
        return list(map(EngramRef, found))

    def count(self, kind: type | str | None = None, /, **conditions: Any) -> int:
        """How many records :meth:`find` would return."""
        kname = None if kind is None else (kind_name(kind) if isinstance(kind, type) else kind)
        conds = [_parse_condition(name, value) for name, value in conditions.items()]
        return len(self._find(kname, conds))

    def explain(self, kind: type | str | None = None, /, **conditions: Any) -> list[str]:
        """The plan :meth:`find` follows: per shape, conditions rarest first
        with their estimated matches."""
        kname = None if kind is None else (kind_name(kind) if isinstance(kind, type) else kind)
        conds = [_parse_condition(name, value) for name, value in conditions.items()]
        lines = []
        for pid, steps in self._plans(kname, conds):
            order = ", then ".join(f"{name} {cond!r} (~{n})" for n, name, cond, _ in steps)
            lines.append(f"{self._pathways[pid]!r}: {order or 'every record'}")
        return lines

    def _find(self, kname: str | None, conds: list[tuple[str, Condition]]) -> list[int]:
        out: list[int] = []
        for pid, steps in self._plans(kname, conds):
            store = self._stores[pid]
            if not steps:
                rows = store.live_rows()
            elif steps[0][0] == 0:
                continue
            else:
                rows = self._rows_for(store, steps[0])
                cheap = _bits.BACKEND == "roaring"
                for step in steps[1:]:
                    # Few candidates left: check their values rather than build
                    # this condition's whole row set. A range's row set is
                    # built fresh each time, so it is worth it sooner.
                    n = len(rows)
                    ranged = any(t[0] == "range" for _, t in step[3])
                    if (type(rows) is list or n <= SMALL
                            or ((ranged or not cheap) and n * 4 < step[0])):
                        rows = [r for r in rows if self._row_meets(store, r, step)]
                    else:
                        rows = rows & self._rows_for(store, step)
                    if not rows:
                        break
            out.extend(map(store.eids.__getitem__, rows))
        return out

    def _plans(self, kname: str | None, conds: list[tuple[str, Condition]]) -> Iterator[tuple]:
        """(shape, steps) for every shape that can meet the conditions, each
        step (estimate, field, condition, [(position, stored test)])."""
        resolved = [(name, self._resolve_condition(name, cond)) for name, cond in conds]
        for pid, p in self._pathways.items():
            if kname is not None and p.kind != kname:
                continue
            store = self._stores.get(pid)
            if store is None or not store.live:
                continue
            steps = []
            for (name, cond), (_, rc) in zip(conds, resolved):
                where = self._condition_columns(p, name, rc)
                if not where:
                    break
                n = sum(self._estimate(store, pos, test) for pos, test in where)
                steps.append((n, name, cond, where))
            else:
                steps.sort(key=lambda s: s[0])
                yield pid, steps

    def _resolve_condition(self, name: str, cond: Condition) -> tuple:
        """A condition in stored form: ("eq", [(tag, stored)...]) or
        ("range", family, lo, hi, lo_inc, hi_inc). Dotted names become the
        set of nested records that meet the inner condition."""
        if isinstance(name, str) and "." in name and not any(
                p.fields is not None and name in p.fields for p in self._pathways.values()):
            head, rest = name.split(".", 1)
            inner = self._find(None, [(rest, cond)])
            return ("eq", [(REF, e) for e in inner], head)
        if cond.op in ("eq", "in"):
            vals = (cond.value,) if cond.op == "eq" else cond.value
            out = []
            for v in vals:
                if isinstance(v, EngramRef):
                    out.append((REF, v.id))
                elif is_leaf(v):
                    out.append(to_text(v))
                else:
                    raise TypeError(f"find compares simple values or EngramRefs, not {v!r}")
            return ("eq", out, name)
        families = set()
        bounds = []
        for b in (cond.lo, cond.hi):
            if b is None:
                bounds.append(None)
                continue
            if isinstance(b, bool) or not is_leaf(b):
                raise TypeError(f"cannot order by {b!r}")
            tag, stored = to_text(b)
            fam = self._ORDERED.get(tag)
            if fam is None:
                raise TypeError(f"{type(b).__name__} values have no order to search by")
            families.add(fam)
            bounds.append(stored)
        if len(families) > 1:
            raise TypeError("a range's two ends must be the same kind of value")
        fam = families.pop() if families else None
        return ("range", fam, bounds[0], bounds[1], cond.lo_inc, cond.hi_inc, name)

    def _condition_columns(self, p: Pathway, name: str, rc: tuple) -> list[tuple]:
        """[(position, test)] of the columns of shape ``p`` the condition applies to."""
        field = rc[-1]
        fkey = _fkey(field)
        if p.fields is not None:
            positions = [i for i, f in enumerate(p.fields) if _fkey(f) == fkey]
        elif p.variadic == "member" and fkey == _fkey(MEMBER):
            positions = list(range(len(p.types)))
        elif fkey[0] is int and 0 <= fkey[1] < len(p.types):
            positions = [fkey[1]]
        else:
            positions = []
        out = []
        for i in positions:
            tag = p.types[i]
            if rc[0] == "eq":
                vals = [s for t, s in rc[1] if t == tag]
                if vals or not rc[1]:
                    out.append((i, ("eq", vals)))
            else:
                fam = self._ORDERED.get(tag)
                if fam is not None and (rc[1] is None or rc[1] == fam):
                    out.append((i, ("range",) + rc[2:6]))
        if not out and positions and rc[0] == "eq":
            out = [(positions[0], ("eq", []))]  # field exists, value never stored
        return out

    @staticmethod
    def _estimate(store: Store, pos: int, test: tuple) -> int:
        if test[0] == "eq":
            return sum(store.count(pos, v) for v in test[1])
        return store.range_count(pos, *test[1:])

    @staticmethod
    def _rows_for(store: Store, step: tuple) -> Bitmap:
        maps = []
        for pos, test in step[3]:
            if test[0] == "eq":
                maps.append(store.among(pos, test[1]))
            else:
                maps.append(store.range(pos, *test[1:]))
        return union(maps)

    @staticmethod
    def _row_meets(store: Store, row: int, step: tuple) -> bool:
        for pos, test in step[3]:
            col = store.cols[pos]
            v = col.values[col.codes[row]]
            if test[0] == "eq":
                k = _vkey(v)
                if any(_vkey(t) == k for t in test[1]):
                    return True
            else:
                lo, hi, lo_inc, hi_inc = test[1:]
                if ((lo is None or (v >= lo if lo_inc else v > lo))
                        and (hi is None or (v <= hi if hi_inc else v < hi))):
                    return True
        return False

    def remember(self, cue: Mapping | Iterable | None = None, /, **kw: Any) -> Any:
        """Recall the best match for a partial cue, or None if nothing fits."""
        kw["top"] = 1
        found = self.complete(cue, **kw)
        if not found or found[0].score == 0:
            return None
        return found[0].recall()

    # ----------------------------------------------------------- association
    @contextmanager
    def episode(self) -> Iterator[None]:
        """Memories recorded, recalled or updated together in here get linked."""
        outer = self._episode
        self._episode = []
        try:
            yield
        finally:
            self._episode = outer

    def _activate(self, eid: int) -> None:
        if self._episode is None:
            return
        for other in set(self._episode):
            if other != eid:
                self._link(eid, other, self.hebbian_rate)
        self._episode.append(eid)

    def _link(self, a: int, b: int, w: float) -> None:
        self._links[a][b] = self._links[a].get(b, 0.0) + w
        self._links[b][a] = self._links[b].get(a, 0.0) + w
        if self._dirty is not None:
            self._dirty.update((a, b))

    def associate(self, a: EngramRef | int, b: EngramRef | int, weight: float = 1.0) -> None:
        """Link two memories directly."""
        self._link(self._eid(a), self._eid(b), weight)

    def associations(self, ref: EngramRef | int, *, top: int | None = 5) -> list[Association]:
        """Memories related to this one, by links and by shared field values."""
        eid = self._eid(ref)
        mine = {self._ikey(*pr) for pr in self._pairs(self._pid[eid], self._values(eid))}
        found = {k: self._matches(k) for k in mine}
        df = {k: len(v) for k, v in found.items()}
        candidates: set[int] = set(self._links.get(eid, {}))
        room = RELATED_SCAN
        for k in sorted(found, key=lambda k: df[k]):  # rarest values first: they say the most
            if df[k] > room:
                break  # a value this common (a kind most notes share) says little about this one
            candidates |= found[k]
            room -= df[k]
        candidates.discard(eid)
        out = []
        for other in candidates:
            theirs = {self._ikey(*pr) for pr in self._pairs(self._pid[other], self._values(other))}
            for k in theirs - df.keys():
                df[k] = len(self._matches(k))
            shared = sum(self._idf(df[k]) for k in mine & theirs)
            union = sum(self._idf(df[k]) for k in mine | theirs)
            sim = shared / union if union else 0.0
            linked = self._links.get(eid, {}).get(other, 0.0)
            out.append(Association(EngramRef(other), linked + sim, linked, sim))
        out.sort(key=lambda a: (-a.weight, -a.ref.id))
        return out if top is None else out[:top]

    def contexts(self, ref: EngramRef | int) -> list[EngramRef]:
        """The records this one is part of, now or in an older version."""
        eid = self._eid(ref)
        return [EngramRef(p) for p in sorted(self._parents.get(eid, ())) if p != eid]

    # ------------------------------------------------------------ forgetting
    def forget(self, ref: EngramRef | int, *, cascade: bool = True) -> list[EngramRef]:
        """Remove a record and its history. Returns every record removed.

        Learned shapes are kept: forgetting Rex does not forget what a Dog is.
        A record that is part of another one (now, or in its history) cannot
        be forgotten alone. With ``cascade`` (the default), nested records that
        are no longer part of anything, and were never encoded directly, go too.
        """
        eid = self._eid(ref)
        if self.contexts(eid):
            raise MemoryInUse(f"{EngramRef(eid)} is part of {self.contexts(eid)}")
        removed = [EngramRef(eid)]
        children = self._drop(eid)
        if cascade:
            while children:
                cid = children.pop()
                if not self._flags[cid] & LIVE or self._flags[cid] & ROOT or self.contexts(cid):
                    continue
                removed.append(EngramRef(cid))
                children |= self._drop(cid)
        return removed

    def _drop(self, eid: int) -> set[int]:
        self._wgen += 1
        if self._changed is not None:
            self._changed.append(eid)
        self._cache.pop(eid, None)
        children = set(self._refs(eid))
        for child in children:
            self._parents.get(child, set()).discard(eid)
        self._history.pop(eid, None)
        self._stores[self._pid[eid]].kill(self._row[eid])
        others = self._links.pop(eid, {})
        for other in others:
            self._links[other].pop(eid, None)
        self._parents.pop(eid, None)
        self._flags[eid] = 0
        self._count -= 1
        if self._dirty is not None:
            self._dirty.add(eid)
            self._dirty.update(others)
            self._pdirty.update(children)
            self._pdirty.add(eid)
        return children

    def consolidate(self, prune_below: float) -> list[EngramRef]:
        """Forget records whose strength has faded below a threshold.

        Records that are part of a surviving record are kept.
        """
        removed: list[EngramRef] = []
        now = self.clock()
        changed = True
        while changed:
            changed = False
            for eid in list(self._live()):
                if (not self._flags[eid] & LIVE or self._strength(eid, now) >= prune_below
                        or self.contexts(eid)):
                    continue
                removed.extend(self.forget(eid, cascade=False))
                changed = True
        return removed

    # ----------------------------------------------------------- inspection
    def memories(self, kind: type | str | None = None) -> list[EngramRef]:
        """Every record that was encoded directly (not only as a part)."""
        kname = None if kind is None else (kind_name(kind) if isinstance(kind, type) else kind)
        return [EngramRef(eid) for eid in self._live() if self._flags[eid] & ROOT
                and (kname is None or self._pathways[self._pid[eid]].kind == kname)]

    def ids_where(self, kind: type | str, field: str, test: Callable[[Any], bool]) -> list[int]:
        """Ids of the records of ``kind`` (remembered directly) whose
        ``field`` holds a stored value that passes ``test``. Each distinct
        value is tested once, not each record, so a test over a field with
        few values (tags, a status) is quick however many records there are."""
        kname = kind_name(kind) if isinstance(kind, type) else kind
        fkey = _fkey(field)
        out: list[int] = []
        for pid, p in self._pathways.items():
            store = self._stores.get(pid)
            if p.kind != kname or p.fields is None or store is None or not store.live:
                continue
            for pos, f in enumerate(p.fields):
                if _fkey(f) != fkey:
                    continue
                col = store.cols[pos]
                values = col.values
                for code in list(col.lookup.values()):
                    if test(values[code]):
                        out.extend(store.eids_with(pos, values[code]))
        flags, want = self._flags, LIVE | ROOT
        return sorted({e for e in out if flags[e] & want == want})

    def memory_ids(self, kind: type | str | None = None) -> list[int]:
        """The ids of :meth:`memories`, found without building a ref for each."""
        want = LIVE | ROOT
        table = bytes((1 if f & want == want else 0) for f in range(256))
        ids = compress(range(len(self._flags)), self._flags.tobytes().translate(table))
        if kind is None:
            return list(ids)
        kname = kind_name(kind) if isinstance(kind, type) else kind
        pids = {i for i, p in self._pathways.items() if p.kind == kname}
        if len(pids) == len(self._pathways):
            return list(ids)
        pid = self._pid
        return [eid for eid in ids if pid[eid] in pids]

    def engram(self, ref: EngramRef | int) -> Engram:
        """A snapshot of one record's stored values and facts."""
        eid = self._eid(ref)
        f = self._flags[eid]
        return Engram(eid, self._pid[eid], self._values(eid), self._str[eid], self._enc[eid],
                      self._touch[eid], self._recalls[eid], self._encodings[eid],
                      bool(f & ROOT), bool(f & CYCLIC), len(self._changes(eid)) + 1)

    def stats(self) -> dict[str, Any]:
        return {
            "engrams": self._count,
            "memories": sum(1 for eid in self._live() if self._flags[eid] & ROOT),
            "pathways": len(self._pathways),
            "values": sum(s.live * len(s.cols) for s in self._stores.values()),
            "updates": sum(len(h) if type(h) is list else 1 for h in self._history.values()),
            "indexed": self._indexed,
            "index_bytes": sum(c.nbytes() for st in self._stores.values() for c in st.cols),
            "backends": backends(),
        }

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        s = self.stats()
        return f"<Cortex {s['engrams']} records, {s['pathways']} shapes>"

    # -------------------------------------------------------------- branches
    def fork(self) -> "Cortex":
        """A branch: an independent copy to change freely, then compare with
        :meth:`diff` and bring back with :meth:`merge`.

        The fork point costs almost nothing to keep: it is how many versions
        each memory had, and time travel can rebuild any of them.
        """
        new = self._clone()
        new._base = _Base(
            parent=self._token,
            next_engram=self._next_engram,
            next_pathway=self._next_pathway,
            live=bytes(f & LIVE for f in self._flags),
            versions={eid: len(self._changes(eid)) for eid in self._history},
        )
        return new

    def _clone(self) -> "Cortex":
        new = Cortex.__new__(Cortex)
        d = self.__dict__.copy()
        for name in ("_pid", "_row", "_str", "_enc", "_touch", "_recalls", "_encodings", "_flags"):
            d[name] = array(getattr(self, name).typecode, getattr(self, name))
        d["_history"] = {e: list(h) if type(h) is list else h for e, h in self._history.items()}
        d["_parents"] = defaultdict(set, {k: set(v) for k, v in self._parents.items()})
        d["_links"] = defaultdict(dict, {k: dict(v) for k, v in self._links.items()})
        d["_pathways"] = dict(self._pathways)
        d["_pathway_ids"] = dict(self._pathway_ids)
        d["_stores"] = {pid: st.clone() for pid, st in self._stores.items()}
        d["_receptors"] = list(self._receptors)
        d["_kinds"] = dict(self._kinds)
        d["_where"], d["_refpos"] = {}, {}
        d["_episode"], d["_base"] = None, None
        d["_frozen"] = None  # a branch's owner says what it pins
        d["_changed"] = None
        d["_disk"] = d["_dirty"] = d["_pdirty"] = None
        d["_hnew"] = {}
        d["_token"] = uuid.uuid4().hex
        new.__dict__.update(d)
        new._reset_caches()
        return new

    def _since(self, base: "_Base") -> tuple[list[int], list[int], list[int]]:
        """(added, removed, changed) record ids on this side since the fork."""
        flags, live = self._flags, base.live
        added = [e for e in range(base.next_engram, len(flags)) if flags[e] & LIVE]
        removed, changed = [], []
        for e in range(1, base.next_engram):
            if not live[e]:
                continue
            if not flags[e] & LIVE:
                removed.append(e)
            elif len(self._changes(e)) > base.versions.get(e, 0):
                if self._state(e) != self._state(e, base.versions.get(e, 0) + 1):
                    changed.append(e)
        return added, removed, changed

    def diff(self, branch: "Cortex | None" = None) -> Diff:
        """What changed on a branch since it was forked: ``branch.diff()``,
        or ``cx.diff(branch)`` for a branch of ``cx``. Nested records are
        listed on their own."""
        side = self if branch is None else branch
        base = side._base
        if base is None or (branch is not None and base.parent != self._token):
            raise ValueError("diff compares a branch with the store it was forked from")
        added, removed, changed = side._since(base)
        out = {}
        for e in changed:
            before = side._fields(*side._state(e, base.versions.get(e, 0) + 1)[:2])
            after = side._fields(*side._state(e)[:2])
            out[EngramRef(e)] = {f: (before.get(f), after.get(f))
                                 for f in {*before, *after} if before.get(f) != after.get(f)}
        return Diff([EngramRef(e) for e in added], [EngramRef(e) for e in removed], out)

    def _fields(self, pid: int, values: tuple) -> dict:
        p = self._pathways[pid]
        names = p.fields if p.fields is not None else range(len(values))
        return {f: (EngramRef(v) if t == REF else from_text(t, v))
                for f, t, v in zip(names, p.types, values)}

    def merge(self, branch: "Cortex", *, prefer: str | None = None) -> Diff:
        """Bring a branch's changes back into the store it was forked from.

        Records changed on only one side take that side's version. When both
        sides changed the same record, fields are merged one by one; the same
        field changed differently on both sides is a conflict. Changing a
        record on one side that the other side forgot is a conflict too.
        Conflicts raise :class:`MergeConflict` and change nothing, unless
        ``prefer`` is "ours" (keep this store's) or "theirs" (take the
        branch's). A record forgotten here stays forgotten.

        Records added on the branch get new ids here (the returned Diff lists
        them). Each merged record gets one new version; strengths and links
        stay as they are on this side.
        """
        base = branch._base
        if base is None or base.parent != self._token:
            raise ValueError("merge takes a branch forked from this store")
        if base.merged:
            raise ValueError("this branch was already merged; fork again")
        if prefer not in (None, "ours", "theirs"):
            raise ValueError("prefer is None, 'ours' or 'theirs'")
        added, removed, changed = branch._since(base)
        _, our_removed, our_changed = self._since(base)
        our_changed_set = set(our_changed)
        conflicts: list[tuple] = []
        pidmap: dict[int, int] = {}

        def map_pid(pid: int) -> int:
            if pid < base.next_pathway:
                return pid
            if pid not in pidmap:
                p = branch._pathways[pid]
                pidmap[pid] = self._pathway(p.kind, self._receptor_named(p.receptor),
                                            p.fields, p.types).id
            return pidmap[pid]

        idmap: dict[int, int] = {}
        nxt = self._next_engram
        for e in added:
            idmap[e] = nxt
            nxt += 1

        def theirs(e: int, version: int | None = None) -> tuple:
            pid, values, cyc = branch._state(e, version)
            types = branch._pathways[pid].types
            values = tuple(idmap.get(v, v) if t == REF else v for t, v in zip(types, values))
            return map_pid(pid), values, cyc

        def same(a: Any, b: Any) -> bool:
            return a is b or (type(a) is type(b) and a == b and _vkey(a) == _vkey(b))

        updates: list[tuple] = []
        for e in changed:
            bv = base.versions.get(e, 0) + 1
            b, t = theirs(e, bv), theirs(e)
            if not self._flags[e] & LIVE:
                if prefer is None:
                    conflicts.append((EngramRef(e), None, "forgotten", "changed"))
                continue
            if e not in our_changed_set:
                updates.append((e, t))
                continue
            o = self._state(e)
            if o[0] == t[0] == b[0]:
                merged, clash = list(o[1]), []
                for i, (bb, tt, oo) in enumerate(zip(b[1], t[1], o[1])):
                    if same(tt, bb) or same(tt, oo):
                        continue
                    if same(oo, bb):
                        merged[i] = tt
                    else:
                        clash.append(i)
                        if prefer == "theirs":
                            merged[i] = tt
                if clash and prefer is None:
                    p = self._pathways[o[0]]
                    conflicts += [(EngramRef(e), p.field_at(i), o[1][i], t[1][i]) for i in clash]
                updates.append((e, (o[0], tuple(merged), t[2] if prefer == "theirs" else o[2])))
            elif o == b:
                updates.append((e, t))
            elif o != t:
                if prefer is None:
                    conflicts.append((EngramRef(e), None, "changed", "changed"))
                elif prefer == "theirs":
                    updates.append((e, t))
        drops = []
        for e in removed:
            if not self._flags[e] & LIVE:
                continue
            if e in our_changed_set and prefer != "theirs":
                if prefer is None:
                    conflicts.append((EngramRef(e), None, "changed", "forgotten"))
                continue
            drops.append(e)
        new_ids = set(idmap.values())
        gone = set(drops)

        def dangling(pid: int, values: tuple) -> list[int]:
            types = self._pathways[pid].types
            return [v for t, v in zip(types, values) if t == REF and v not in new_ids
                    and (not self._flags[v] & LIVE or v in gone)]

        to_add = []
        for e in added:
            t = theirs(e)
            if dangling(t[0], t[1]):
                conflicts.append((EngramRef(e), None, "points at a forgotten memory", "added"))
            to_add.append((e, t))
        kept = []
        for e, t in updates:
            if dangling(t[0], t[1]):
                if prefer is None:
                    conflicts.append((EngramRef(e), None, "points at a forgotten memory", "changed"))
                continue
            kept.append((e, t))
        updates = kept
        if conflicts:
            raise MergeConflict(conflicts)

        now = self.clock()
        for e, (pid, values, cyc) in to_add:  # new records first, so updates can point at them
            new = idmap[e]
            self._next_engram = max(self._next_engram, new + 1)
            self._insert(new, pid, values, branch._enc[e], cyc)
            self._str[new], self._touch[new] = branch._str[e], branch._touch[e]
            self._recalls[new], self._encodings[new] = branch._recalls[e], branch._encodings[e]
            self._flags[new] |= branch._flags[e] & ROOT
        changes = {}
        for e, (pid, values, cyc) in updates:
            before = self._fields(*self._state(e)[:2])
            self._apply(e, pid, values, cyc, now)
            after = self._fields(*self._state(e)[:2])
            changes[EngramRef(e)] = {f: (before.get(f), after.get(f))
                                     for f in {*before, *after} if before.get(f) != after.get(f)}
        dropped = []
        for e in sorted(drops, reverse=True):
            if self._flags[e] & LIVE and not self.contexts(e):
                self._drop(e)
                dropped.append(EngramRef(e))
        self._where.clear()
        base.merged = True
        return Diff([EngramRef(idmap[e]) for e in added], dropped,
                    {r: c for r, c in changes.items() if c})

    # ------------------------------------------------------------ files
    @classmethod
    def open(cls, path: str, **settings: Any) -> "Cortex":
        """Open a store saved with :meth:`save`, or start one that will save
        there. Opening maps the file instead of reading it: the packed
        columns are used straight from the file, and each column's values
        are read the first time something needs them. ``settings`` (such as
        ``clock`` or ``receptors``) replace the saved ones."""
        from . import _disk
        return _disk.open_cortex(cls, path, settings)

    def save(self, path: str | None = None, *, compact: bool = False) -> None:
        """Write this store to a file.

        The first save writes a full snapshot. Later saves to the same file
        only append what changed since (new records, changed fields, strength
        and history), so saving stays cheap however large the store gets.
        ``compact=True`` rewrites the file as one snapshot without dead rows.
        """
        from . import _disk
        _disk.save_cortex(self, path, compact)

    def close(self) -> None:
        """Stop saving to the file (call :meth:`save` first to keep changes)."""
        self._disk = self._dirty = self._pdirty = None

    def __enter__(self) -> "Cortex":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _compact(self) -> None:
        """Pack dead rows away in memory and renumber rows."""
        for pid, store in list(self._stores.items()):
            if store.live == len(store.eids):
                continue
            store.thaw()
            eids, cols, _ = store.packed()
            new = self._stores[pid] = Store.unpack(eids, cols, self._indexed)
            for row, eid in enumerate(new.eids):
                self._row[eid] = row

    def __getstate__(self) -> dict:
        """Save shapes, packed records, history and links. Dead rows and
        unused dictionary entries are packed away; the row lists, the column
        lookups and the parent links are rebuilt on load."""
        state = self.__dict__.copy()
        state["_episode"] = None
        state.pop("_frozen", None)
        state["_disk"] = state["_dirty"] = state["_pdirty"] = None
        state["_hnew"] = {}
        state["_kinds"] = {}  # classes are found again by name
        state["_where"] = {}
        state["_refpos"] = {}
        for name in ("_cache", "_rplans", "_rtypes", "_wgen", "_cache_mode", "_changed"):
            state.pop(name, None)
        state["_links"] = dict(self._links)
        del state["_parents"]
        del state["_pid"], state["_row"]  # both follow from where each record is packed
        state["_stores"] = {pid: store.packed()[:2] for pid, store in self._stores.items()}
        return state

    def __setstate__(self, state: dict) -> None:
        stores = state.pop("_stores")
        for name, default in (("_token", None), ("_base", None), ("_disk", None),
                              ("_dirty", None), ("_pdirty", None), ("_hnew", {})):
            state.setdefault(name, default)
        state["_token"] = state["_token"] or uuid.uuid4().hex
        state["_links"] = defaultdict(dict, state["_links"])
        self.__dict__.update(state)
        self._reset_caches()
        self._stores = {pid: Store.unpack(eids, cols, self._indexed)
                        for pid, (eids, cols) in stores.items()}
        n = len(self._flags)
        self._pid, self._row = array("I", [0]) * n, array("I", [0]) * n
        for pid, store in self._stores.items():
            for row, eid in enumerate(store.eids):
                self._pid[eid], self._row[eid] = pid, row
        self._parents = defaultdict(set)
        for eid in self._live():
            for child in self._refs(eid):
                self._parents[child].add(eid)

_PLAIN = frozenset(("str", "int", "float", "bool", "none"))
_BUILTIN_RECEPTORS = frozenset((ProtocolReceptor, DataclassReceptor, NamedTupleReceptor,
                                DictReceptor, ListReceptor, TupleReceptor, SetReceptor,
                                ObjectReceptor))  # stored as themselves


def _maker(cls: type, receptor: Receptor, p: "Pathway") -> Callable | None:
    """A function that builds the object straight from its decoded values,
    doing what ``receptor.construct`` would, or None when only the general
    path can (a receptor of the user's, or a constructor that cannot take
    every recorded field)."""
    kind = type(receptor)
    if kind is NamedTupleReceptor or kind is TupleReceptor or kind is ListReceptor:
        if kind is TupleReceptor:
            return tuple
        if kind is ListReceptor:
            return list
        return lambda values: cls(*values)
    if kind is SetReceptor:
        return cls
    if p.fields is None:
        return None
    fields = p.fields
    if kind is DictReceptor:
        return lambda values: dict(zip(fields, values))
    if kind is ProtocolReceptor:
        recall = getattr(cls, "__recall__", None)
        if recall is not None:
            return lambda values: recall(dict(zip(fields, values)))
    elif kind is DataclassReceptor:
        import dataclasses
        init = {f.name for f in dataclasses.fields(cls) if f.init}
        if not set(fields) <= init:
            return None
    elif kind is not ObjectReceptor:
        return None
    plan = _constructor_plan(cls)
    if plan is None:
        return None
    accepted, required = plan
    if not (set(fields) <= accepted and required <= set(fields)):
        return None
    name = cls.__qualname__
    try:
        import inspect
        params = list(inspect.signature(cls).parameters.values())
    except (TypeError, ValueError):  # pragma: no cover - plan above said it can bind
        return None
    P = inspect.Parameter
    positional = (len(params) >= len(fields)
                  and all(q.name == f and q.kind == P.POSITIONAL_OR_KEYWORD
                          for q, f in zip(params, fields)))

    if positional:
        def make(values: Any) -> Any:
            try:
                return cls(*values)
            except Exception as exc:
                raise CannotRecall(f"{name}(...) failed while recalling") from exc
    else:
        def make(values: Any) -> Any:
            try:
                return cls(**dict(zip(fields, values)))
            except Exception as exc:
                raise CannotRecall(f"{name}(...) failed while recalling") from exc
    return make


class _Base:
    """Where a branch was forked: enough to tell what changed since."""

    __slots__ = ("parent", "next_engram", "next_pathway", "live", "versions", "merged")

    def __init__(self, parent: str, next_engram: int, next_pathway: int,
                 live: bytes, versions: dict[int, int]) -> None:
        self.parent = parent
        self.next_engram = next_engram
        self.next_pathway = next_pathway
        self.live = live
        self.versions = versions
        self.merged = False

    def __getstate__(self) -> tuple:
        return (self.parent, self.next_engram, self.next_pathway, self.live,
                self.versions, self.merged)

    def __setstate__(self, state: tuple) -> None:
        (self.parent, self.next_engram, self.next_pathway, self.live,
         self.versions, self.merged) = state


def _in_order(matches: dict[int, tuple[float, int]]) -> dict[int, tuple[float, int]]:
    """Keep the heaviest set of cue matches whose positions follow cue order."""
    items = sorted(matches.items())  # by cue index
    best = [w for _, (w, _) in items]
    prev = [-1] * len(items)
    for j in range(len(items)):
        for i in range(j):
            if items[i][1][1] < items[j][1][1] and best[i] + items[j][1][0] > best[j]:
                best[j] = best[i] + items[j][1][0]
                prev[j] = i
    j = max(range(len(items)), key=best.__getitem__)
    keep = {}
    while j != -1:
        keep[items[j][0]] = items[j][1]
        j = prev[j]
    return keep
