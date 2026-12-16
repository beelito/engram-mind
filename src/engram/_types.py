"""Small value types shared by the rest of the package."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable

#: Field name of the first firing in every engram: the object's kind.
KIND = "__kind__"
#: Field name used for each element of a set or frozenset.
MEMBER = "∈"  # the "element of" sign


class EngramError(Exception):
    """Base class for every error raised by engram."""


class CannotSense(EngramError, TypeError):
    """The object exposes nothing engram knows how to sense."""


class CannotRecall(EngramError):
    """A stored memory could not be rebuilt into an object."""


class Forgotten(EngramError, KeyError):
    """The engram does not exist (never encoded, or forgotten)."""


class MergeConflict(EngramError):
    """Both stores changed the same field of the same memory differently,
    or one changed a memory the other forgot. ``conflicts`` lists
    (ref, field, ours, theirs); field is None for a whole memory."""

    def __init__(self, conflicts: list) -> None:
        self.conflicts = conflicts
        super().__init__(f"{len(conflicts)} conflicting change(s): {conflicts[:3]}")


class DamagedFile(EngramError, ValueError):
    """The file is not an engram file, or part of it is damaged. A save cut
    short by a crash is not damage: opening drops it and keeps every save
    that finished."""


class FileChanged(EngramError):
    """Another writer saved to the file since this store opened or last saved
    it. Saving now would lose that writer's work, so nothing was written: open
    the file again (or save to another path). :class:`engram.Mind` handles this
    for you."""


class MemoryInUse(EngramError):
    """The engram is part of another memory, so it cannot be forgotten alone."""


@dataclass(frozen=True, slots=True)
class EngramRef:
    """A handle to one stored memory. Cheap to keep, hash and compare."""

    id: int

    def __repr__(self) -> str:
        return f"Engram#{self.id}"


@dataclass(frozen=True, slots=True)
class Pathway:
    """The generic shape of a kind of object, learned once: ``Dog(breed, name)``.

    It knows the class (by name), how to rebuild it, the order its fields
    fire in, and the type of each field, so a record only needs the values.
    ``fields`` is None for variable-length shapes (lists, tuples, sets).
    """

    id: int
    kind: str  # "module:QualName", resolved by import when needed
    receptor: str
    fields: tuple | None
    types: tuple  # one type tag per value, e.g. ("str", "int", "ref")
    variadic: str | None = None  # "position" or "member" when fields is None

    def field_at(self, i: int) -> Hashable:
        if self.fields is not None:
            return self.fields[i]
        return MEMBER if self.variadic == "member" else i

    def fields_for(self, n: int) -> tuple:
        if self.fields is not None:
            return self.fields
        return tuple(self.field_at(i) for i in range(n))

    def __repr__(self) -> str:
        name = self.kind.rpartition(":")[2]
        inner = "*" if self.fields is None else ", ".join(map(str, self.fields))
        return f"Pathway#{self.id}({name}({inner}))"


@dataclass(frozen=True, slots=True)
class Firing:
    """One step of a replay: which field fired with which value.

    ``stored`` is what the record actually keeps (a str, int, float, bool
    or None), ``type`` its tag, and ``value`` what it turns back into (an
    EngramRef for a nested memory).
    """

    position: int
    field: Hashable
    value: Any
    stored: Any
    type: str


@dataclass(slots=True)
class Engram:
    """The memory of one specific object: which shape, and the values that
    fire through it, in order. The object itself is never kept.

    The cortex keeps these values packed in columns, so this is a snapshot
    made when you ask for it; changing it changes nothing stored."""

    id: int
    pathway: int
    values: tuple  # one str/int/float/bool/None per field; a nested memory is its id
    strength: float = 1.0
    encoded_at: float = 0.0
    touched_at: float = 0.0
    recalls: int = 0
    encodings: int = 1
    root: bool = False  # True if it was ever passed to encode() directly
    cyclic: bool = False
    versions: int = 1  # 1 + the number of updates kept in its history


@dataclass(frozen=True)
class Recollection:
    """A candidate memory returned by partial-cue recall."""

    ref: EngramRef
    score: float  # share of the cue's weight that matched, 0..1
    strength: float
    matched: tuple
    _cortex: Any = field(repr=False, compare=False, default=None)

    def recall(self) -> Any:
        """Rebuild the object (this counts as a recall and strengthens it)."""
        return self._cortex.recall(self.ref)


@dataclass(frozen=True)
class Version:
    """One version of a memory, as :meth:`Cortex.history` lists it.

    ``changed`` maps each field that this version set to its new value, and
    ``before`` maps the same fields (and any field that went away) to what
    they held in the previous version. Version 1 sets every field. A nested
    memory shows as its :class:`EngramRef`.
    """

    number: int
    at: float  # the cortex clock's time, in seconds
    changed: dict
    before: dict


@dataclass(frozen=True)
class Diff:
    """What changed on a branch since it was forked (see :meth:`Cortex.diff`).

    ``changed`` maps each changed memory to {field: (before, after)}. A
    memory added on the branch is listed under its id on the branch.
    """

    added: list
    removed: list
    changed: dict

    def __bool__(self) -> bool:
        return bool(self.added or self.removed or self.changed)


@dataclass(frozen=True)
class Association:
    """A memory related to another one."""

    ref: EngramRef
    weight: float  # linked + similarity
    linked: float  # Hebbian link strength (episodes, associate())
    similarity: float  # weighted overlap of shared neurons, 0..1
