"""Types used by the tests. Kept importable so pickling works."""
from __future__ import annotations

import enum
from collections import namedtuple
from dataclasses import dataclass, field


class Color(enum.Enum):
    RED = "red"
    BROWN = "brown"


@dataclass
class Dog:
    name: str
    color: str
    sound: str = "bark"


@dataclass
class Address:
    street: str
    city: str


@dataclass
class Person:
    name: str
    age: int
    home: Address | None = None
    pets: list = field(default_factory=list)


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(slots=True)
class Slotted:
    a: int
    b: str


class Plain:
    def __init__(self, title, tags):
        self.title = title
        self.tags = tags
        self.seen = 0


class PlainSlots:
    __slots__ = ("left", "right")

    def __init__(self, left, right):
        self.left = left
        self.right = right


class Node:
    def __init__(self, label):
        self.label = label
        self.next = None


class Secretive:
    """Only exposes what it chooses to (the protocol)."""

    def __init__(self, public, secret):
        self.public = public
        self.secret = secret

    def __senses__(self):
        return {"public": self.public}

    @classmethod
    def __recall__(cls, senses):
        return cls(senses["public"], secret="<not remembered>")


Pair = namedtuple("Pair", "first second")


@dataclass
class Validated:
    value: int
    calls: int = 0

    def __post_init__(self):
        self.calls += 1


@dataclass
class Pet:
    name: str
    breed: str
    age: int
    weight: float = 10.0
    owner: Person | None = None
