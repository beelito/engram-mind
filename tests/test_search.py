"""Field searches (find), range conditions, the planner and bitmap ANDs."""
import datetime
import random

import pytest

from engram import Cortex, between, gt, le, lt, one_of
from engram._bits import Bitmap
from models import Person, Pet

BREEDS = ["pitbull", "beagle", "collie", "pug", "husky"]


def shelter(brain, n=400, seed=7):
    rng = random.Random(seed)
    pets = [Pet(f"p{i}", rng.choice(BREEDS), rng.randint(0, 15), round(rng.uniform(2, 40), 1))
            for i in range(n)]
    return pets, [brain.encode(p) for p in pets]


def brute(pets, refs, test):
    return [r for p, r in zip(pets, refs) if test(p)]


@pytest.mark.parametrize("index", [True, False])
def test_equal_range_and_combined(index):
    brain = Cortex(index=index)
    pets, refs = shelter(brain)
    assert brain.find(Pet, breed="pitbull") == brute(pets, refs, lambda p: p.breed == "pitbull")
    assert brain.find(Pet, age__gt=3) == brute(pets, refs, lambda p: p.age > 3)
    assert brain.find(Pet, age=gt(3), breed="pitbull") == brute(
        pets, refs, lambda p: p.age > 3 and p.breed == "pitbull")
    assert brain.find(Pet, age=between(2, 4), weight__lt=10) == brute(
        pets, refs, lambda p: 2 <= p.age <= 4 and p.weight < 10)
    assert brain.find(Pet, breed=one_of("pug", "husky"), age=le(1)) == brute(
        pets, refs, lambda p: p.breed in ("pug", "husky") and p.age <= 1)
    assert brain.count(Pet, breed__in=["pug", "beagle"]) == sum(
        p.breed in ("pug", "beagle") for p in pets)


def test_random_conditions_match_a_plain_scan():
    brain = Cortex()
    pets, refs = shelter(brain, 600, seed=3)
    rng = random.Random(11)
    for _ in range(60):
        lo = rng.randint(0, 15)
        hi = lo + rng.randint(0, 6)
        w = rng.uniform(2, 40)
        breed = rng.choice(BREEDS)
        got = brain.find(Pet, age=between(lo, hi), weight__ge=w, breed=breed)
        assert got == brute(pets, refs,
                            lambda p: lo <= p.age <= hi and p.weight >= w and p.breed == breed)


def test_planner_starts_from_the_rarest_condition():
    brain = Cortex()
    shelter(brain)
    brain.encode(Pet("solo", "basenji", 3))
    (plan,) = brain.explain(Pet, age__gt=1, breed="basenji")
    assert plan.index("breed") < plan.index("age")
    assert "(~1)" in plan


def test_ranges_follow_updates_and_forgetting():
    brain = Cortex()
    a, b, c = (brain.encode(Pet(n, "pug", age)) for n, age in [("a", 1), ("b", 5), ("c", 9)])
    assert brain.find(Pet, age__gt=4) == [b, c]
    brain.update(a, age=7)
    assert brain.find(Pet, age__gt=4) == [a, b, c]
    brain.forget(b)
    assert brain.find(Pet, age__gt=4) == [a, c]
    d = brain.encode(Pet("d", "pug", 30))
    assert brain.find(Pet, age=gt(8)) == [c, d]
    assert brain.find(Pet, age=lt(0)) == []


def test_dotted_conditions_reach_nested_records():
    brain = Cortex()
    ada, bob = Person("Ada", 36), Person("Bob", 51)
    rex = brain.encode(Pet("Rex", "pitbull", 4, owner=ada))
    brain.encode(Pet("Max", "pitbull", 2, owner=bob))
    brain.encode(Pet("Ziggy", "pug", 8, owner=ada))
    assert brain.find(Pet, **{"owner.name": "Ada", "breed": "pitbull"}) == [rex]
    assert brain.count(Pet, **{"owner.age": gt(40)}) == 1


def test_no_kind_searches_every_shape_with_those_fields():
    brain = Cortex()
    pet = brain.encode(Pet("Rex", "pug", 4))
    person = brain.encode(Person("Rex", 40))
    assert brain.find(name="Rex") == [pet, person]
    assert brain.find(name="Rex", age__gt=10) == [person]
    assert brain.find(Pet, colour="red") == []  # no such field


def test_dates_and_strings_have_an_order():
    from dataclasses import make_dataclass
    brain = Cortex()
    days = [datetime.date(2026, 1, d) for d in (3, 9, 20)]
    refs = [brain.encode({"day": d, "who": w}) for d, w in zip(days, "abc")]
    assert brain.find(day__ge=datetime.date(2026, 1, 9)) == refs[1:]
    assert brain.find(who__lt="b") == refs[:1]
    with pytest.raises(TypeError):
        brain.find(day=gt(1 + 2j))


def test_strict_cues_use_bitmap_ands():
    brain = Cortex()
    pets, refs = shelter(brain, 500)
    loose = brain.complete({"breed": "pug", "age": 3}, top=None)
    strict = brain.complete({"breed": "pug", "age": 3}, top=None, strict=True)
    assert {r.ref for r in strict} == {r.ref for r in loose if r.score == 1.0}
    assert all(r.score == 1.0 for r in strict)
    assert {r.ref for r in strict} == set(brute(pets, refs, lambda p: p.breed == "pug" and p.age == 3))


def test_values_held_by_many_rows_keep_a_bitmap():
    brain = Cortex()
    shelter(brain, 300)
    (store,) = [s for s in brain._stores.values() if s.live == 300]
    breed = store.cols[1]
    assert all(isinstance(b, Bitmap) for b in breed.bits.values())
    assert sum(len(b) for b in breed.bits.values()) == 300
    assert brain.stats()["index_bytes"] >= 0


def test_find_needs_a_condition_or_a_kind():
    brain = Cortex()
    with pytest.raises(ValueError):
        brain.find()
    assert brain.find(Pet) == []
