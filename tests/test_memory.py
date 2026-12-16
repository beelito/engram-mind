import pytest

from engram import Cortex, EngramRef, Forgotten, MemoryInUse, Receptor, kind_name
from models import Address, Dog, Person


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def brain():
    return Cortex()


def kennel(brain):
    return {
        "rex": brain.encode(Dog("Rex", "brown", "bark")),
        "fido": brain.encode(Dog("Fido", "brown", "bark")),
        "bella": brain.encode(Dog("Bella", "white", "bark")),
        "luna": brain.encode(Dog("Luna", "brown", "howl")),
    }


# --- shared neurons and repeated experiences -------------------------------

def test_the_shape_is_learned_once(brain):
    refs = kennel(brain)
    (shape,) = brain.pathways(Dog)
    assert shape.fields == ("name", "color", "sound")
    assert shape.types == ("str", "str", "str")
    assert all(brain.pathway_of(r) is shape for r in refs.values())
    assert brain.engram(refs["luna"]).values == ("Luna", "brown", "howl")
    assert brain.stats()["values"] == 12


def test_imagine_a_variation_of_a_memory(brain):
    rex = brain.encode(Dog("Rex", "brown", "bark"))
    max_ = brain.imagine(rex, name="Max")
    assert max_ == Dog("Max", "brown", "bark")
    assert len(brain) == 1  # imagining records nothing
    with pytest.raises(ValueError):
        brain.imagine(rex, wings=2)


def test_imagine_a_new_one_from_the_learned_shape(brain):
    brain.encode(Dog("Rex", "brown", "bark"))
    assert brain.imagine(Dog, name="Max", color="black", sound="woof") == Dog("Max", "black", "woof")
    with pytest.raises(ValueError):
        brain.imagine(Dog, name="Max")


def test_without_an_index_results_are_the_same():
    a, b = Cortex(), Cortex(index=False)
    for brain in (a, b):
        kennel(brain)
        brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    for cue in ({"color": "brown", "sound": "howl"}, {"home.city": "Springfield"}, {"name": "Rex"}):
        assert [(r.ref, round(r.score, 6)) for r in a.complete(cue)] == \
               [(r.ref, round(r.score, 6)) for r in b.complete(cue)]
    assert b.stats()["indexed"] is False


def test_merge_repeats_off_keeps_every_record():
    brain = Cortex(merge_repeats=False)
    a = brain.encode(Dog("Rex", "brown"))
    b = brain.encode(Dog("Rex", "brown"))
    assert a != b and len(brain) == 2


def test_same_experience_twice_strengthens_one_memory(brain):
    a = brain.encode(Dog("Rex", "brown"))
    b = brain.encode(Dog("Rex", "brown"))
    assert a == b
    assert len(brain) == 1
    assert brain.strength(a) == pytest.approx(1.5)
    assert brain.engram(a).encodings == 2


def test_shared_sub_memories(brain):
    home = Address("1 Main St", "Springfield")
    ada = brain.encode(Person("Ada", 36, home))
    bob = brain.encode(Person("Bob", 40, Address("1 Main St", "Springfield")))
    # two people, one shared address, one shared empty pets list
    assert len(brain) == 4
    assert {r.ref for r in brain.complete({"home.city": "Springfield"})} == {ada, bob}


# --- partial-cue recall ------------------------------------------------------

def test_one_field_brings_back_the_whole_memory(brain):
    refs = kennel(brain)
    assert brain.complete(name="Luna")[0].ref == refs["luna"]
    assert brain.remember(name="Luna") == Dog("Luna", "brown", "howl")
    assert brain.remember(name="Nobody") is None


def test_rare_sensations_count_for_more(brain):
    refs = kennel(brain)
    # "howl" is rare, "brown" is common: a dog that howls beats a brown one
    best = brain.complete(color="white", sound="howl")
    assert best[0].ref == refs["luna"] or best[0].ref == refs["bella"]
    best = brain.complete(color="brown", sound="howl")
    assert best[0].ref == refs["luna"] and best[0].score == pytest.approx(1.0)
    assert best[1].score < 1.0


def test_strict_and_kind(brain):
    refs = kennel(brain)
    brain.encode(Person("Rex", 5))
    strict = brain.complete(color="brown", sound="bark", strict=True, top=None)
    assert {r.ref for r in strict} == {refs["rex"], refs["fido"]}
    assert len(brain.complete(name="Rex", top=None)) == 2
    only_dogs = brain.complete(name="Rex", kind=Dog, top=None)
    assert [r.ref for r in only_dogs] == [refs["rex"]]
    assert len(brain.complete(kind=Dog, top=None)) == 4
    assert brain.complete(name="Rex", kind=kind_name(Address)) == []


def test_ordered_cue(brain):
    a = brain.encode({"smell": "smoke", "sound": "alarm"})
    b = brain.encode({"sound": "alarm", "smell": "smoke"})
    hit = brain.complete([("smell", "smoke"), ("sound", "alarm")], ordered=True, top=None)
    assert hit[0].ref == a and hit[0].score == pytest.approx(1.0)
    assert [r.ref for r in hit if r.score == pytest.approx(1.0)] == [a]
    unordered = brain.complete([("smell", "smoke"), ("sound", "alarm")], top=None)
    assert {r.ref for r in unordered if r.score == pytest.approx(1.0)} == {a, b}


def test_cue_by_reference(brain):
    home = brain.encode(Address("1 Main St", "Springfield"))
    ada = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    assert brain.complete(home=home)[0].ref == ada


def test_stronger_memories_win_ties(brain):
    a = brain.encode({"name": "Sam", "job": "chef"})
    b = brain.encode({"name": "Sam", "job": "pilot"})
    assert brain.complete(name="Sam")[0].ref == b  # newer first on a tie
    brain.recall(a)
    assert brain.complete(name="Sam")[0].ref == a  # recalled = stronger


# --- association -------------------------------------------------------------

def test_episodes_link_memories_formed_together(brain):
    with brain.episode():
        cake = brain.encode({"food": "cake"})
        song = brain.encode({"song": "happy birthday"})
    other = brain.encode({"food": "soup"})
    assoc = brain.associations(cake)
    assert assoc[0].ref == song and assoc[0].linked > 0
    assert other not in [a.ref for a in assoc if a.linked > 0]


def test_recalling_together_wires_together(brain):
    a = brain.encode({"x": 1})
    b = brain.encode({"y": 2})
    assert brain.associations(a) == []
    with brain.episode():
        brain.recall(a)
        brain.recall(b)
    assert brain.associations(a)[0].ref == b


def test_similarity_from_shared_neurons(brain):
    refs = kennel(brain)
    assoc = brain.associations(refs["rex"], top=None)
    assert assoc[0].ref == refs["fido"]  # shares color and sound
    assert all(a.linked == 0 for a in assoc)
    brain.associate(refs["rex"], refs["bella"], 2.0)
    assert brain.associations(refs["rex"])[0].ref == refs["bella"]


# --- strength and decay -------------------------------------------------------

def test_decay_and_reinforcement():
    clock = Clock()
    brain = Cortex(half_life=10.0, clock=clock)
    ref = brain.encode({"a": 1})
    clock.t = 10.0
    assert brain.strength(ref) == pytest.approx(0.5)
    brain.recall(ref)
    assert brain.strength(ref) == pytest.approx(1.0)
    clock.t = 30.0
    assert brain.strength(ref) == pytest.approx(0.25)


def test_consolidate_forgets_faded_memories_but_keeps_parts_in_use():
    clock = Clock()
    brain = Cortex(half_life=10.0, clock=clock)
    old = brain.encode({"old": True})
    addr = brain.encode(Address("1 Main St", "Springfield"))
    clock.t = 50.0
    ada = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    gone = brain.consolidate(prune_below=0.2)
    assert old in gone
    assert old not in brain and ada in brain
    assert addr in brain  # strengthened when Ada was encoded, and part of Ada
    with pytest.raises(Forgotten):
        brain.recall(old)


def test_forget(brain):
    ada = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    home = dict((f.field, f.value) for f in brain.replay(ada))["home"]
    with pytest.raises(MemoryInUse):
        brain.forget(home)
    pets = dict((f.field, f.value) for f in brain.replay(ada))["pets"]
    removed = brain.forget(ada)
    assert set(removed) == {ada, home, pets}
    assert len(brain) == 0
    assert brain.pathways(Person)  # forgetting Ada does not forget what a Person is


def test_forget_keeps_parts_that_were_encoded_directly(brain):
    home = brain.encode(Address("1 Main St", "Springfield"))
    ada = brain.encode(Person("Ada", 36, Address("1 Main St", "Springfield")))
    removed = brain.forget(ada)
    assert ada in removed and home not in removed
    assert brain.recall(home) == Address("1 Main St", "Springfield")


# --- extension ------------------------------------------------------------

class Celsius:
    def __init__(self, degrees):
        self.degrees = degrees


class CelsiusReceptor(Receptor):
    name = "celsius"

    def accepts(self, obj):
        return isinstance(obj, Celsius)

    def senses(self, obj):
        return [("temperature", f"{obj.degrees}C")]

    def finish(self, cls, shell, items):
        return cls(float(dict(items)["temperature"].rstrip("C")))


def test_custom_receptor(brain):
    brain.register(CelsiusReceptor())
    ref = brain.encode({"today": Celsius(21.5)})
    assert brain.recall(ref)["today"].degrees == 21.5
    assert brain.remember(temperature="21.5C").degrees == 21.5
