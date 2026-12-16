"""A short tour of engram. Run: python examples/demo.py"""
import os
import tempfile
from dataclasses import dataclass

from engram import Cortex, backends, between


@dataclass
class Dog:
    breed: str
    name: str
    age: int


brain = Cortex()
rex = brain.encode(Dog("pitbull", "Rex", 3))
brain.encode(Dog("beagle", "Luna", 5))

print("The shape, learned once:", brain.pathway_of(rex))
print("Rex's record:", brain.record(rex))
print("Replay:")
for f in brain.replay(rex):
    print(f"  {f.position}: {f.field} = {f.stored!r}  ({f.type})")

print("\nRecall (calls Dog(...) with the record):", brain.recall(rex))
print("A variation of Rex:", brain.imagine(rex, name="Max"))
print("A new one from the shape:", brain.imagine(Dog, breed="husky", name="Koda", age=1))
print("Partial cue breed='beagle' ->", brain.remember(breed="beagle"))

brain.update(rex, age=4)
brain.update(rex, name="Rex Jr")
print("\nAfter two updates:", brain.recall(rex))
print("Version 1 again:", brain.recall(rex, as_of=1))
for v in brain.history(rex):
    print(f"  v{v.number}: changed {v.changed}, before {v.before}")

# 0.4: searches, branches and files
for i, (breed, age) in enumerate([("pitbull", 6), ("pug", 2), ("pitbull", 1), ("husky", 8)]):
    brain.encode(Dog(breed, f"dog{i}", age))
print("\nPitbulls older than 3:", [brain.recall(r) for r in brain.find(Dog, breed="pitbull", age__gt=3)])
print("Plan:", brain.explain(Dog, breed="pitbull", age__gt=3))
print("Ages 2 to 6:", [brain.recall(r).name for r in brain.find(Dog, age=between(2, 6))])

branch = brain.fork()
branch.update(rex, age=5)
branch.encode(Dog("collie", "Bess", 2))
print("\nBranch diff:", branch.diff())
print("Merged:", brain.merge(branch), "->", brain.recall(rex))

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "dogs.engram")
    brain.save(path)
    brain.update(rex, age=6)
    brain.save()  # appends only the change
    again = Cortex.open(path)
    print("\nOpened from the file:", again.recall(rex), "| version 1:", again.recall(rex, as_of=1))
print("Backends:", backends())
print("Stats:", brain.stats())
