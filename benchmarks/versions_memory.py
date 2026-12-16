import sys, tracemalloc, gc, random
from dataclasses import dataclass, make_dataclass, replace
sys.path.insert(0, sys.argv[1])
from engram import Cortex
@dataclass
class Row:
    user: str; city: str; plan: str; active: bool; score: int
Wide = make_dataclass("Wide", [f"f{i}" for i in range(20)])
random.seed(1)
cities=[f"c{i}" for i in range(50)]; plans=["free","pro","team"]
rows=[Row(f"u{i}", random.choice(cities), random.choice(plans), random.random()<.7, random.randint(0,100000)) for i in range(50000)]
tracemalloc.start()
def now(): gc.collect(); return tracemalloc.get_traced_memory()[0]
c = Cortex(); c.encode_many(rows); a = now()
if hasattr(c, "update"):
    for k in range(1, 5):
        for i in range(1, 50001, 10): c.update(i, score=rows[i-1].score + k)
else:
    for k in range(1, 5):
        for i in range(0, 50000, 10): c.encode(replace(rows[i], score=rows[i].score + k))
b = now(); print(f"20,000 new versions of 5-field rows: {(b-a)/1e6:.2f} MB ({(b-a)/20000:.0f} B each)")
w = Cortex(); refs = w.encode_many(Wide(*range(i, i + 20)) for i in range(5000)); a = now()
for r, i in zip(refs, range(5000)):
    if hasattr(w, "update"): w.update(r, f0=-1)
    else: w.encode(Wide(-1, *range(i + 1, i + 20)))
b = now(); print(f"5,000 new versions of 20-field rows: {(b-a)/1e6:.2f} MB ({(b-a)/5000:.0f} B each)")
plain = [replace(r) for r in rows]; a = now()
hist = [replace(plain[i], score=plain[i].score + k) for k in range(1, 5) for i in range(0, 50000, 10)]
b = now(); print(f"plain full copies, 5-field: {(b-a)/20000:.0f} B each")
wide = [Wide(*range(i, i + 20)) for i in range(5000)]; a = now()
h2 = [replace(x, f0=-1) for x in wide]; b = now(); print(f"plain full copies, 20-field: {(b-a)/5000:.0f} B each")
