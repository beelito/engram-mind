import gc, sys, tracemalloc, random
from dataclasses import dataclass
sys.path.insert(0, sys.argv[1])
from engram import Cortex
@dataclass
class Row:
    user: str; city: str; plan: str; active: bool; score: int
random.seed(1)
cities=[f"c{i}" for i in range(50)]; plans=["free","pro","team"]
rows=[Row(f"u{i}", random.choice(cities), random.choice(plans), random.random()<.7, random.randint(0,100000)) for i in range(50000)]
out = {}
for idx in (True, False):
    gc.collect(); tracemalloc.start()
    c = Cortex(index=idx); c.encode_many(rows); gc.collect()
    r = tracemalloc.get_traced_memory()[0]; tracemalloc.stop()
    out[idx] = r + c.stats().get("index_bytes", 0)
    del c
plain = None
gc.collect(); tracemalloc.start(); p = [Row(r.user, r.city, r.plan, r.active, r.score) for r in rows]; gc.collect()
plain = tracemalloc.get_traced_memory()[0]; tracemalloc.stop()
print(f"{sys.argv[1]}: on {out[True]/1e6:.1f} MB, off {out[False]/1e6:.1f} MB, index {(out[True]-out[False])/1e6:.2f} MB; plain {plain/1e6:.1f} MB")
