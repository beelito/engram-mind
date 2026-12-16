"""50,000-row benchmark for Engram 0.4 against plain objects, 0.2 and 0.3.
Run: python bench.py <src dir> [plain]   (ENGRAM_PURE=1 for no roaring / no Rust)"""
import gc, os, pickle, random, sys, tempfile, time, tracemalloc
from dataclasses import dataclass

sys.path.insert(0, sys.argv[1])
import engram
from engram import Cortex

@dataclass
class Row:
    user: str; city: str; plan: str; active: bool; score: int

random.seed(1)
cities = [f"c{i}" for i in range(50)]; plans = ["free", "pro", "team"]
rows = [Row(f"u{i}", random.choice(cities), random.choice(plans), random.random() < .7,
            random.randint(0, 100000)) for i in range(50000)]

def best(fn, n=5):
    out = []
    for _ in range(n):
        t = time.perf_counter(); fn(); out.append(time.perf_counter() - t)
    return min(out)

who = sys.argv[2] if len(sys.argv) > 2 else "engram"
if who == "plain":
    plain = [Row(r.user, r.city, r.plan, r.active, r.score) for r in rows]
    t = best(lambda: [x for x in plain if x.city == "c3" and x.plan == "pro" and x.active])
    print(f"plain: strict 3-field scan {t*1000:.1f} ms")
    t = best(lambda: [x for x in plain if x.score > 99000])
    print(f"plain: range scan score>99000 {t*1000:.1f} ms")
    t = best(lambda: [x for x in plain if x.city == "c3" and x.plan == "pro" and x.score > 50000])
    print(f"plain: combined scan {t*1000:.1f} ms")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.pkl")
        with open(p, "wb") as f: pickle.dump(plain, f)
        t = best(lambda: pickle.load(open(p, "rb")), 3)
        print(f"plain: pickle load {t*1000:.0f} ms")
    sys.exit()

ver = getattr(engram, "__version__", "?")
back = engram.backends() if hasattr(engram, "backends") else {}
print(f"engram {ver} {back}")
c = Cortex()
gc.collect(); tracemalloc.start()
t0 = time.perf_counter(); c.encode_many(rows); enc = time.perf_counter() - t0
gc.collect(); r = tracemalloc.get_traced_memory()[0]; tracemalloc.stop()
extra = c.stats().get("index_bytes", 0)
print(f"encode {enc:.2f}s  RAM {r/1e6:.1f} MB (+{extra/1e6:.2f} MB bitmaps outside Python) = {(r+extra)/1e6:.1f} MB")
print(f"pickle {len(pickle.dumps(c))/1e6:.2f} MB")
t = best(lambda: [c.recall(i, reinforce=False) for i in range(1, 1001)], 9)
print(f"recall one {t*1000:.1f} us")
t = best(lambda: c.complete(user="u123"), 9)
print(f"rare cue {t*1000:.3f} ms")
t = best(lambda: c.complete(city="c3", plan="pro", active=True, strict=True, top=None), 5)
n = len(c.complete(city="c3", plan="pro", active=True, strict=True, top=None))
print(f"strict 3-cue {t*1000:.2f} ms ({n} hits)")
if hasattr(c, "find"):
    t = best(lambda: c.find(Row, city="c3", plan="pro", active=True), 9)
    print(f"find 3 fields {t*1000:.2f} ms")
    c.find(Row, score__gt=0)  # build the range order once
    t = best(lambda: c.find(Row, score__gt=99000), 9)
    print(f"range score>99000 {t*1000:.2f} ms ({c.count(Row, score__gt=99000)} hits)")
    t = best(lambda: c.find(Row, city="c3", plan="pro", score__gt=50000), 9)
    print(f"combined city+plan+score>50000 {t*1000:.2f} ms ({c.count(Row, city='c3', plan='pro', score__gt=50000)} hits)")
    c2 = Cortex(); c2.encode_many(rows[:50000]); c2.update(5, score=1)
    t0 = time.perf_counter(); c2.find(Row, score__gt=99000); t = time.perf_counter() - t0
    print(f"first range after a change (rebuilds the order) {t*1000:.1f} ms")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rows.engram")
        t0 = time.perf_counter(); c.save(path); t = time.perf_counter() - t0
        print(f"save {t*1000:.0f} ms, file {os.path.getsize(path)/1e6:.2f} MB")
        t = best(lambda: Cortex.open(path), 5)
        print(f"open {t*1000:.1f} ms")
        def first_use():
            o = Cortex.open(path); o.recall(123, reinforce=False)
        t = best(first_use, 5)
        print(f"open + first recall {t*1000:.1f} ms")
        def first_find():
            o = Cortex.open(path); o.find(Row, city="c3", plan="pro", active=True)
        t = best(first_find, 5)
        print(f"open + first 3-field find {t*1000:.1f} ms")
        o = Cortex.open(path)
        for i in range(1, 1001): o.update(i * 7, score=-i)
        size = os.path.getsize(path)
        t0 = time.perf_counter(); o.save(); t = time.perf_counter() - t0
        print(f"append 1,000 updates: {t*1000:.0f} ms, +{(os.path.getsize(path)-size)/1e3:.0f} KB")
        t = best(lambda: Cortex.open(path).recall(7, reinforce=False), 5)
        print(f"open with that delta + recall {t*1000:.1f} ms")
    blob = pickle.dumps(c)
    t = best(lambda: pickle.loads(blob), 3)
    print(f"pickle load (for comparison) {t*1000:.0f} ms")
    t0 = time.perf_counter(); b = c.fork(); t = time.perf_counter() - t0
    print(f"fork {t*1000:.0f} ms")
    for i in range(1, 1001): b.update(i * 13, score=-i)
    for i in range(1, 101): b.encode(Row(f"new{i}", "c1", "pro", True, i))
    t0 = time.perf_counter(); d = b.diff(); t = time.perf_counter() - t0
    print(f"diff 1,000 changes + 100 new {t*1000:.0f} ms")
    t0 = time.perf_counter(); c.merge(b); t = time.perf_counter() - t0
    print(f"merge them {t*1000:.0f} ms")
else:
    t = best(lambda: pickle.loads(pickle.dumps(c)), 1)
    print(f"pickle round trip {t:.2f}s")
