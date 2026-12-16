"""50,000-row benchmark: plain objects vs Engram. Run: python bench.py <src dir>"""
import gc, pickle, random, sys, time, tracemalloc, copy
from dataclasses import dataclass, replace

sys.path.insert(0, sys.argv[1])
from engram import Cortex

@dataclass
class Row:
    user: str; city: str; plan: str; active: bool; score: int

Wide = __import__("dataclasses").make_dataclass("Wide", [f"f{i}" for i in range(20)])
random.seed(1)
cities = [f"c{i}" for i in range(50)]; plans = ["free", "pro", "team"]
rows = [Row(f"u{i}", random.choice(cities), random.choice(plans), random.random() < .7,
            random.randint(0, 100000)) for i in range(50000)]

def ram(fn):
    gc.collect(); tracemalloc.start(); x = fn(); s = tracemalloc.get_traced_memory()[0]; tracemalloc.stop()
    return x, s / 1e6

def best(fn, n=5):
    out = []
    for _ in range(n):
        t = time.perf_counter(); fn(); out.append(time.perf_counter() - t)
    return min(out)

who = sys.argv[2] if len(sys.argv) > 2 else "engram"
if who == "plain":
    plain, r = ram(lambda: [Row(r.user, r.city, r.plan, r.active, r.score) for r in rows])
    print(f"plain: RAM {r:.1f} MB pickle {len(pickle.dumps(plain))/1e6:.2f} MB")
    t = best(lambda: [x for x in plain if x.user == "u123"])
    print(f"plain: find one by scanning {t*1000:.1f} ms")
    # Full-copy history baseline: keep a whole copy for each changed version.
    hist, r2 = ram(lambda: [replace(plain[i], score=plain[i].score + k) for k in range(2, 6) for i in range(0, 50000, 10)])
    print(f"plain: 20,000 full-copy versions add {r2:.2f} MB")
    wide = [Wide(*range(i, i + 20)) for i in range(5000)]
    hist, r3 = ram(lambda: [replace(w, f0=-1) for w in wide])
    print(f"plain: 5,000 full copies of 20-field rows add {r3:.2f} MB")
    sys.exit()

for idx in (True, False):
    c = Cortex(index=idx)
    t0 = time.perf_counter()
    _, r = ram(lambda: c.encode_many(rows))
    enc = time.perf_counter() - t0
    gc.collect()
    print(f"index={idx}: encode {enc:.2f}s RAM {r:.1f} MB pickle {len(pickle.dumps(c))/1e6:.2f} MB")
    t = best(lambda: c.complete(user="u123"))
    print(f"   rare cue {t*1000:.2f} ms")
    t = best(lambda: c.complete(city="c3", plan="pro", active=True, strict=True, top=None), 3)
    n = len(c.complete(city="c3", plan="pro", active=True, strict=True, top=None))
    print(f"   strict common cue {t*1000:.1f} ms, {n} hits")
    t = best(lambda: [c.recall(i, reinforce=False) for i in range(1, 1001)], 9)
    print(f"   recall one: {t*1000:.1f} us")
    t = best(lambda: pickle.loads(pickle.dumps(c)), 1)
    print(f"   pickle round trip {t:.2f}s")
    if not idx:
        continue
    if hasattr(c, "update"):
        def upd(k):
            for i in range(1, 50001, 10):
                c.update(i, score=rows[i - 1].score + k)
        t0 = time.perf_counter(); upd(1); ut = time.perf_counter() - t0
        _, r2 = ram(lambda: [upd(k) for k in range(2, 6)])
        print(f"   one-field updates: {ut*1e6/5000:.0f} us each; 20,000 more add {r2:.2f} MB")
        w = Cortex(); refs = w.encode_many(Wide(*range(i, i + 20)) for i in range(5000))
        def wupd():
            for r in refs: w.update(r, f0=-1)
        _, r3 = ram(wupd)
        print(f"   5,000 one-field updates of 20-field rows add {r3:.2f} MB")
        t = best(lambda: [c.recall(i, as_of=1, reinforce=False) for i in range(1, 50001, 50)], 3)
        print(f"   recall an old version: {t*1e6/1000:.1f} us")
    else:  # v0.2 had no update: keeping a version meant recording it again
        def again():
            for k in range(2, 6):
                for i in range(0, 50000, 10): c.encode(replace(rows[i], score=rows[i].score + k))
        _, r2 = ram(again)
        print(f"   20,000 versions recorded as new records add {r2:.2f} MB")
        w = Cortex(); w.encode_many(Wide(*range(i, i + 20)) for i in range(5000))
        def wenc():
            for i in range(5000): w.encode(Wide(-1, *range(i + 1, i + 20)))
        _, r3 = ram(wenc)
        print(f"   5,000 versions of 20-field rows add {r3:.2f} MB")
