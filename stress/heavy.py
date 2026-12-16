"""Many shapes, wide objects, long histories and big branches.
Run: python stress/heavy.py [scale]   (scale 1 = the default sizes)"""
import gc, os, random, sys, tempfile, time
from dataclasses import dataclass, make_dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from engram import Cortex, MergeConflict  # noqa: E402

S = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
D = tempfile.mkdtemp()


@dataclass
class Item:
    name: str
    group: str
    qty: int
    price: float


def rss_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6


def clock():
    t = [1_700_000_000.0]

    def c():
        t[0] += 0.001
        return t[0]
    return c


def report(name, ok, **facts):
    bits = ", ".join(f"{k} {v}" for k, v in facts.items())
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {bits}", flush=True)


def many_shapes():
    n_shapes, per = int(2000 * S), 20
    brain = Cortex()
    kinds = []
    for k in range(n_shapes):
        cls = make_dataclass(f"Shape{k}", [(f"f{i}", int) for i in range(1 + k % 7)])
        cls.__module__ = __name__
        globals()[cls.__name__] = cls
        kinds.append(cls)
    t = time.perf_counter()
    refs = [(cls, brain.encode(cls(*range(j, j + len(cls.__dataclass_fields__)))))
            for cls in kinds for j in range(per)]
    enc = time.perf_counter() - t
    t = time.perf_counter()
    hits = sum(len(brain.find(cls, f0=3)) for cls in kinds[:500])
    fnd = time.perf_counter() - t
    path = os.path.join(D, "shapes.engram")
    t = time.perf_counter()
    brain.save(path)
    sv = time.perf_counter() - t
    brain.close()
    t = time.perf_counter()
    b2 = Cortex.open(path)
    op = time.perf_counter() - t
    ok = all(b2.recall(r, reinforce=False) == cls(*range(i % per, i % per + len(cls.__dataclass_fields__)))
             for i, (cls, r) in enumerate(refs[:2000]))
    report(f"{n_shapes} shapes x {per} records", ok and hits == 500, encode=f"{enc:.2f}s",
           find_500_shapes=f"{fnd*1000:.0f}ms", save=f"{sv*1000:.0f}ms", open=f"{op*1000:.0f}ms",
           file=f"{os.path.getsize(path)/1e6:.1f}MB")
    b2.close()


def wide():
    width, n = 2000, int(2000 * S)
    Wide = make_dataclass("Wide", [(f"f{i}", int) for i in range(width)])
    Wide.__module__ = __name__
    globals()["Wide"] = Wide
    brain = Cortex()
    base = rss_mb()
    t = time.perf_counter()
    refs = [brain.encode(Wide(*[(i * 7 + j) % 50 for j in range(width)])) for i in range(n)]
    enc = time.perf_counter() - t
    mem = rss_mb() - base
    t = time.perf_counter()
    got = brain.count(Wide, f0=0, f1=1, f1999=(1999 % 50))
    cnt = time.perf_counter() - t
    t = time.perf_counter()
    back = brain.recall(refs[-1], reinforce=False)
    rec = time.perf_counter() - t
    path = os.path.join(D, "wide.engram")
    brain.save(path)
    brain.close()
    t = time.perf_counter()
    b2 = Cortex.open(path)
    x = b2.recall(refs[123], reinforce=False)
    op = time.perf_counter() - t
    ok = back == Wide(*[((n - 1) * 7 + j) % 50 for j in range(width)]) and x.f5 == (123 * 7 + 5) % 50
    report(f"{n} records x {width} fields", ok, encode=f"{enc:.1f}s", rss=f"{mem:.0f}MB",
           count_3_fields=f"{cnt*1000:.1f}ms ({got})", recall=f"{rec*1000:.2f}ms",
           open_and_recall=f"{op*1000:.0f}ms")
    b2.close()


def long_history():
    n = int(100_000 * S)
    brain = Cortex(clock=clock())
    ref = brain.encode(Item("hot", "g", 0, 0.0))
    others = brain.encode_many(Item(f"i{i}", "g", i, 1.0) for i in range(1000))
    base = rss_mb()
    t = time.perf_counter()
    for i in range(1, n + 1):
        brain.update(ref, qty=i)
    upd = time.perf_counter() - t
    mem = rss_mb() - base
    t = time.perf_counter()
    mid = brain.recall(ref, as_of=n // 2, reinforce=False)
    tt = time.perf_counter() - t
    t = time.perf_counter()
    first = brain.recall(ref, as_of=1, reinforce=False)
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    hist = brain.history(ref)
    th = time.perf_counter() - t
    path = os.path.join(D, "hist.engram")
    t = time.perf_counter()
    brain.save(path)
    sv = time.perf_counter() - t
    for i in range(100):
        brain.update(ref, qty=-i)
        brain.save()  # 100 small saves on top of a long history
    many = os.path.getsize(path)
    brain.close()
    t = time.perf_counter()
    b2 = Cortex.open(path)
    again = b2.recall(ref, as_of=n // 2, reinforce=False)
    op = time.perf_counter() - t
    ok = (mid.qty == n // 2 - 1 and first.qty == 0 and len(hist) == n + 101 - 100
          and again.qty == mid.qty and b2.recall(ref, reinforce=False).qty == -99)
    report(f"one record updated {n:,} times", ok or (mid.qty, first.qty, len(hist)),
           updates=f"{upd:.1f}s ({upd/n*1e6:.0f}us each)", rss=f"{mem:.0f}MB",
           as_of_middle=f"{tt*1000:.1f}ms", as_of_first=f"{t1*1000:.1f}ms",
           history_list=f"{th*1000:.0f}ms", save=f"{sv*1000:.0f}ms",
           file_after_100_saves=f"{many/1e6:.1f}MB", open_and_old_recall=f"{op*1000:.0f}ms")
    b2.close()
    del others


def many_histories():
    n, k = int(100_000 * S), 10
    brain = Cortex(clock=clock())
    refs = brain.encode_many(Item(f"i{i}", f"g{i % 100}", 0, 1.0) for i in range(n))
    base = rss_mb()
    t = time.perf_counter()
    for v in range(1, k + 1):
        for r in refs:
            brain.update(r, qty=v)
    upd = time.perf_counter() - t
    mem = rss_mb() - base
    t = time.perf_counter()
    c = brain.count(Item, qty=k)
    cnt = time.perf_counter() - t
    t = time.perf_counter()
    old = [brain.recall(r, as_of=3, reinforce=False).qty for r in refs[:1000]]
    tt = time.perf_counter() - t
    ok = c == n and set(old) == {2}
    report(f"{n:,} records x {k} versions", ok, updates=f"{upd:.1f}s", rss_for_history=f"{mem:.0f}MB",
           count=f"{cnt*1000:.1f}ms", as_of_1000=f"{tt*1000:.0f}ms")


def big_branch():
    n = int(200_000 * S)
    brain = Cortex(clock=clock())
    refs = brain.encode_many(Item(f"i{i}", f"g{i % 100}", i, 1.0) for i in range(n))
    t = time.perf_counter()
    br = brain.fork()
    fk = time.perf_counter() - t
    t = time.perf_counter()
    for r in refs[: n // 2]:
        br.update(r, qty=-1)
    new = br.encode_many(Item(f"new{i}", "new", i, 2.0) for i in range(n // 4))
    for r in refs[-n // 10:]:
        br.forget(r)
    work = time.perf_counter() - t
    t = time.perf_counter()
    d = br.diff()
    df = time.perf_counter() - t
    t = time.perf_counter()
    res = brain.merge(br)
    mg = time.perf_counter() - t
    ok = (len(d.changed) == n // 2 and len(d.added) == n // 4 and len(d.removed) == n // 10
          and brain.count(Item, qty=-1) == n // 2 and brain.count(Item, group="new") == n // 4
          and len(brain.memories(Item)) == n + n // 4 - n // 10)
    report(f"branch of {n:,}: change half, add a quarter, forget a tenth", ok, fork=f"{fk*1000:.0f}ms",
           work=f"{work:.1f}s", diff=f"{df:.2f}s", merge=f"{mg:.2f}s")
    del new, res
    # conflicts on a large scale
    br = brain.fork()
    for r in refs[:1000]:
        br.update(r, qty=-111)
        brain.update(r, qty=-222)
    t = time.perf_counter()
    try:
        brain.merge(br)
        conflict = None
    except MergeConflict as e:
        conflict = e
    cf = time.perf_counter() - t
    untouched = brain.count(Item, qty=-222) == 1000
    t = time.perf_counter()
    brain.merge(br, prefer="theirs")
    pt = time.perf_counter() - t
    ok = conflict is not None and len(conflict.conflicts) == 1000 and untouched and brain.count(Item, qty=-111) == 1000
    report("1,000 conflicting fields", ok, detect=f"{cf*1000:.0f}ms", prefer_theirs=f"{pt*1000:.0f}ms")
    # branch of a branch, merged in the wrong order
    a = brain.fork()
    b = a.fork()
    b.update(refs[5], name="from b")
    a.update(refs[6], name="from a")
    err = None
    try:
        brain.merge(b)  # b's base is a, not brain
    except Exception as e:
        err = e
    a.merge(b)
    brain.merge(a)
    ok = (brain.recall(refs[5], reinforce=False).name == "from b"
          and brain.recall(refs[6], reinforce=False).name == "from a")
    report("branch of a branch", ok, merging_grandchild_straight=type(err).__name__ if err else "allowed")
    # merging the same branch twice, and merging into a saved, reopened store
    err = None
    try:
        brain.merge(a)
    except Exception as e:
        err = e
    report("merge the same branch twice", err is not None, error=type(err).__name__ if err else "none")
    path = os.path.join(D, "branch.engram")
    brain.save(path)
    c = brain.fork()
    c.update(refs[7], name="after save")
    brain.close()
    reopened = Cortex.open(path)
    err = None
    try:
        reopened.merge(c)
        got = reopened.recall(refs[7], reinforce=False).name
    except Exception as e:
        err, got = e, None
    report("merge a branch into the reopened file", got == "after save" or err is not None,
           result=got if err is None else f"{type(err).__name__}: {str(err)[:80]}")


if __name__ == "__main__":
    for fn in (many_shapes, wide, long_history, many_histories, big_branch):
        gc.collect()
        try:
            fn()
        except Exception as e:
            import traceback
            traceback.print_exc()
            report(fn.__name__, False, crashed=f"{type(e).__name__}: {e}")
