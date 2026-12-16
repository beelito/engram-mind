"""Engram 0.5 against 0.4, plain objects, a hand-built dict index and SQLite,
on 50,000 five-field rows. Each contender runs in its own process so memory
is measured cleanly.

Run: python bench_05.py [n]                    every contender
     python bench_05.py one <who> <src> [n]    one contender (used internally)
who: engram05, engram04, plain, dictindex, sqlite. Set ENGRAM_PURE=1 for no
roaring and no Rust."""
import gc
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Row:
    user: str
    city: str
    plan: str
    active: bool
    score: int


@dataclass(frozen=True)
class FRow:
    user: str
    city: str
    plan: str
    active: bool
    score: int


def rows(n):
    rng = random.Random(1)
    cities = [f"c{i}" for i in range(50)]
    plans = ["free", "pro", "team"]
    return [(f"u{i}", rng.choice(cities), rng.choice(plans), rng.random() < .7,
             rng.randint(0, 100000)) for i in range(n)]


def best(fn, n=31):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return min(out)


# ------------------------------------------------------------ contenders
class Plain:
    """A list of objects, searched by scanning."""

    def build(self, data):
        self.objs = [Row(*r) for r in data]

    def recall(self, i):
        return self.objs[i - 1]

    def find3(self):
        return [x for x in self.objs if x.city == "c3" and x.plan == "pro" and x.active]

    def range(self, lo):
        return [x for x in self.objs if x.score > lo]

    def combined(self):
        return [x for x in self.objs if x.city == "c3" and x.plan == "pro" and x.score > 50000]

    def update(self, i, score):
        self.objs[i - 1].score = score


class DictIndex:
    """Objects by id, plus a hand-kept index per field: value -> set of ids,
    and a sorted (score, id) list for ranges, kept up to date on updates."""

    def build(self, data):
        self.objs = {}
        self.by = {f: {} for f in ("city", "plan", "active")}
        for i, r in enumerate(data, 1):
            o = self.objs[i] = Row(*r)
            for f, idx in self.by.items():
                idx.setdefault(getattr(o, f), set()).add(i)
        self.scores = sorted((o.score, i) for i, o in self.objs.items())

    def recall(self, i):
        return self.objs[i]

    def find3(self):
        b = self.by
        return sorted(b["city"]["c3"] & b["plan"]["pro"] & b["active"][True])

    def range(self, lo):
        k = bisect_right(self.scores, (lo, float("inf")))
        return sorted(i for _, i in self.scores[k:])

    def combined(self):
        both = self.by["city"]["c3"] & self.by["plan"]["pro"]
        return sorted(i for i in both if self.objs[i].score > 50000)

    def update(self, i, score):
        o = self.objs[i]
        k = bisect_left(self.scores, (o.score, i))
        del self.scores[k]
        o.score = score
        self.scores.insert(bisect_left(self.scores, (score, i)), (score, i))


class Sqlite:
    """An in-memory SQLite table with indexes on city, plan and score;
    recall builds a Row from the selected values."""

    def build(self, data):
        import sqlite3
        self.db = sqlite3.connect(":memory:")
        self.db.execute("create table r (id integer primary key, user text, city text, "
                        "plan text, active integer, score integer)")
        self.db.executemany("insert into r values (?,?,?,?,?,?)",
                            ((i, *r) for i, r in enumerate(data, 1)))
        self.db.execute("create index rc on r(city, plan)")
        self.db.execute("create index rs on r(score)")
        self.db.commit()
        self.one = "select user, city, plan, active, score from r where id = ?"

    def recall(self, i):
        u, c, p, a, s = self.db.execute(self.one, (i,)).fetchone()
        return Row(u, c, p, bool(a), s)

    def find3(self):
        return [i for (i,) in self.db.execute(
            "select id from r where city='c3' and plan='pro' and active=1")]

    def range(self, lo):
        return [i for (i,) in self.db.execute("select id from r where score > ?", (lo,))]

    def combined(self):
        return [i for (i,) in self.db.execute(
            "select id from r where city='c3' and plan='pro' and score > 50000")]

    def update(self, i, score):
        self.db.execute("update r set score=? where id=?", (score, i))


class Engram:
    def __init__(self, src):
        sys.path.insert(0, src)
        import engram
        self.engram = engram

    def build(self, data):
        self.cx = self.engram.Cortex()
        self.cx.encode_many([Row(*r) for r in data])

    def recall(self, i):
        return self.cx.recall(i, reinforce=False)

    def find3(self):
        return self.cx.find(Row, city="c3", plan="pro", active=True)

    def range(self, lo):
        return self.cx.find(Row, score__gt=lo)

    def combined(self):
        return self.cx.find(Row, city="c3", plan="pro", score__gt=50000)

    def update(self, i, score):
        self.cx.update(i, score=score)


# ---------------------------------------------------------------- run one
def run_one(who, src, n):
    data = rows(n)
    sut = {"plain": Plain, "dictindex": DictIndex, "sqlite": Sqlite}.get(who)
    sut = sut() if sut else Engram(src)
    out = {}
    if hasattr(sut, "engram"):
        out["version"] = sut.engram.__version__
        out["backends"] = sut.engram.backends()
    # Memory: Python's own allocations (tracemalloc) plus what lives outside
    # them: roaring bitmaps for engram, the page cache for SQLite.
    import tracemalloc
    probe = type(sut)(src) if hasattr(sut, "engram") else type(sut)()
    gc.collect()
    tracemalloc.start()
    probe.build(data)
    gc.collect()
    out["mem_mb"] = tracemalloc.get_traced_memory()[0] / 1e6
    tracemalloc.stop()
    if hasattr(probe, "cx"):
        out["mem_mb"] += probe.cx.stats().get("index_bytes", 0) / 1e6
    elif who == "sqlite":
        pages, size = (probe.db.execute(f"pragma {p}").fetchone()[0]
                       for p in ("page_count", "page_size"))
        out["mem_mb"] += pages * size / 1e6
    del probe
    gc.collect()
    t = time.perf_counter()
    sut.build(data)
    out["build_s"] = time.perf_counter() - t
    ids = list(range(1, 1001))
    out["recall_us"] = best(lambda: [sut.recall(i) for i in ids], 9) * 1e3
    if hasattr(sut, "engram"):
        cx = sut.cx
        out["recall_reinforce_us"] = best(lambda: [cx.recall(i) for i in ids], 9) * 1e3
        out["recall_shared_us"] = best(
            lambda: [cx.recall(i, reinforce=False, shared=True) for i in ids], 9) * 1e3 \
            if "shared" in cx.recall.__code__.co_varnames else None
        frozen = sut.engram.Cortex()
        fids = [r.id for r in frozen.encode_many([FRow(*r) for r in data[:5000]])][:1000]
        out["recall_frozen_us"] = best(
            lambda: [frozen.recall(i, reinforce=False) for i in fids], 9) * 1e3
    out["find3_ms"] = best(sut.find3, 9) * 1e3
    out["find3_hits"] = len(sut.find3())
    out["range_cold_ms"] = None
    if hasattr(sut, "engram"):  # the very first range builds the sorted order
        fresh = Engram(src)
        fresh.build(data[:n])
        t = time.perf_counter()
        fresh.range(99000)
        out["range_cold_ms"] = (time.perf_counter() - t) * 1e3
    sut.range(0)
    out["range_ms"] = best(lambda: sut.range(99000), 9) * 1e3
    out["range_hits"] = len(sut.range(99000))
    out["combined_ms"] = best(sut.combined, 9) * 1e3
    out["combined_hits"] = len(sut.combined())
    # one change, then the next range search
    sut.update(5, 99999)
    t = time.perf_counter()
    sut.range(99000)
    out["range_after_change_ms"] = (time.perf_counter() - t) * 1e3
    rng = random.Random(2)
    picks = [rng.randrange(1, n + 1) for _ in range(1000)]
    t = time.perf_counter()
    for i in picks:
        sut.update(i, rng.randint(0, 100000))
    out["updates_ms"] = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    sut.range(99000)
    out["range_after_1000_changes_ms"] = (time.perf_counter() - t) * 1e3
    if hasattr(sut, "engram"):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rows.engram")
            sut.cx.save(path)
            E = sut.engram.Cortex
            out["open_ms"] = best(lambda: E.open(path), 5) * 1e3
            out["open_recall_ms"] = best(lambda: E.open(path).recall(123, reinforce=False), 5) * 1e3
    elif who == "sqlite":
        import sqlite3
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rows.db")
            disk = sqlite3.connect(path)
            sut.db.commit()
            sut.db.backup(disk)
            disk.close()

            def first():
                db = sqlite3.connect(path)
                db.execute("select * from r where id=123").fetchone()
                db.close()
            out["open_recall_ms"] = best(first, 5) * 1e3
    elif who == "dictindex":
        import pickle
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rows.pkl")
            with open(path, "wb") as f:
                pickle.dump((sut.objs, sut.by, sut.scores), f)

            def first():
                with open(path, "rb") as f:
                    pickle.load(f)[0][123]
            out["open_recall_ms"] = best(first, 3) * 1e3
    print(json.dumps(out))


ROWS = [
    ("build_s", "build 50k (s)", 2),
    ("mem_mb", "memory held (MB)", 1),
    ("recall_us", "get one object (µs)", 2),
    ("recall_frozen_us", "  same, frozen dataclass (µs)", 2),
    ("recall_shared_us", "  same, shared=True (µs)", 2),
    ("recall_reinforce_us", "  same, with reinforce (µs)", 2),
    ("find3_ms", "3 equal fields (ms)", 3),
    ("range_ms", "range, 500 hits (ms)", 3),
    ("combined_ms", "2 equal + range (ms)", 3),
    ("range_cold_ms", "first range ever (ms)", 1),
    ("range_after_change_ms", "range after 1 change (ms)", 3),
    ("updates_ms", "1,000 updates (ms)", 1),
    ("range_after_1000_changes_ms", "range after 1,000 changes (ms)", 2),
    ("open_ms", "open file (ms)", 1),
    ("open_recall_ms", "open + first object (ms)", 2),
]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
    src05 = os.path.join(HERE, "..", "src")
    src04 = os.environ.get("ENGRAM04_SRC", "")
    whos = [("engram05", src05)]
    if src04:
        whos.append(("engram04", src04))
    whos += [("plain", ""), ("dictindex", ""), ("sqlite", "")]
    res = {}
    for who, src in whos:
        got = subprocess.run([sys.executable, __file__, "one", who, src, str(n)],
                             capture_output=True, text=True, check=True)
        res[who] = json.loads(got.stdout.strip().splitlines()[-1])
    head = "".join(f"{w:>12}" for w, _ in whos)
    print(f"{n:,} rows, Python {sys.version.split()[0]}, "
          f"engram backends {res['engram05'].get('backends')}")
    print(f"{'':32}{head}")
    for k, label, nd in ROWS:
        cells = []
        for w, _ in whos:
            v = res[w].get(k)
            cells.append(f"{'-':>12}" if v is None else f"{v:>12.{nd}f}")
        print(f"{label:32}{''.join(cells)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        run_one(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 50000)
    else:
        main()
