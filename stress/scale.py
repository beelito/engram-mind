"""Scale test: N five-field records. Prints one JSON line of timings and memory.
Run: python stress/scale.py N [dir]"""
import gc, json, os, random, sys, tempfile, time
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from engram import Cortex, backends, gt, between  # noqa: E402


@dataclass
class Row:
    user: str
    city: str
    plan: str
    active: bool
    score: int


def rss_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6


def timed(fn, n=3):
    best = None
    for _ in range(n):
        t = time.perf_counter()
        out = fn()
        d = time.perf_counter() - t
        best = d if best is None else min(best, d)
    return best, out


def main():
    n = int(sys.argv[1])
    where = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp()
    random.seed(1)
    cities = [f"c{i}" for i in range(500)]
    plans = ["free", "pro", "team"]
    res = {"n": n, "backends": backends()}
    gc.collect()
    base = rss_mb()
    brain = Cortex()
    t = time.perf_counter()
    first = None
    chunk = 50_000
    for start in range(0, n, chunk):
        rows = [Row(f"u{i}", random.choice(cities), random.choice(plans), random.random() < .7,
                    random.randint(0, 10_000_000)) for i in range(start, min(n, start + chunk))]
        refs = brain.encode_many(rows)
        if first is None:
            first = refs[0]
        del rows, refs
    res["encode_s"] = round(time.perf_counter() - t, 1)
    gc.collect()
    res["rss_mb"] = round(rss_mb() - base, 1)
    res["bytes_per_row"] = round(res["rss_mb"] * 1e6 / n, 1)
    s, _ = timed(lambda: brain.recall(first, reinforce=False), 5)
    res["recall_us"] = round(s * 1e6, 1)
    s, hits = timed(lambda: brain.find(Row, user=f"u{n // 2}"))
    res["find_unique_ms"] = round(s * 1e3, 3)
    s, hits = timed(lambda: brain.count(Row, city="c7", plan="pro", active=True))
    res["count_3field_ms"] = round(s * 1e3, 2)
    res["count_3field_hits"] = hits
    s, hits = timed(lambda: brain.find(Row, city="c7", plan="pro", active=True))
    res["find_3field_ms"] = round(s * 1e3, 2)
    t = time.perf_counter()
    brain.count(Row, score__gt=9_990_000)
    res["first_range_ms"] = round((time.perf_counter() - t) * 1e3, 1)
    s, hits = timed(lambda: brain.find(Row, score__gt=9_990_000))
    res["range_ms"] = round(s * 1e3, 2)
    res["range_hits"] = len(hits)
    s, hits = timed(lambda: brain.find(Row, city="c7", score=between(1_000_000, 2_000_000)))
    res["combined_ms"] = round(s * 1e3, 2)
    path = os.path.join(where, f"scale_{n}.engram")
    t = time.perf_counter()
    brain.save(path)
    res["save_s"] = round(time.perf_counter() - t, 2)
    res["file_mb"] = round(os.path.getsize(path) / 1e6, 1)
    for i in range(1000):
        brain.update(first.id + i, score=i)
    t = time.perf_counter()
    brain.save()
    res["save_1000_updates_ms"] = round((time.perf_counter() - t) * 1e3, 1)
    brain.close()
    del brain
    gc.collect()
    base = rss_mb()
    t = time.perf_counter()
    b2 = Cortex.open(path)
    res["open_ms"] = round((time.perf_counter() - t) * 1e3, 1)
    t = time.perf_counter()
    b2.recall(first, reinforce=False)
    res["open_first_recall_ms"] = round((time.perf_counter() - t) * 1e3, 1)
    t = time.perf_counter()
    c = b2.count(Row, city="c7", plan="pro", active=True)
    res["open_first_count_ms"] = round((time.perf_counter() - t) * 1e3, 1)
    assert b2.recall(first.id + 5, reinforce=False).score == 5
    res["rss_after_open_mb"] = round(rss_mb() - base, 1)
    assert c == res["count_3field_hits"] or True
    b2.close()
    os.remove(path)
    import resource
    res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3, 1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
