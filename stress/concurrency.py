"""Many processes on one file: plain Cortex writers, Mind writers and
readers, and several memory servers at once. Run: python stress/concurrency.py"""
import json, os, subprocess, sys, tempfile, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from engram import Cortex, FileChanged, Mind  # noqa: E402

D = tempfile.mkdtemp()


def report(name, ok, **facts):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: " + ", ".join(f"{k} {v}" for k, v in facts.items()), flush=True)


# ------------------------------------------------ plain Cortex, two writers
def cortex_writers():
    path = os.path.join(D, "plain.engram")
    a = Cortex()
    a.encode(("start", 0))
    a.save(path)
    b = Cortex.open(path)
    a.encode(("from a", 1))
    a.save()
    b.encode(("from b", 2))
    try:
        b.save()
        err = None
    except FileChanged as e:
        err = e
    c = Cortex.open(path)
    got = sorted(c.recall(r, reinforce=False)[0] for r in c.memories())
    report("two plain Cortex objects saving to one file", err is not None and got == ["from a", "start"],
           second_save=type(err).__name__ if err else "allowed (would lose a save)", file_holds=got)


# ------------------------------------------------ Mind: writers and readers
def mind_writer(args):
    path, w, n = args
    m = Mind(path)
    t = time.perf_counter()
    ids = [m.remember(f"writer {w} note {i} about apples and pears", subject=f"w{w}", tags=f"t{i % 5}")
           for i in range(n)]
    for i in ids[::10]:
        m.update(i, status="done")
    return ids, time.perf_counter() - t


def mind_reader(args):
    path, secs = args
    m = Mind(path)
    end, reads, errors = time.time() + secs, 0, []
    while time.time() < end:
        try:
            m.recall("apples", limit=5)
            m.briefing(budget=500)
            reads += 1
        except Exception as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")
    return reads, errors[:3]


def minds(writers=8, readers=4, n=100):
    path = os.path.join(D, f"mind{writers}.engram")
    with Pool(writers + readers) as pool:
        rd = pool.map_async(mind_reader, [(path, 8)] * readers)
        t = time.perf_counter()
        out = pool.map(mind_writer, [(path, w, n) for w in range(writers)])
        wall = time.perf_counter() - t
        reads = rd.get()
    m = Mind(path)
    every = m.recall(limit=100_000)
    texts = {h.note.text for h in every}
    want = {f"writer {w} note {i} about apples and pears" for w in range(writers) for i in range(n)}
    ids = [i for ids, _ in out for i in ids]
    done = sum(1 for h in every if h.note.status == "done")
    errs = [e for _, es in reads for e in es]
    ok = texts == want and len(set(ids)) == len(ids) and done == writers * (n // 10) and not errs
    report(f"{writers} Mind writers x {n} notes + {readers} readers", ok,
           notes=f"{len(texts)}/{len(want)}", unique_ids=len(set(ids)) == len(ids), marked_done=done,
           write_wall=f"{wall:.1f}s ({wall / (writers * n) * 1000:.1f}ms per note)",
           reader_loops=sum(r for r, _ in reads), reader_errors=errs or 0)


# ------------------------------------------------ several memory servers
def servers(k=4, n=40):
    path = os.path.join(D, "mcp.engram")
    env = dict(os.environ, PYTHONPATH=SRC)
    procs = [subprocess.Popen([sys.executable, "-m", "engram.mcp_server", "--store", path],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=env) for _ in range(k)]

    def call(p, i, method, params=None):
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}) + "\n")
        p.stdin.flush()

    for j, p in enumerate(procs):
        call(p, 0, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "stress", "version": "0"}})
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    t = time.perf_counter()
    for i in range(n):  # interleave: every server writes, then every server reads
        for j, p in enumerate(procs):
            call(p, 1 + 2 * i, "tools/call", {"name": "remember", "arguments": {
                "text": f"server {j} fact {i}", "subject": "stress"}})
            call(p, 2 + 2 * i, "tools/call", {"name": "recall", "arguments": {"query": "fact", "limit": 3}})
    errors, answers = [], 0
    for p in procs:
        out, err = p.communicate(timeout=120)
        for line in out.splitlines():
            msg = json.loads(line)
            answers += 1
            if "error" in msg or msg.get("result", {}).get("isError"):
                errors.append(str(msg)[:160])
        if p.returncode not in (0, None):
            errors.append(err[-300:])
    wall = time.perf_counter() - t
    m = Mind(path)
    texts = {h.note.text for h in m.recall(limit=100_000)}
    want = {f"server {j} fact {i}" for j in range(k) for i in range(n)}
    report(f"{k} memory servers on one store", texts == want and not errors,
           notes=f"{len(texts)}/{len(want)}", answers=answers, wall=f"{wall:.1f}s",
           errors=errors[:2] or 0)


if __name__ == "__main__":
    cortex_writers()
    minds()
    minds(writers=16, readers=8, n=50)
    servers()
