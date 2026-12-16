"""Crash safety: kill a saving process at random moments, cut the file at
random lengths, flip random bytes. Opening must give back a state that was
really saved, or raise a clean engram error; never wrong data.
Run: python stress/crash.py"""
import os, random, signal, subprocess, sys, tempfile, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from engram import Cortex, EngramError  # noqa: E402

D = tempfile.mkdtemp()
WRITER = r'''
import sys; sys.path.insert(0, sys.argv[2])
from engram import Cortex
path = sys.argv[1]
cx = Cortex.open(path)
b = len(cx.memories())
batch = 0 if b == 0 else b // 2000
while True:
    refs = cx.encode_many(("batch", batch, i, "x" * (i % 50)) for i in range(2000))
    if batch:
        for r in cx.memories()[:300]:
            cx.update(r, (*cx.recall(r, reinforce=False)[:3], f"seen in {batch}"))
    cx.save(compact=(batch % 7 == 3))
    print(batch, flush=True)
    batch += 1
'''


def report(name, ok, **facts):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: " + ", ".join(f"{k} {v}" for k, v in facts.items()), flush=True)


def consistent(cx):
    """Every batch is whole, batches run 0..k-1, updates name a real batch."""
    rows = [cx.recall(r, reinforce=False) for r in cx.memories()]
    by = {}
    for t in rows:
        if t[0] != "batch" or len(t) != 4:
            return False, f"odd record {t!r}"[:120]
        by.setdefault(t[1], []).append(t[2])
    k = len(by)
    if sorted(by) != list(range(k)):
        return False, f"batches {sorted(by)[:10]}"
    for b, items in by.items():
        if sorted(items) != list(range(2000)):
            return False, f"batch {b} has {len(items)} items"
    for t in rows:
        if t[3].startswith("seen in ") and int(t[3][8:]) >= k:
            return False, "an update from a batch that is not there"
    return True, k


def kills(trials=40):
    path = os.path.join(D, "killed.engram")
    script = os.path.join(D, "writer.py")
    with open(script, "w") as f:
        f.write(WRITER)
    bad, batches, opens = [], [], []
    rng = random.Random(1)
    for t in range(trials):
        p = subprocess.Popen([sys.executable, script, path, SRC], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        time.sleep(rng.uniform(0.05, 1.2))
        p.send_signal(signal.SIGKILL)
        out, err = p.communicate()
        if "Traceback" in err:
            bad.append(f"writer crashed: {err.strip().splitlines()[-1]}")
            continue
        last = int(out.split()[-1]) if out.split() else -1
        try:
            s = time.perf_counter()
            cx = Cortex.open(path)
            ok, k = consistent(cx)
            opens.append(time.perf_counter() - s)
        except Exception as e:  # noqa: BLE001
            bad.append(f"open failed: {type(e).__name__}: {e}")
            continue
        if not ok:
            bad.append(k)
        elif k < last + 1:
            bad.append(f"lost a finished save: file has {k} batches, writer finished {last + 1}")
        batches.append(k)
    report(f"kill -9 during saves, {trials} times", not bad, batches_at_end=batches[-1] if batches else 0,
           problems=bad[:3] or 0, size=f"{os.path.getsize(path) / 1e6:.0f}MB")
    return path


def damage(path, trials, how):
    data = open(path, "rb").read()
    rng = random.Random(7)
    clean, opened, wrong, crashes = 0, 0, [], []
    for t in range(trials):
        bad = os.path.join(D, "damaged.engram")
        if how == "cut":
            cut = rng.randrange(0, len(data))
            blob = data[:cut]
        else:
            blob = bytearray(data)
            for _ in range(rng.choice((1, 1, 3, 20))):
                i = rng.randrange(len(blob))
                blob[i] ^= 1 << rng.randrange(8)
            blob = bytes(blob)
        with open(bad, "wb") as f:
            f.write(blob)
        try:
            cx = Cortex.open(bad)
            ok, k = consistent(cx)
            if ok:
                opened += 1
            else:
                wrong.append(k)
        except EngramError:
            clean += 1
        except Exception as e:  # noqa: BLE001
            crashes.append(f"{type(e).__name__}: {str(e)[:70]}")
    label = "file cut at a random length" if how == "cut" else "random bytes flipped"
    report(f"{label}, {trials} times", not wrong and not crashes, opened_whole=opened,
           clean_error=clean, wrong_data=len(wrong), other_errors=len(crashes),
           examples=(wrong[:2] + crashes[:3]) or 0)


if __name__ == "__main__":
    path = kills()
    damage(path, 300, "cut")
    damage(path, 300, "flip")
