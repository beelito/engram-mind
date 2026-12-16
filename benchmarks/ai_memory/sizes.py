"""Search time as the notes grow: 100, 1,000, the real vault, and 10,000 notes.

    python3 benchmarks/ai_memory/sizes.py VAULT_DIR WORK_DIR

A "note" here is one Markdown file, as Obsidian counts them. Up to the vault's
own size the files are a fixed random sample of it; past that the real files
are copied again under new names ("<name> copy 2"), so the extra notes are
real text but repeat it. Engram gets the same files, split into paragraphs as
run.py does, without history.

Timed per question (the 30 "now" questions, best of 3, median over questions):
  grep+read    one ripgrep process over the folder plus reading the top 3 files
  grep only    the ripgrep step alone
  engram warm  Mind.recall in a running process (an MCP server that is up)
  engram cold  opening the file and the first recall, in-process (a server
               starting); and the same as a fresh Python process, start to end.
               Since 0.6 the word index is saved beside the file (<file>.words)
               the first time it is built, so cold opens read it; "first open"
               is that one-time build, timed once.
Sizes: "engram MB" is the file plus its saved word index.
"""
from __future__ import annotations

import os
import random
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "src")
sys.path[:0] = [HERE, SRC]

from engram.mind import Mind  # noqa: E402
from questions import Q  # noqa: E402
from run import grep_read, rg_files, terms  # noqa: E402
from vault import chunks  # noqa: E402

COLD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
t = time.perf_counter()
from engram.mind import Mind
m = Mind(sys.argv[2])
m.recall(sys.argv[3], reinforce=False)
print(time.perf_counter() - t)
"""


def files_of(root: str) -> list[str]:
    out = []
    for d, _, fs in os.walk(root):
        if "/." in d:
            continue
        out += [os.path.relpath(os.path.join(d, f), root) for f in fs if f.endswith(".md")]
    return sorted(out)


def make(root: str, work: str, n: int) -> str:
    real = files_of(root)
    pick = random.Random(1).sample(real, n) if n <= len(real) else list(real)
    dest = os.path.join(work, f"n{n}")
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    for rel in pick:
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        shutil.copyfile(os.path.join(root, rel), os.path.join(dest, rel))
    k = 2
    while len(pick) < n:
        for rel in real:
            if len(pick) >= n:
                break
            new = f"{rel[:-3]} copy {k}.md"
            os.makedirs(os.path.dirname(os.path.join(dest, new)), exist_ok=True)
            shutil.copyfile(os.path.join(root, rel), os.path.join(dest, new))
            pick.append(new)
        k += 1
    return dest


def best(fn, *a, reps: int = 3) -> float:
    b = None
    for _ in range(reps):
        t = time.perf_counter()
        fn(*a)
        d = time.perf_counter() - t
        b = d if b is None else min(b, d)
    return b


def main() -> None:
    root, work = sys.argv[1], sys.argv[2]
    os.makedirs(work, exist_ok=True)
    qs = [q["q"] for q in Q if q["kind"] == "now"]
    real = len(files_of(root))
    print(f"{'notes':>7} {'folder MB':>9} {'engram MB':>9} {'paragraphs':>10} {'grep+read ms':>12} "
          f"{'grep ms':>8} {'engram ms':>9} {'first open ms':>13} {'cold open+1st ms':>16} {'cold process ms':>15}")
    for n in (100, 1000, real, 10000):
        dest = make(root, work, n)
        fbytes = sum(os.path.getsize(os.path.join(dest, f)) for f in files_of(dest))
        mind = Mind(None)
        for rel in files_of(dest):
            with open(os.path.join(dest, rel), encoding="utf-8", errors="replace") as fh:
                for c in chunks(fh.read(), "x/" + rel):
                    mind.remember(c.text, kind=c.kind, subject=c.subject, status=c.status, tags=c.tags)
        store = os.path.join(work, f"n{n}.engram")
        mind._cx.save(store)
        t = time.perf_counter()
        warm = Mind(store)
        warm.recall("warm up", reinforce=False)
        first = (time.perf_counter() - t) * 1000
        warm.close()  # saves the word index beside the file
        warm = Mind(store)
        warm.recall("warm up", reinforce=False)
        size = os.path.getsize(store) + os.path.getsize(store + ".words")
        gr = statistics.median(best(grep_read, dest, q) for q in qs) * 1000
        g = statistics.median(best(rg_files, dest, terms(q)) for q in qs) * 1000
        e = statistics.median(best(lambda q: warm.recall(q, reinforce=False), q) for q in qs) * 1000
        colds, procs = [], []
        for q in qs[:5]:
            t = time.perf_counter()
            out = subprocess.run([sys.executable, "-c", COLD, SRC, store, q], capture_output=True,
                                 text=True, check=True).stdout
            procs.append((time.perf_counter() - t) * 1000)
            colds.append(float(out) * 1000)
        print(f"{n:>7,} {fbytes/1e6:>9.1f} {size/1e6:>9.1f} {len(mind):>10,} "
              f"{gr:>12.1f} {g:>8.1f} {e:>9.2f} {first:>13.0f} {statistics.median(colds):>16.0f} "
              f"{statistics.median(procs):>15.0f}")
        shutil.rmtree(dest)
        warm.close()
        os.remove(store)
        os.remove(store + ".words")


if __name__ == "__main__":
    main()
