"""Engram's Mind against an Obsidian-style folder of Markdown notes, as AI memory.

    TZ=America/New_York python3 benchmarks/ai_memory/run.py REPO [VAULT] [TRACKED]

REPO is a git checkout holding the vault (read only: nothing is written to it).
Every method answers the same questions (questions.py) and is scored on whether
the text it would put in front of the model contains the answer. Tokens are
estimated as characters / 4.

Methods:
  engram      Mind.recall(question, limit=8), the vault imported note by note
              with its git history replayed (vault.py)
  grep+read   the usual agent loop on a folder: grep the question's words,
              rank files by how many different words they match, read the top 3
              files (each read capped at 25k tokens, as Claude Code's Read is)
  grep lines  the cheaper loop: the 20 matching lines that hold the most words
  folder+bm25 the folder's paragraphs in the same word index Engram uses, with
              no statuses and no history: what a search plugin would give
  git         for questions about a past day: find the last commit before it,
              git grep that tree, read the top 3 files as they were
"""
from __future__ import annotations

import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "src")]

from engram.mind import Mind, _Words, parse_time  # noqa: E402
from questions import Q  # noqa: E402
from vault import build, chunks  # noqa: E402

READ_CAP = 100_000  # characters, about 25k tokens: one Read call
STOP = set("""a an and are as at be but by for from has have i if in into is it its of on or
that the their them they this to was we were what when where which who will with you your
our about did do does how much many why can can't cant now right there here after before
reach reaches use uses used any every still more most than then just only also what's""".split())


def tok(s: str) -> int:
    return (len(s) + 3) // 4


def terms(q: str) -> list[str]:
    out = []
    for w in re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.+/-]*", q):
        w = w.strip(".-/").lower()
        if len(w) >= 3 and w not in STOP and w not in out:
            out.append(w)
    return out


# ----------------------------------------------------------- folder side
def rg_files(root: str, ts: list[str]) -> list[tuple[str, int, int]]:
    """(path, distinct words, matches) for every file, best first."""
    args = ["rg", "-i", "-o", "-F", "--null", "--no-heading", "--glob", "*.md"]
    for t in ts:
        args += ["-e", t]
    out = subprocess.run(args + [root], capture_output=True, text=True, errors="replace").stdout
    per: dict[str, list] = {}
    for line in out.splitlines():
        path, _, m = line.partition("\0")
        rec = per.setdefault(path, [set(), 0])
        rec[0].add(m.lower())
        rec[1] += 1
    return sorted(((p, len(s), n) for p, (s, n) in per.items()), key=lambda r: (-r[1], -r[2], r[0]))


def grep_read(root: str, q: str, top: int = 3) -> tuple[str, int]:
    ranked = rg_files(root, terms(q))
    listing = "\n".join(p for p, _, _ in ranked[:20])
    parts = [listing]
    for p, _, _ in ranked[:top]:
        with open(p, encoding="utf-8", errors="replace") as f:
            parts.append(f.read(READ_CAP))
    return "\n".join(parts), 1 + min(top, len(ranked))


def grep_lines(root: str, q: str, top: int = 20) -> tuple[str, int]:
    ts = terms(q)
    args = ["rg", "-i", "-n", "-F", "--null", "--no-heading", "--glob", "*.md"]
    for t in ts:
        args += ["-e", t]
    out = subprocess.run(args + [root], capture_output=True, text=True, errors="replace").stdout
    scored = []
    for k, line in enumerate(out.splitlines()):
        path, _, rest = line.partition("\0")
        low = rest.lower()
        scored.append((-sum(t in low for t in ts), k, f"{os.path.relpath(path, root)}:{rest[:400]}"))
    scored.sort()
    return "\n".join(s for _, _, s in scored[:top]), 1


class FolderIndex:
    """The folder's paragraphs in a BM25 index: search without memory structure."""

    def __init__(self, root: str) -> None:
        self.idx = _Words()
        self.text: list[str] = []
        from engram.mind import Note
        for d, _, fs in os.walk(root):
            if "/." in d:
                continue
            for f in fs:
                if f.endswith(".md"):
                    rel = os.path.relpath(os.path.join(d, f), root)
                    with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
                        for c in chunks(fh.read(), "x/" + rel):
                            self.idx.put(len(self.text), Note(c.text, subject=c.subject))
                            self.text.append(c.text)

    def search(self, q: str, top: int = 8) -> tuple[str, int]:
        s = self.idx.scores(q)
        best = sorted(s, key=lambda i: -s[i])[:top]
        return "\n".join(self.text[i] for i in best), 1


# -------------------------------------------------------------- git side
def git(repo: str, *a: str) -> str:
    return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, errors="replace").stdout


def git_then(repo: str, vault: str, q: str, as_of: str, top: int = 3) -> tuple[str, int]:
    rev = git(repo, "rev-list", "-1", f"--before=@{int(parse_time(as_of))}", "HEAD").strip()
    ts = terms(q)
    args = ["grep", "-i", "-o", "-F", "--null"]
    for t in ts:
        args += ["-e", t]
    out = git(repo, *args, rev, "--", vault)
    per: dict[str, list] = {}
    for line in out.splitlines():
        bits = line.split("\0")
        if len(bits) < 2:
            continue
        path, m = bits[0], bits[-1]
        rec = per.setdefault(path, [set(), 0])
        rec[0].add(m.lower())
        rec[1] += 1
    ranked = sorted(per, key=lambda p: (-len(per[p][0]), -per[p][1], p))
    parts = ["\n".join(ranked[:20])]
    for p in ranked[:top]:
        parts.append(git(repo, "show", p)[:READ_CAP])  # p is "rev:path"
    return "\n".join(parts), 3 + min(top, len(ranked))


# -------------------------------------------------------------- scoring
def first(ctx: str, keys: list[str]) -> int:
    low = ctx.lower()
    pos = [low.find(k.lower()) for k in keys]
    pos = [p for p in pos if p >= 0]
    return min(pos) if pos else -1


def score(q: dict, ctx: str) -> dict:
    k = first(ctx, q["keys"])
    r = {"right": k >= 0}
    other = q.get("stale") or q.get("now")
    if other:
        o = first(ctx, other)
        r["misled"] = o >= 0 and (k < 0 or o < k)
    return r


def timed(fn, *a, reps: int = 3):
    best, out = None, None
    for _ in range(reps):
        t = time.perf_counter()
        out = fn(*a)
        d = time.perf_counter() - t
        best = d if best is None else min(best, d)
    return out, best


def main() -> None:
    repo = sys.argv[1]
    vault = sys.argv[2] if len(sys.argv) > 2 else "graphify-out/obsidian"
    tracked = sys.argv[3] if len(sys.argv) > 3 else vault + "/Tracking"
    print("=" * 78)
    print("A. The whole vault: tracking notes plus the generated code and ISA notes")
    print("=" * 78)
    run(repo, vault, tracked, "whole")
    print()
    print("=" * 78)
    print("B. Tracking notes only (handoff, decisions, checklist, knowledge, journal):")
    print("   the part that is memory; questions about code are expected to miss here")
    print("=" * 78)
    run(repo, tracked, tracked, "tracking")


def run(repo: str, vault: str, tracked: str, label: str) -> None:
    root = os.path.join(repo, vault)
    t = time.perf_counter()
    mind, box, rp, head_t = build(repo, vault, tracked)
    t_build = time.perf_counter() - t
    box[0] = head_t + 3600
    store = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"nova-{label}.engram")
    mind._cx.save(store)
    t = time.perf_counter()
    fidx = FolderIndex(root)
    t_fidx = time.perf_counter() - t
    n_files = sum(f.endswith(".md") for d, _, fs in os.walk(root) for f in fs)
    vault_bytes = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root)
                      for f in fs if f.endswith(".md"))
    print(f"vault: {n_files} files, {vault_bytes/1e6:.1f} MB; engram: {len(mind)} notes, "
          f"{os.path.getsize(store)/1e6:.1f} MB, built with history in {t_build:.1f} s "
          f"({rp.ops}); folder index {t_fidx:.1f} s")
    mind.recall("warm up", reinforce=False)

    methods = {
        "engram": lambda q: ("\n".join(h.line() for h in mind.recall(q["q"], limit=8, reinforce=False)), 1),
        "engram top40": lambda q: ("\n".join(h.line() for h in mind.recall(q["q"], limit=40, reinforce=False)), 1),
        "grep+read": lambda q: grep_read(root, q["q"]),
        "grep lines": lambda q: grep_lines(root, q["q"]),
        "folder+bm25": lambda q: fidx.search(q["q"]),
        "f+bm25 top40": lambda q: fidx.search(q["q"], 40),
    }
    then_methods = {
        "engram as_of": lambda q: ("\n".join(h.line() for h in mind.recall(q["q"], as_of=q["as_of"], limit=8)), 1),
        "git": lambda q: git_then(repo, vault, q["q"], q["as_of"]),
        "grep+read": lambda q: grep_read(root, q["q"]),
    }
    rows = []
    detail = []
    for kind, ms in (("now", methods), ("changed", methods), ("then", then_methods)):
        qs = [q for q in Q if q["kind"] == kind]
        for name, fn in ms.items():
            res, toks, secs, calls = [], [], [], []
            for q in qs:
                (ctx, nc), d = timed(fn, q)
                s = score(q, ctx)
                res.append(s)
                toks.append(tok(ctx))
                secs.append(d)
                calls.append(nc)
                detail.append((kind, name, q["q"], q.get("as_of", ""), s, tok(ctx)))
            rows.append((kind, name, len(qs), sum(r["right"] for r in res),
                         sum(r.get("misled", False) for r in res),
                         statistics.median(toks), sum(toks) / len(toks),
                         statistics.median(secs) * 1000, statistics.median(calls)))

    print("\nAnswers (median tokens and time per question; calls = tool calls an agent makes)")
    print(f"{'questions':10} {'method':13} {'right':>7} {'misled':>7} {'tok med':>8} {'tok avg':>8} "
          f"{'ms med':>8} {'calls':>6}")
    for kind, name, n, right, misled, tmed, tavg, ms, calls in rows:
        mis = f"{misled}" if kind != "now" else "-"
        print(f"{kind:10} {name:13} {right:>3}/{n:<3} {mis:>7} {tmed:>8.0f} {tavg:>8.0f} {ms:>8.2f} {calls:>6.0f}")

    # ---------------------------------------------------- session start
    print("\nSession start (what is loaded before any question; scored on the 'start' questions)")
    vroot = os.path.join(repo, tracked.rsplit("/", 1)[0])
    home = open(os.path.join(vroot, "Home.md"), encoding="utf-8").read()
    hand = open(os.path.join(vroot, "Tracking", "Handoff.md"), encoding="utf-8").read()
    starts = {
        "engram briefing 2,000 chars": mind.briefing(budget=2000),
        "engram briefing 8,000 chars": mind.briefing(budget=8000),
        "Home + top of Handoff (8,000 chars)": home + hand[:8000],
        "Home + Handoff, one full read": home + hand[:READ_CAP],
    }
    sq = [q for q in Q if q["kind"] == "start"]
    for name, ctx in starts.items():
        got = [q["q"] for q in sq if score(q, ctx)["right"]]
        print(f"  {name:38} {tok(ctx):>7} tokens  {len(got)}/{len(sq)} start questions")
    print(f"  (Handoff.md alone is {tok(hand):,} tokens)")

    with open(os.path.join(HERE, f"detail_{label}.txt"), "w") as f:
        for kind, name, q, a, s, tk in detail:
            f.write(f"{kind}\t{name}\t{a}\t{s}\t{tk}\t{q}\n")


if __name__ == "__main__":
    main()
