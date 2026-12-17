"""How much of the answer reaches the model, and at what token cost?

Reproductions (not the products themselves) of how coding agents remember,
run on LongMemEval-S (MIT) next to Engram. No language model is called:
each method decides what text the model would see, and we check whether
every turn that holds the answer (LongMemEval marks them ``has_answer``) is
in that text. Tokens are characters / 4.

Methods
-------
whole history   Paste every session into the prompt (the ceiling, ~120k tokens).

stock memory    How Claude Code auto memory, Codex memories and Antigravity
                rules/knowledge are documented to work: a small index file is
                loaded at session start (Claude Code: first 200 lines or 25 KB
                of MEMORY.md; Codex: AGENTS.md up to 32 KiB plus a truncated
                memory summary; Antigravity: always-on rules, 24 KB a file,
                20k tokens in all), and the agent opens topic files on demand.
                Here each session is a topic file and the index has one line
                per session (its date and its 15 most distinctive words,
                standing in for an agent-written title). The agent
                ranks index lines against the question (BM25) and reads the top
                ``--files`` topic files whole. With ~50 sessions the index
                fits every tool's budget, so the three behave the same here.

vault + grep    The agent searching an Obsidian vault with its file tools:
                one Markdown file per session; the question's keywords are
                grepped (file names only), files are ranked by how many
                keywords they contain, and the top ``--files`` are read whole.

engram          One note per turn, remembered at its session's date;
                ``recall(question, limit=--notes)``; the model sees those notes.

    python agent_memory_compare.py longmemeval_s_cleaned.json [--files 3] [--notes 20] [--embed fastembed] [--sample N]
"""
from __future__ import annotations
import argparse, collections, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from engram import Mind  # noqa: E402
from longmemeval import Clock, bm25_rank, toks, when  # noqa: E402


LAST: dict = {}  # blocks the last method call read: {"start": [[id, tokens]], "calls": [[[id, tokens], ...], ...]}


def tok(n_chars: int) -> int:
    return n_chars // 4


def session_file(date, sess):
    return f"# {date}\n\n" + "\n\n".join(f'**{t["role"]}:** {t["content"]}' for t in sess)


def evidence(item):
    """(session index, turn index) of every turn marked as holding the answer."""
    return {(i, j) for i, s in enumerate(item["haystack_sessions"]) for j, t in enumerate(s) if t.get("has_answer")}


def whole(item, ev, a):
    files = [session_file(d, s) for d, s in zip(item["haystack_dates"], item["haystack_sessions"])]
    LAST["start"], LAST["calls"] = [[f"s{i}", tok(len(f))] for i, f in enumerate(files)], []
    return True, tok(sum(len(f) for f in files))


def read_files(item, ev, order, a, extra_chars=0):
    files = [session_file(d, s) for d, s in zip(item["haystack_dates"], item["haystack_sessions"])]
    picked = order[: a.files]
    ok = all(i in picked for i, _ in ev)
    LAST["calls"] += [[[f"s{i}", tok(len(files[i]))]] for i in picked]
    return ok, tok(extra_chars + sum(len(files[i]) for i in picked))


def stock(item, ev, a):
    # one index line per session: its date and its 15 most distinctive words
    # (tf-idf over the history), an extractive stand-in for the short title an
    # agent writes for each memory
    docs = [collections.Counter(toks(" ".join(t["content"] for t in s))) for s in item["haystack_sessions"]]
    df = collections.Counter(w for d in docs for w in d)
    n = len(docs)
    lines = []
    for d, c in zip(item["haystack_dates"], docs):
        top = sorted(c, key=lambda w: -c[w] * math.log(n / df[w] + 1))[:15]
        lines.append(f"- {d}: {' '.join(top)}")
    index = "\n".join(lines)[:25_000]  # tightest documented start-up budget (Claude Code)
    kept = index.count("\n") + 1
    order = [i for i in bm25_rank(lines[:kept], item["question"])]
    LAST["start"], LAST["calls"] = [["index", tok(len(index))]], []
    return read_files(item, ev, order, a, extra_chars=len(index))


def grep(item, ev, a):
    files = [session_file(d, s).lower() for d, s in zip(item["haystack_dates"], item["haystack_sessions"])]
    kws = list(dict.fromkeys(toks(item["question"])))
    hits = [sum(1 for k in kws if k in f) for f in files]
    order = sorted(range(len(files)), key=lambda i: -hits[i])
    listing = sum(len(f"session_{i}.md\n") for k in kws for i, f in enumerate(files) if k in f)
    LAST["start"], LAST["calls"] = [], [[["listing", tok(listing)]]]
    return read_files(item, ev, order, a, extra_chars=listing)


def engram(item, ev, a, emb=None):
    clock = Clock()
    m = Mind(None, clock=clock, embed=emb)
    where = {}
    with m.batch():
        for i, (d, s) in enumerate(zip(item["haystack_dates"], item["haystack_sessions"])):
            clock.t = when(d)
            for j, t in enumerate(s):
                if t["content"].strip():
                    where[m.remember(t["content"], source=f"{d}", merge=False)] = (i, j)
    clock.t = when(item["question_date"])
    hits = m.recall(item["question"], limit=a.notes, reinforce=False)
    seen = {where[h.id] for h in hits}
    LAST["start"] = [["briefing", tok(len(m.briefing(budget=3000)))]]  # the plugin's session-start briefing
    LAST["calls"] = [[[f"n{h.id}", tok(len(h.note.text) + 30)] for h in hits]]
    return ev <= seen, tok(sum(len(h.note.text) + 30 for h in hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--files", type=int, default=3)
    ap.add_argument("--notes", type=int, default=20); ap.add_argument("--embed", default="")
    ap.add_argument("--sample", type=int, default=0); ap.add_argument("--json", default="")
    ap.add_argument("--dump", default="", help="write the blocks each method read, for cache_cost.py")
    a = ap.parse_args()
    emb = None
    if a.embed:
        from engram.meaning import embedder
        emb = embedder(a.embed)
    data = [x for x in json.load(open(a.data)) if not x["question_id"].endswith("_abs")]
    data = [x for x in data if evidence(x)]
    if a.sample:
        data = data[:: a.sample]
    methods = {"whole history": whole, "stock memory (index + topic files)": stock,
               "vault + grep + read": grep, "engram": lambda i, e, a: engram(i, e, a, emb)}
    res = {k: {"ok": collections.Counter(), "n": collections.Counter(), "tokens": []} for k in methods}
    t0 = time.time()
    dump = []
    for item in data:
        ev = evidence(item)
        row = {}
        for name, f in methods.items():
            LAST.clear(); LAST.update(start=[], calls=[])
            ok, t = f(item, ev, a)
            row[name] = {"start": LAST["start"], "calls": LAST["calls"], "found": ok}
            for k in ("all", item["question_type"]):
                res[name]["ok"][k] += ok; res[name]["n"][k] += 1
            res[name]["tokens"].append(t)
        dump.append(row)
    if a.dump:
        json.dump({"dataset": f"LongMemEval-S, files={a.files} notes={a.notes}", "sessions": "one per question",
                   "questions": dump}, open(a.dump, "w"))
    out = {}
    print(f"LongMemEval-S, {len(data)} questions with marked answer turns, files={a.files} notes={a.notes} embed={a.embed or 'none'} ({time.time()-t0:.0f}s)")
    for name, r in res.items():
        tks = sorted(r["tokens"]); med = tks[len(tks) // 2]
        out[name] = {"found": {k: r["ok"][k] / r["n"][k] for k in r["n"]}, "n": dict(r["n"]), "median_tokens": med,
                     "mean_tokens": sum(tks) / len(tks)}
        print(f"  {name:38s} answer in view {r['ok']['all']/r['n']['all']*100:5.1f}%   median tokens {med:7d}")
        for k in sorted(r["n"]):
            if k != "all":
                print(f"      {k:32s} {r['ok'][k]/r['n'][k]*100:5.1f}%  (n={r['n'][k]})")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
