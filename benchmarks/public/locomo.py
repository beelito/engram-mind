"""LoCoMo retrieval: does Engram find the dialog turns that hold the answer?

    python3 benchmarks/public/locomo.py locomo10.json [--method engram|bm25] [--embed SPEC]

Data: https://github.com/snap-research/locomo (CC BY-NC 4.0; not included here).
Each of the 10 conversations (about 300 turns over up to 35 sessions) goes
into a fresh in-memory store, one note per turn ("Speaker: text", with the
shared photo's caption), remembered with the clock at its session's date.
Every question with evidence turns in categories 1 to 4 (single-hop,
temporal, open-domain, multi-hop; the adversarial category 5 has no answer)
is asked at the end. Recall@k is the share of a question's evidence turns in
the top k, averaged, as the LoCoMo paper reports for its retrievers.
"""
from __future__ import annotations
import argparse, collections, json, os, sys, time
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from engram import Mind  # noqa: E402
from longmemeval import Clock, bm25_rank  # noqa: E402

CAT = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}

def when(s):
    return datetime.strptime(s.strip(), "%I:%M %p on %d %B, %Y").timestamp()

def turns(conv):
    out = []
    n = 1
    while f"session_{n}" in conv:
        t = when(conv[f"session_{n}_date_time"])
        for x in conv[f"session_{n}"]:
            text = f'{x["speaker"]}: {x.get("text", "")}'
            if x.get("blip_caption"):
                text += f' [shares a photo of {x["blip_caption"]}]'
            out.append((x["dia_id"], text, t))
        n += 1
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--method", default="engram"); ap.add_argument("--embed", default="")
    a = ap.parse_args()
    emb = None
    if a.embed:
        from engram.meaning import embedder
        emb = embedder(a.embed)
    ks = (5, 10, 25, 50)
    tot = collections.defaultdict(float); by = collections.defaultdict(lambda: collections.defaultdict(float)); cnt = collections.Counter()
    t0 = time.perf_counter(); N = 0
    for conv in json.load(open(a.data)):
        ts = turns(conv["conversation"])
        if a.method == "engram":
            clock = Clock(); m = Mind(None, clock=clock, embed=emb); dia = {}
            with m.batch():
                for d, text, t in ts:
                    clock.t = t
                    dia[m.remember(text, source=d, merge=False)] = d
            clock.t = ts[-1][2] + 86400
            ask = lambda q: [dia[h.id] for h in m.recall(q, limit=50, reinforce=False)]
        else:
            docs = [x[1] for x in ts]
            ask = lambda q: [ts[i][0] for i in bm25_rank(docs, q)[:50]]
        for qa in conv["qa"]:
            if qa.get("category") not in CAT or not qa.get("evidence"):
                continue
            gold = set(e.strip() for e in qa["evidence"])
            got = ask(qa["question"])
            c = CAT[qa["category"]]; cnt[c] += 1; N += 1
            for k in ks:
                r = len(gold & set(got[:k])) / len(gold)
                tot[k] += r; by[c][k] += r
    print(f"LoCoMo, {N} questions, method={a.method}, embed={a.embed or 'none'}, {time.perf_counter()-t0:.0f}s")
    print("  overall      " + "  ".join(f"R@{k} {100*tot[k]/N:.1f}" for k in ks))
    for c in CAT.values():
        print(f"  {c:12} " + "  ".join(f"R@{k} {100*by[c][k]/cnt[c]:.1f}" for k in ks) + f"  (n={cnt[c]})")

if __name__ == "__main__":
    main()
