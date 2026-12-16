"""LongMemEval-S retrieval: does Engram find the chat sessions that hold the answer?

    python3 benchmarks/public/longmemeval.py longmemeval_s_cleaned.json [--unit turn|session]
        [--method engram|bm25] [--embed SPEC] [--limit N] [--sample N]

Data: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (MIT).
Each question gets a fresh, in-memory store holding its ~50 history sessions,
remembered in order with the clock at each session's date; the question is
asked with the clock at the question's date. Sessions are ranked by their
first note in the results. The 30 abstention questions are skipped, as in the
paper. Retrieval only: no answer is generated.

Metrics (session level): recall_any@k (some gold session in the top k) and
recall_all@k (every gold session in the top k), and NDCG@k.
"""
from __future__ import annotations
import argparse, json, math, os, re, sys, time, collections
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from engram import Mind  # noqa: E402

def when(s: str) -> float:
    return datetime.strptime(re.sub(r" \(\w+\)", "", s), "%Y/%m/%d %H:%M").timestamp()

class Clock:
    t = 0.0
    def __call__(self) -> float:
        return self.t

TOK = re.compile(r"[a-z0-9]+")
STOP = set("a an the and or of to in on for is are was were be been i you it my me we do did does what which how when where who that this with at as by from have has had can could would should will your our".split())

def toks(s):
    return [w for w in TOK.findall(s.lower()) if w not in STOP]

def bm25_rank(docs, query, k1=1.2, b=0.75):
    tf = [collections.Counter(toks(d)) for d in docs]
    n = len(docs); avg = sum(sum(t.values()) for t in tf) / max(n, 1)
    df = collections.Counter(w for t in tf for w in t)
    q = toks(query)
    def score(t):
        L = sum(t.values()); s = 0.0
        for w in q:
            f = t.get(w)
            if f:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * L / avg))
        return s
    sc = [score(t) for t in tf]
    return sorted(range(n), key=lambda i: -sc[i])

def units(item, unit):
    out = []  # (text, session id, time)
    for sid, date, sess in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
        t = when(date)
        if unit == "session":
            out.append(("\n".join(f'{x["role"]}: {x["content"]}' for x in sess), sid, t))
        else:
            for x in sess:
                if x["content"].strip():
                    out.append((x["content"], sid, t))
    return out

def rank_sessions(item, unit, method, emb, limit):
    us = units(item, unit)
    if method == "bm25":
        order = [us[i][1] for i in bm25_rank([u[0] for u in us], item["question"])]
    else:
        clock = Clock()
        m = Mind(None, clock=clock, embed=emb)
        sid_of = {}
        with m.batch():
            for i, (text, sid, t) in enumerate(us):
                clock.t = t
                nid = m.remember(text, source=sid, merge=False)
                sid_of[nid] = sid
        clock.t = when(item["question_date"])
        hits = m.recall(item["question"], limit=limit, reinforce=False)
        order = [sid_of[h.id] for h in hits]
    seen, out = set(), []
    for s in order:
        if s not in seen:
            seen.add(s); out.append(s)
    return out

def ndcg(ranked, gold, k):
    dcg = sum(1 / math.log2(i + 2) for i, s in enumerate(ranked[:k]) if s in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--unit", default="turn")
    ap.add_argument("--method", default="engram"); ap.add_argument("--embed", default="")
    ap.add_argument("--limit", type=int, default=200); ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    emb = None
    if a.embed:
        from engram.meaning import embedder
        emb = embedder(a.embed)
    data = [q for q in json.load(open(a.data)) if not q["question_id"].endswith("_abs")]
    if a.sample:
        data = data[::max(1, len(data) // a.sample)][:a.sample]
    ks = (1, 3, 5, 10)
    tot = collections.defaultdict(float); by = collections.defaultdict(lambda: collections.defaultdict(float)); cnt = collections.Counter()
    t0 = time.perf_counter()
    for n, q in enumerate(data, 1):
        r = rank_sessions(q, a.unit, a.method, emb, a.limit)
        gold = set(q["answer_session_ids"])
        row = {}
        for k in ks:
            row[f"any@{k}"] = float(bool(gold & set(r[:k])))
            row[f"all@{k}"] = float(gold <= set(r[:k]))
        row["ndcg@10"] = ndcg(r, gold, 10)
        for key, v in row.items():
            tot[key] += v; by[q["question_type"]][key] += v
        cnt[q["question_type"]] += 1
        if n % 50 == 0:
            print(f"  {n}/{len(data)} {time.perf_counter()-t0:.0f}s any@5 {tot['any@5']/n:.3f} all@5 {tot['all@5']/n:.3f}", flush=True)
    N = len(data)
    print(f"LongMemEval-S, {N} questions, unit={a.unit}, method={a.method}, embed={a.embed or 'none'}, {time.perf_counter()-t0:.0f}s")
    print("  " + "  ".join(f"{k} {tot[k]/N:.3f}" for k in sorted(tot)))
    for t in sorted(cnt):
        print(f"  {t:27} n={cnt[t]:3}  any@5 {by[t]['any@5']/cnt[t]:.3f}  all@5 {by[t]['all@5']/cnt[t]:.3f}  all@10 {by[t]['all@10']/cnt[t]:.3f}")

if __name__ == "__main__":
    main()
