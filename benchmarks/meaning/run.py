"""hit@1 / hit@5 / hit@10 on the paraphrase questions, for a store.

    python3 benchmarks/meaning/run.py STORE SET [--embed SPEC]

With --embed (fastembed, st:MODEL or ollama:MODEL) recall mixes in meaning;
the first run embeds every note and keeps the vectors beside the store.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from engram import Mind  # noqa: E402
from questions import SETS  # noqa: E402

def run(store, qs, **kw):
    m = Mind(store, **kw)
    ranks = []
    t = time.perf_counter()
    for q, key in qs:
        hits = m.recall(q, limit=10, reinforce=False)
        r = next((n for n, h in enumerate(hits, 1) if key in h.note.text), None)
        ranks.append(r)
    dt = time.perf_counter() - t
    at = lambda k: sum(1 for r in ranks if r and r <= k)
    return ranks, at(1), at(5), at(10), dt

if __name__ == "__main__":
    store, which = sys.argv[1], sys.argv[2]
    qs = SETS[which]
    kw = {}
    if "--embed" in sys.argv:
        from engram.meaning import embedder
        emb = embedder(sys.argv[sys.argv.index("--embed") + 1])
        with Mind(store, embed=emb) as m:
            print("embedded", m.embed_notes(), "notes")
        kw["embed"] = emb
    ranks, a1, a5, a10, dt = run(store, qs, **kw)
    print(f"{which}: hit@1 {a1}/{len(qs)}  hit@5 {a5}/{len(qs)}  hit@10 {a10}/{len(qs)}  {dt:.2f}s")
    print("ranks:", ranks)
