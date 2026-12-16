"""PersonaMem (Jiang et al. 2025, MIT): can memory alone pick the reply that fits the user now?

PersonaMem gives long simulated chats between one user and an assistant
(therapy, dating, family, music, travel...). The user's tastes change over
the sessions. Each question is a new user message with four candidate
replies: one fits who the user is *now*; the others lean on an old
preference, a wrong fact or nothing at all. Language models read the whole
chat and pick one; frontier models score around 50%.

There is no language model here. Every user message up to the question is
remembered in order (one minute apart, a day between sessions). Each option
is cut down to the words that set it apart from the other three, recall is
asked with those words, and the option whose best match scores highest is
picked by how much of it that match actually says, ties going to the newer
note, so a newer "I've come to love it" can beat an older "I can't stand it".
Ties left over count as a share of a right answer. Chance is 25%.

    python personamem.py questions_32k.csv shared_contexts_32k.jsonl [--method engram|bm25] [--embed fastembed]

Data: https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1 (MIT).
"""
from __future__ import annotations
import argparse, ast, collections, csv, json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from engram import Mind  # noqa: E402
from longmemeval import Clock, bm25_rank, toks  # noqa: E402

OPT = re.compile(r"^\(([a-d])\)\s*")


def options(raw: str) -> list[str]:
    try:
        xs = json.loads(raw)
    except ValueError:
        xs = ast.literal_eval(raw)
    return [OPT.sub("", x) for x in xs]


def distinct(opts: list[str]) -> list[str]:
    """Each option's words that are not in every option."""
    sets = [set(toks(o)) for o in opts]
    common = set.intersection(*sets)
    return [" ".join(w for w in toks(o) if w not in common) for o in opts]


def user_notes(ctx: list[dict], end: int) -> list[tuple[str, float]]:
    out, t, day = [], 0.0, 0
    for i, m in enumerate(ctx[: end + 1]):
        if m["role"] == "system":
            day += 1
            continue
        t = day * 86400 + i * 60
        if m["role"] == "user":
            text = re.sub(r"^User:\s*", "", m["content"]).strip()
            if text:
                out.append((text, t))
    return out


class Cached:
    """Wraps an embedder so repeated texts are embedded once."""

    def __init__(self, inner):
        self.inner, self.memo = inner, {}
        self.dim = getattr(inner, "dim", None)
        self.name = getattr(inner, "name", "cached")

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def embed(self, texts):
        new = [t for t in dict.fromkeys(texts) if t not in self.memo]
        if new:
            for t, v in zip(new, self.inner.embed(new)):
                self.memo[t] = v
        return [self.memo[t] for t in texts]


def pick(notes, opts, method, emb):
    keys = distinct(opts)
    if method == "bm25":
        docs = [n[0] for n in notes]
        scores = []
        for k in keys:
            if not k:
                scores.append(0.0); continue
            order = bm25_rank(docs, k)
            # bm25_rank gives order only; score by the overlap of the best doc
            best = docs[order[0]] if order else ""
            scores.append(len(set(toks(k)) & set(toks(best))) / max(len(set(toks(k))), 1))
        return scores
    clock = Clock()
    m = Mind(None, clock=clock, embed=emb)
    with m.batch():
        for text, t in notes:
            clock.t = t
            m.remember(text, merge=False)
    clock.t = notes[-1][1] + 600 if notes else 0
    scores = []
    for k in keys:
        if not k:
            scores.append(0.0); continue
        hits = m.recall(k, limit=3, reinforce=False)
        if not hits:
            scores.append(0.0); continue
        # recall's score is scaled within one query, so compare options by how
        # much of each option the best match actually says, and break ties
        # toward the newer note (the user's current state)
        h = hits[0]
        kw = set(toks(k))
        overlap = len(kw & set(toks(h.note.text))) / max(len(kw), 1)
        scores.append(overlap + h.created * 1e-12)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions"); ap.add_argument("contexts")
    ap.add_argument("--method", default="engram"); ap.add_argument("--embed", default="")
    ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    emb = None
    if a.embed:
        from engram.meaning import embedder
        emb = Cached(embedder(a.embed))
    rows = list(csv.DictReader(open(a.questions, encoding="utf-8")))
    if a.sample:
        rows = rows[:: a.sample]
    ctx = {}
    for line in open(a.contexts, encoding="utf-8"):
        ctx.update(json.loads(line))
    right = collections.Counter(); seen = collections.Counter()
    t0 = time.time()
    for r in rows:
        opts = options(r["all_options"])
        gold = "abcd".index(r["correct_answer"].strip("() "))
        notes = user_notes(ctx[r["shared_context_id"]], int(r["end_index_in_shared_context"]))
        sc = pick(notes, opts, a.method, emb)
        top = max(sc)
        winners = [i for i, s in enumerate(sc) if s == top]
        credit = 1 / len(winners) if gold in winners else 0.0
        for k in (r["question_type"], "all"):
            right[k] += credit; seen[k] += 1
    print(f"PersonaMem 32k, method={a.method} embed={a.embed or 'none'}, {seen['all']} questions, {time.time()-t0:.0f}s")
    for k in sorted(seen, key=lambda k: (k != "all", k)):
        print(f"  {k:45s} {right[k]/seen[k]*100:5.1f}%  (n={seen[k]})")


if __name__ == "__main__":
    main()
