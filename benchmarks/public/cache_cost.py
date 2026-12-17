"""What each memory method costs once prompt caching is counted.

Raw token counts (agent_memory_compare.py, the vault test) treat every token
as full-price input. Anthropic's prompt caching changes that: a request whose
start matches an earlier request's start reads that part from the cache at a
small fraction of the price, and the new part is written to the cache at a
little more than the full price. This script replays the blocks each method
read (``--dump`` files) through that pricing.

Prices are Anthropic's published ones (platform.claude.com, pricing page,
checked 2026-12-17), as multiples of the base input price:

    fresh input 1.0   cache write 1.25 (5 minutes) or 2.0 (1 hour)
    cache read  0.05 on Claude Opus 5.5 and Sonnet 5.5, 0.1 on other models

Caching matches the prompt from its start (tools, system, messages, in
order) and only up to the first change, so where a block sits matters, not
just whether it was seen before.

Scenarios
---------
no cache        every request pays full price for its whole prompt.

one session     a Claude Code style conversation: system prompt and tools,
                anything loaded at session start, then for each question the
                user's message, the method's tool calls (each a new request
                with its result appended), and a few work requests. Each
                request reads everything before it from the cache and writes
                what was appended. Two ways to treat a file already in the
                conversation: the agent reads it again (re-read), or it skips
                it (read once; the best case for file reading).

new session, warm   every question starts a new session soon after the last,
                so the system prompt and the session-start blocks are still
                cached (needs the 1-hour cache, or sessions minutes apart).

new session, cold   every question starts a new session after the cache
                expired: everything is written again.

stateless       no conversation at all: each question is one request built as
                system prompt, session-start blocks, the method's blocks in
                the order it found them, then the question. A request reuses
                the longest start it shares with any earlier request (cached
                at every block boundary, all within the cache's lifetime). This
                is the setup where re-read files are cheapest, and the best
                case for them.

Output tokens cost the same for every method and are left out. Costs are in
"input-token equivalents" (a full-price input token is 1) and in US dollars
at Claude Sonnet 5.5's prices ($2 per million input tokens).

    python cache_cost.py BLOCKS.json [--session 10] [--work 4] [--work-tokens 1000] [--base 20000]
"""
from __future__ import annotations
import argparse, json, statistics

PRICES = {  # per million tokens, USD: input, 5-minute write, 1-hour write, cache read
    "Claude Sonnet 5.5": (2.00, 2.50, 4.00, 0.10),
    "Claude Opus 5.5": (4.00, 5.00, 8.00, 0.20),
}
READ_RATES = {"Opus/Sonnet 5.5 (0.05x)": 0.05, "other models (0.1x)": 0.1,
              "a reader's reported ~1/50 (0.02x, their claim, not a price)": 0.02}
WRITE = 1.25
CONTEXT = 200_000  # window to flag; Claude Code compacts before this


class Conversation:
    """One cached conversation: each request reads the previous prompt from the cache."""

    def __init__(self, read: float, write: float, cached: bool = True) -> None:
        self.read, self.write, self.cached = read, write, cached
        self.len = 0          # tokens in the prompt so far
        self.at_last = 0      # prompt length at the previous request (what the cache holds)
        self.cost = 0.0
        self.requests = 0
        self.peak = 0

    def add(self, n: int) -> None:
        self.len += n

    def request(self) -> None:
        if self.cached:
            self.cost += self.read * self.at_last + self.write * (self.len - self.at_last)
        else:
            self.cost += self.len
        self.at_last = self.len
        self.requests += 1
        self.peak = max(self.peak, self.len)


def run_session(questions, method, a, read, *, warm_start: bool, read_once: bool, cached: bool = True):
    """Cost of one session holding these questions, for one method."""
    c = Conversation(read, WRITE, cached)
    start = questions[0][method]["start"]
    pre = a.base + sum(t for _, t in start)
    c.add(pre)
    if warm_start:  # system prompt and start blocks are still in the cache from the last session
        c.at_last = pre
    seen: set[str] = set()
    for q in questions:
        c.add(a.user)
        c.request()  # the model reads the question and calls its first tool
        for call in q[method]["calls"]:
            blocks = [(b, t) for b, t in call if not (read_once and b in seen)]
            if not blocks:
                continue  # nothing new to read: the agent skips this call
            seen.update(b for b, _ in blocks)
            c.add(a.call + sum(t for _, t in blocks))
            c.request()
        for _ in range(a.work):
            c.add(a.work_tokens)
            c.request()
    return c


def stateless(questions, method, a, read):
    """One request per question; any earlier request's start can be reused.

    Best case for reuse: the method's blocks are put in a fixed order, the ones
    most questions share first, so repeated files line up at the same spot."""
    uses: dict[str, int] = {}
    for q in questions:
        for b in {b for call in q[method]["calls"] for b, _ in call}:
            uses[b] = uses.get(b, 0) + 1
    cache: set[tuple] = set()
    cost = 0.0
    for q in questions:
        mem = {b: t for call in q[method]["calls"] for b, t in call}
        blocks = [("base", a.base)] + [tuple(b) for b in q[method]["start"]]
        blocks += sorted(mem.items(), key=lambda bt: (-uses[bt[0]], bt[0]))
        blocks.append((f"question {id(q)}", a.user))
        hit, key = 0, ()
        matched = True
        for b, t in blocks:
            key = key + (b,)
            if matched and key in cache:
                hit += t
            else:
                matched = False
            cache.add(key)
        total = sum(t for _, t in blocks)
        cost += read * hit + WRITE * (total - hit)
    return cost / len(questions)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("blocks")
    ap.add_argument("--session", type=int, default=10, help="questions in one session")
    ap.add_argument("--work", type=int, default=4, help="work requests after each answer is found")
    ap.add_argument("--work-tokens", type=int, default=1000, help="tokens each work request adds")
    ap.add_argument("--base", type=int, default=20000, help="system prompt and tools")
    ap.add_argument("--user", type=int, default=50, help="tokens in each question")
    ap.add_argument("--call", type=int, default=60, help="tokens in each tool call the model writes")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    data = json.load(open(a.blocks))
    qs = data["questions"]
    methods = list(qs[0])
    n = a.session if data.get("sessions") != "one per question" else 1
    if n == 1:  # each question has its own history: its blocks are its own
        for i, q in enumerate(qs):
            for r in q.values():
                r["start"] = [[f"{i}:{b}", t] for b, t in r["start"]]
                r["calls"] = [[[f"{i}:{b}", t] for b, t in call] for call in r["calls"]]
    sessions = [qs[i:i + n] for i in range(0, len(qs), n)]
    none = {"start": [], "calls": [], "found": False}
    for q in qs:
        q["no memory"] = none
    print(f"{data['dataset']}: {len(qs)} questions, sessions of {n}, {a.work} work requests of "
          f"{a.work_tokens} tokens after each, system prompt and tools {a.base} tokens")
    out = {}
    for rname, read in READ_RATES.items():
        print(f"\nCache read at {rname}; write {WRITE}x. Input-token equivalents per question "
              f"(the part memory adds: total minus the same session with no memory)")
        print(f"{'method':22}{'right':>7}{'raw tok':>9}{'no cache':>10}{'re-read':>10}{'read once':>11}"
              f"{'warm new':>10}{'cold new':>10}{'stateless':>11}{'peak ctx':>10}")
        res = {}
        for m in ["no memory"] + methods:
            def per_q(**kw):
                cs = [run_session(s, m, a, read, **kw) for s in sessions]
                return sum(c.cost for c in cs) / len(qs), max(c.peak for c in cs)
            raw = statistics.median(sum(t for _, t in q[m]["start"]) + sum(t for c in q[m]["calls"] for _, t in c)
                                    for q in qs)
            r = {"raw": raw, "right": sum(q[m]["found"] for q in qs) / len(qs)}
            r["no cache"], _ = per_q(warm_start=False, read_once=False, cached=False)
            r["re-read"], r["peak"] = per_q(warm_start=False, read_once=False)
            r["read once"], _ = per_q(warm_start=False, read_once=True)
            one = [[q] for q in qs]
            r["warm new"] = sum(run_session(s, m, a, read, warm_start=True, read_once=False).cost for s in one) / len(qs)
            r["cold new"] = sum(run_session(s, m, a, read, warm_start=False, read_once=False).cost for s in one) / len(qs)
            r["stateless"] = stateless(qs, m, a, read)
            res[m] = r
        keys = ["no cache", "re-read", "read once", "warm new", "cold new", "stateless"]
        for m, r in res.items():
            if m == "no memory":
                continue
            extra = {k: r[k] - res["no memory"][k] for k in keys}
            r["extra"] = extra
            flag = "  over 200k" if r["peak"] > CONTEXT else ""
            print(f"{m[:22]:22}{r['right']*100:6.1f}%{r['raw']:9.0f}" + "".join(f"{extra[k]:>10.0f}" for k in keys[:2])
                  + f"{extra['read once']:>11.0f}{extra['warm new']:>10.0f}{extra['cold new']:>10.0f}"
                  + f"{extra['stateless']:>11.0f}{r['peak']:>10.0f}{flag}")
        eng = next((m for m in methods if m.startswith("engram")), None)
        if eng:
            print(f"  ratio to {eng}: " + "; ".join(
                f"{m}: " + ", ".join(f"{k} {r['extra'][k] / res[eng]['extra'][k]:.1f}x" for k in keys)
                for m, r in res.items() if m not in ("no memory", eng)))
        out[rname] = res
    p = PRICES["Claude Sonnet 5.5"][0] / 1e6
    print(f"\nUS dollars per 1,000 questions on Claude Sonnet 5.5 (cache read 0.05x), memory's part only:")
    for m, r in out["Opus/Sonnet 5.5 (0.05x)"].items():
        if m != "no memory":
            print(f"  {m[:22]:22}" + "  ".join(f"{k} ${r['extra'][k] * p * 1000:.2f}" for k in r["extra"]))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
