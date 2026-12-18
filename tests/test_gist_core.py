"""The compiled near-repeat and correction searches give Python's answers.

similar() and corrections() run twice on the same memories, once with the
core's Gists and once with mind.py's own Python, and must agree to the last
bit: the same groups and pairs, the same scores."""
import random
import string
import sys

import pytest

from engram import Mind, _kernels
from engram import mind as M

core = pytest.importorskip("engram_core")
pytestmark = pytest.mark.skipif(_kernels.Gists is None, reason="compiled core without GIST")

WORDS = ("deploy staging production nightly server cache build release dentist monday friday "
         "dec jan may today tomorrow not never isn't can't uses called named prefers likes "
         "kept lives listing listings listed boxes watches running quickly the a of and AND OR "
         "read_csr write_csr net.c v2.1 core.v dep_earlier Meteor Aurora engram tablet stylus "
         "price 42 3.5 10:30 2026-12-18 1,000 x86 alpha beta gamma delta epsilon zeta eta theta").split()


def _texts(n, seed):
    g = random.Random(seed)
    out, recent = [], []
    for i in range(n):
        r = g.random()
        if recent and r < 0.35:  # a near repeat or a changed detail of a recent note
            w = g.choice(recent).split()
            op = g.random()
            if op < 0.4:
                w[g.randrange(len(w))] = g.choice(WORDS)
            elif op < 0.7:
                w.insert(g.randrange(len(w) + 1), g.choice(WORDS))
            elif len(w) > 3:
                w.pop(g.randrange(len(w)))
            t = " ".join(w)
        else:
            t = " ".join(g.choice(WORDS) for _ in range(g.randint(3, 9)))
        if g.random() < 0.08:
            t = f"[{g.choice(['Handoff > Next', 'Notes', 'Plan  >  Week'])}] " + t
        if g.random() < 0.03:
            t = "| " + t + " |"
        if g.random() < 0.05:
            t += " caf\u00e9 \u2019s na\u00efve"
        recent.append(t)
        recent = recent[-30:]
        out.append(t)
    return out


def _mind(n, seed):
    g = random.Random(seed + 1)
    m = Mind()
    t = [1_000_000.0]

    def clock():
        t[0] += g.choice([0.2, 5.0, 60.0])
        return t[0]

    m.clock = clock
    with m.batch():
        for text in _texts(n, seed):
            m.remember(text, kind=g.choice(["fact", "fact", "decision"]),
                       subject=g.choice(["", "Meteor", "meteor", "Aurora"]), merge=False)
    for nid in g.sample(m._ids(), 5):
        m.update(nid, status="outdated")
    return m


def _both(m, fn):
    got = fn(m)
    keep = _kernels.Gists
    _kernels.Gists = None
    try:
        want = fn(m)
    finally:
        _kernels.Gists = keep
    return got, want


def _groups(gs):
    return [[(h.id, h.score) for h in g] for g in gs]


@pytest.mark.parametrize("seed", range(6))
def test_similar_matches_python(seed):
    m = _mind(600, seed)
    for th in (0.5, 0.75, 0.9):
        got, want = _both(m, lambda m: _groups(m.similar(threshold=th)))
        assert got == want


@pytest.mark.parametrize("seed", range(6))
def test_corrections_matches_python(seed):
    m = _mind(600, seed)
    got, want = _both(m, lambda m: [((a.id, a.score), (b.id, b.score)) for a, b in m.corrections()])
    assert got == want


def test_sleep_and_dedupe_match_python():
    a, b = _mind(500, 11), _mind(500, 11)
    keep = _kernels.Gists
    try:
        ra = a.sleep()
        _kernels.Gists = None
        rb = b.sleep()
    finally:
        _kernels.Gists = keep
    assert ra.folded == rb.folded
    assert [h.id for h in ra.faded] == [h.id for h in rb.faded]


def test_gist_words_match_python():
    texts = _texts(800, 3) + ["", "A I x", "The AND Or OR", "read_csr.v2 _x x_ a..b a.b.", "Listings boxes es ss",
                              "isn't SHOUT 9 99 a1 A1", "\u00e9t\u00e9 na\u00efve", "x" * 50,
                              "Perch\u00e9 la citt\u00e0 \u00e8 bella", "\u041c\u043e\u0441\u043a\u0432\u0430 2024 \u0661\u0662",
                              "\u6771\u4eac\u306b\u884c\u304d\u307e\u3057\u305f read_csr", "Caf\u00e9 CAF\u00c9 THE"]
    g = M._gists(texts)
    for k, t in enumerate(texts):
        assert sorted(g.words(k)) == sorted(M._gist(t)), t


def _canon(t):
    return "\x01".join(t[0]) + "\x02" + "\x01".join(t[1]) + "\x02" + ("1" if t[2] else "0")


def test_guards_match_python():
    g = random.Random(5)
    pool = ["mon", "monday", "Mondays", "tues", "wednesday", "thurs", "satur", "sunday1", "may", "Dec", "sept",
            "today", "no", "not", "never", "cannot", "isn't", "can't", "don't", "n't", "nt", "won'tx", "_no_",
            "1", "1.2", "1..2", "3/4/2026", "10:30", "2,000", "1-2-", "x9", "9x", "a_1", "'t", "n'", ",", ".", "-"]
    texts = []
    for _ in range(3000):
        parts = [g.choice(pool) if g.random() < 0.7 else "".join(g.choice(string.printable[:94])
                                                                   for _ in range(g.randint(1, 4)))
                 for _ in range(g.randint(0, 8))]
        texts.append("".join(g.choice([" ", "", ",", ".", "'", "_", "\t"]) + p for p in parts))
    texts += ["caf\u00e9 monday", ""]
    codes, keys = _kernels.guards(texts)
    codes = M._u32(codes)
    for t, c in zip(texts, codes):
        if not t.isascii():
            assert c == 0xFFFFFFFF
            continue
        assert keys[c] == _canon(M._guard(t)), t


def test_sum_matches_python():
    g = random.Random(2)
    for _ in range(2000):
        xs = [g.random() * 10 ** g.randint(-8, 8) for _ in range(g.randint(0, 12))]
        assert core.py_sum(xs, M._SUM_COMPENSATED) == sum(xs)


def test_fields_match_values():
    m = _mind(200, 1)
    ids = m._ids()
    texts, kinds, subjects = m._fields(ids, 0, 1, 2)
    for i, t, k, s in zip(ids, texts, kinds, subjects):
        n = m._val(i)
        assert (t, k, s) == (n.text, n.kind, n.subject)


@pytest.mark.parametrize("seed", range(6))
def test_correction_pairs_match_python(seed):
    m = _mind(600, seed)
    m._fresh()
    hidden = m._where(status="outdated")
    got = sorted(m._corrections_core(hidden))
    want = sorted(m._corrections_py(hidden))
    assert len(want) > 5
    assert got == want


def test_core_words_match_python():
    texts = _texts(800, 4) + ["Monday 1st mondays satur sept may isn't never 2x v2.1 today_x mon.x", "luned\u00ec 3 \u0661\u0662 \u00b2 non n\u00e9 \u0441\u0435\u0433\u043e\u0434\u043d\u044f"]
    a = M._gists(texts)
    a.drop_core_words(M._NEG)
    for k, t in enumerate(texts):
        assert sorted(a.words(k)) == sorted(M._core(M._gist(t))), t


def test_other_scripts_match_python():
    """Notes in other languages: the core takes Python's gist for them, so
    near repeats and corrections still match the pure-Python searches."""
    import random
    rnd = random.Random(5)
    base = ["La riunione \u00e8 marted\u00ec alle 10", "Il server di Milano usa Postgres 15",
            "\u041c\u044b \u0432\u0441\u0442\u0440\u0435\u0447\u0430\u0435\u043c\u0441\u044f \u0432 \u043f\u044f\u0442\u043d\u0438\u0446\u0443 \u0432 3",
            "\u6771\u4eac\u306e\u30b5\u30fc\u30d0\u30fc\u306f Postgres \u3092\u4f7f\u3046", "The deploy runs on Fridays at 9"]
    m = M.Mind(clock=lambda: 1_000_000.0)
    for i in range(300):
        t = rnd.choice(base)
        if rnd.random() < 0.5:
            t = t.replace("10", str(rnd.randint(1, 12))).replace("15", str(rnd.randint(10, 16)))
        m.remember(t + f" n{rnd.randint(0, 40)}", subject=f"s{i % 7}")
    got, want = _both(m, lambda m: [[(h.id, h.score) for h in g] for g in m.similar()])
    assert got == want
    got, want = _both(m, lambda m: [((a.id, a.score), (b.id, b.score)) for a, b in m.corrections()])
    assert got == want
