"""The memory layer for AI sessions."""
import datetime as dt
import multiprocessing as mp

import pytest

from engram import MergeConflict
from engram.mind import DAY, Mind, words


class Clock:
    def __init__(self, t=1_765_000_000.0):
        self.t = t

    def __call__(self):
        self.t += 1.0
        return self.t


def fill(m):
    return {
        "pref": m.remember("Alex prefers short replies with the answer first", kind="preference"),
        "beta": m.remember("Comet beta is on GitHub and needs its first users",
                           subject="Comet", tags="beta growth"),
        "lag": m.remember("Fix preview lag on the OnePlus pad", kind="task",
                          subject="Comet", status="open"),
        "price": m.remember("Decided to price Comet below Acme and Globex",
                            kind="decision", subject="Comet"),
        "cpu": m.remember("Nova is a small CPU core for watches", subject="Nova"),
    }


def test_words_drop_common_words_and_stem():
    assert words("The pricing of the prices") == words("price priced")[:1] * 2
    assert "the" not in words("the cat")


def test_remember_twice_strengthens_instead_of_copying(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    a = m.remember("Likes motion graphics", kind="preference")
    s1 = m.get(a).strength
    b = m.remember("Likes motion graphics", kind="preference")
    assert a == b and len(m) == 1 and m.get(a).strength > s1


def test_recall_ranks_by_words_and_filters(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    ids = fill(m)
    hits = m.recall("Comet pricing")
    assert hits[0].id == ids["price"]
    assert {h.id for h in m.recall(subject="Comet")} == {ids["beta"], ids["lag"], ids["price"]}
    assert [h.id for h in m.recall(status="open")] == [ids["lag"]]
    assert [h.id for h in m.recall(tags=["beta"])] == [ids["beta"]]
    assert m.recall("submarine") == []


def test_recall_strengthens_what_it_returns(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    ids = fill(m)
    before = m.get(ids["cpu"]).strength
    m.recall("Nova CPU")
    assert m.get(ids["cpu"]).strength > before
    before = m.get(ids["cpu"]).strength
    m.recall("Nova CPU", reinforce=False)
    assert m.get(ids["cpu"]).strength == pytest.approx(before, rel=1e-3)


def test_update_keeps_history_and_outdated_notes_hide(tmp_path):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock)
    ids = fill(m)
    t_before = clock.t
    m.update(ids["price"], text="Decided to offer Comet as a yearly plan", status="active")
    hist = m.history(ids["price"])
    assert len(hist) == 2 and hist[1]["before"]["text"].startswith("Decided to price Comet below")
    assert m.get(ids["price"], as_of=t_before).note.text.endswith("Globex")
    m.update(ids["beta"], status="outdated")
    assert ids["beta"] not in {h.id for h in m.recall(subject="Comet")}
    assert [h.id for h in m.recall(status="outdated")] == [ids["beta"]]
    old = m.recall(subject="Comet", as_of=t_before)
    assert ids["beta"] in {h.id for h in old}
    with pytest.raises(TypeError):
        m.update(ids["beta"], colour="red")


def test_as_of_leaves_out_notes_made_later(tmp_path):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock)
    first = m.remember("first note")
    t = clock.t
    m.remember("second note")
    assert [h.id for h in m.recall(as_of=t)] == [first]
    day = dt.datetime.fromtimestamp(t).date().isoformat()
    assert len(m.recall(as_of=day)) == 2  # a day means its end
    with pytest.raises(KeyError):
        m.get(first + 1, as_of=t)


def test_forget_and_missing_ids(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    ids = fill(m)
    assert m.forget(ids["cpu"]).text.startswith("Nova")
    assert m.recall("Nova") == []
    for bad in (ids["cpu"], 999):
        with pytest.raises(KeyError):
            m.get(bad)


def test_briefing_order_budget_and_subject(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    ids = fill(m)
    m.update(ids["cpu"], status="done")
    text = m.briefing()
    assert text.index("Rules and preferences") < text.index("Open tasks") < text.index("Recent decisions")
    assert "Nova" not in text  # done notes stay out
    for i in range(60):
        m.remember(f"filler note number {i} about nothing much at all")
    short = m.briefing(budget=400)
    assert len(short) <= 480 and "more not shown" in short and "short replies" in short
    about = m.briefing("Comet", budget=600)
    assert "#%d" % ids["beta"] in about


def test_reopen_keeps_everything(tmp_path):
    path = tmp_path / "m.engram"
    clock = Clock()
    m = Mind(path, clock=clock)
    ids = fill(m)
    m.recall("Nova")
    s = m.get(ids["cpu"]).strength
    m.update(ids["lag"], status="done")
    m.close()
    m2 = Mind(path, clock=clock)
    assert len(m2) == 5
    assert m2.get(ids["lag"]).note.status == "done"
    assert m2.get(ids["cpu"]).strength == pytest.approx(s, rel=1e-3)
    assert m2.recall("Comet pricing")[0].id == ids["price"]


def test_two_handles_on_one_file_see_each_other(tmp_path):
    path = tmp_path / "m.engram"
    a, b = Mind(path, clock=Clock()), Mind(path, clock=Clock(2e9))
    x = a.remember("written by session A")
    y = b.remember("written by session B")
    assert x != y
    assert {h.note.text for h in a.recall("written session")} == {
        "written by session A", "written by session B"}
    b.update(x, status="done")
    assert a.get(x).note.status == "done"


def _write_many(path, who, n):
    m = Mind(path)
    for i in range(n):
        m.remember(f"{who} wrote note {i}")
    m.close()


def test_processes_writing_at_once_lose_nothing(tmp_path):
    path = str(tmp_path / "m.engram")
    Mind(path).remember("start")
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_write_many, args=(path, f"p{k}", 20)) for k in range(3)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
    assert len(Mind(path)) == 61


def test_strength_fades_and_fade_forgets(tmp_path):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock, half_life=10)
    old = m.remember("an old passing thought")
    clock.t += 60 * DAY
    new = m.remember("a fresh thought")
    assert m.get(old).strength < 0.05 < m.get(new).strength
    assert m.fade(0.05) == [old]
    assert len(m) == 1


def test_session_branch_merges_back(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    ids = fill(m)
    with m.session() as s:
        s.update(ids["lag"], status="done")
        new = s.remember("Tried the beta on a Galaxy tab too", subject="Comet")
        assert len(m) == 5  # nothing shows until the merge
    assert m.get(ids["lag"]).note.status == "done"
    assert len(m) == 6 and m.recall("Galaxy tab")
    del new


def test_session_conflict_merges_nothing(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    ids = fill(m)
    with pytest.raises(MergeConflict):
        with m.session() as s:
            s.update(ids["lag"], status="done")
            m.update(ids["lag"], status="outdated")
    assert m.get(ids["lag"]).note.status == "outdated"
    with m.session(prefer="theirs") as s:
        s.update(ids["lag"], status="done")
        m.update(ids["lag"], status="open")
    assert m.get(ids["lag"]).note.status == "done"


def test_session_dropped_when_block_fails(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    fill(m)
    with pytest.raises(RuntimeError):
        with m.session() as s:
            s.remember("half-finished work")
            raise RuntimeError
    assert len(m) == 5


def test_embed_hook_finds_by_meaning(tmp_path):
    groups = {"price": ("price", "cost", "cheap", "pricing"), "bug": ("lag", "slow", "bug")}

    def embed(text):  # a toy embedder: one dimension per meaning group
        ws = text.lower().split()
        return [float(any(w.strip(".,?") in g for w in ws)) for g in groups.values()] + [0.1]

    m = Mind(tmp_path / "m.engram", clock=Clock(), embed=embed)
    ids = fill(m)
    assert Mind(None).recall("how much does it cost") == []
    hits = m.recall("how much does it cost")
    assert hits and hits[0].id == ids["price"]


def test_memory_without_a_file():
    m = Mind(clock=Clock())
    a = m.remember("kept only in this process")
    assert m.recall("process")[0].id == a


def test_recall_sees_every_write_after_the_id_cache_fills(tmp_path):
    # recall keeps the list of note ids between writes; each write must show up
    m = Mind(tmp_path / "m.engram")
    a = m.remember("the boot rom sits at the top of memory", subject="soc")
    assert [h.id for h in m.recall("boot rom")] == [a]
    b = m.remember("the boot rom is enabled by a reset strap", subject="soc")
    assert {h.id for h in m.recall("boot rom")} == {a, b}
    m.update(a, status="outdated")
    assert [h.id for h in m.recall("boot rom")] == [b]
    assert {h.id for h in m.recall("boot rom", status="outdated")} == {a}
    m.update(a, status="active")
    assert {h.id for h in m.recall("boot rom")} == {a, b}
    m.forget(b)
    assert [h.id for h in m.recall("boot rom")] == [a]
    other = Mind(tmp_path / "m.engram")  # another process writes
    c = other.remember("boot rom size is 64 KiB")
    assert c in {h.id for h in m.recall("boot rom")}
    with m.session() as s:
        d = s.remember("boot rom holds the first loader")
    assert d in {h.id for h in m.recall("boot rom loader")}


def test_word_index_length_total_follows_changes():
    m = Mind()
    a = m.remember("one two three")
    m.remember("four five")
    m.recall("one")  # build the index
    m.update(a, text="one two three six seven")
    m.forget(a)
    idx = m._words()
    assert idx.total == sum(idx.lens.values())


# ----------------------------------------------------------- 0.6: scale
def _corpus(m, n, seed=7):
    import random
    rnd = random.Random(seed)
    vocab = [f"w{i}" for i in range(400)]
    weights = [1 / (i + 1) for i in range(400)]  # a few common words, many rare ones
    ids = []
    for k in range(n):
        text = " ".join(rnd.choices(vocab, weights, k=rnd.randint(3, 30)))
        ids.append(m.remember(text, kind=rnd.choice(["fact", "task", "rule"]),
                              status=rnd.choice(["active", "active", "open", "outdated"])))
    for nid in rnd.sample(ids, n // 5):  # some notes are recalled more, so strength varies
        m._cx._reinforce(nid, m.clock(), rnd.random() * 3)
    return rnd, vocab, weights, ids


def test_recall_that_skips_hopeless_notes_matches_scoring_them_all():
    m = Mind(clock=Clock())
    rnd, vocab, weights, _ = _corpus(m, 1500)
    full = m._relevance
    for _ in range(120):
        q = " ".join(rnd.choices(vocab, weights, k=rnd.randint(1, 6)))
        for limit in (1, 5, 20):
            fast = [h.id for h in m.recall(q, limit=limit, reinforce=False)]
            m._relevance = lambda query, ids, k=None: full(query, ids, None)
            slow = [h.id for h in m.recall(q, limit=limit, reinforce=False)]
            del m._relevance
            assert fast == slow, q


def _same_index(a, b):
    """Two word indexes that give every note the same words."""
    assert a.lens == b.lens and a.total == b.total
    for w in set(b.post) | set(b._packed[0] if b._packed else ()):
        got = {i: t for i, t in (a._list(w) or {}).items() if i in a.lens}
        assert got == {i: t for i, t in b._list(w).items() if i in b.lens}, w


def test_word_index_is_saved_beside_the_file_and_patched_on_open(tmp_path):
    from engram.mind import _Words
    path = tmp_path / "m.engram"
    m = Mind(path, clock=Clock())
    ids = fill(m)
    m.recall("Comet")
    m.close()
    assert (tmp_path / "m.engram.words").exists()
    other = Mind(path, clock=Clock(1_765_100_000.0))  # another session writes meanwhile
    new = other.remember("Comet needs a landing page", subject="Comet")
    other.update(ids["beta"], text="Comet beta is on GitHub with 12 users")
    other.update(ids["lag"], status="done")
    other.forget(ids["cpu"])
    again = Mind(path, clock=Clock())
    hits = again.recall("Comet GitHub users landing", reinforce=False)
    assert again._index._packed is not None  # read from the saved copy, not rebuilt
    assert {h.id for h in hits} >= {new, ids["beta"]}
    assert ids["cpu"] not in {h.id for h in again.recall("Nova CPU", reinforce=False)}
    rebuilt = _Words()
    for nid in again._ids():
        rebuilt.put(nid, again._val(nid))
    _same_index(again._words(), rebuilt)
    # A session that was open the whole time catches up the same way.
    assert {h.id for h in m.recall("Comet GitHub users landing", reinforce=False)} == {h.id for h in hits}
    _same_index(m._words(), rebuilt)


def test_a_damaged_or_foreign_word_index_is_rebuilt(tmp_path):
    a, b = Mind(tmp_path / "a.engram"), Mind(tmp_path / "b.engram")
    fill(a)
    b.remember("nothing about comet here at all", subject="other")
    a.recall("Comet")
    b.recall("other")
    a.close()
    b.close()
    (tmp_path / "b.engram.words").write_bytes((tmp_path / "a.engram.words").read_bytes())
    assert [h.note.subject for h in Mind(tmp_path / "b.engram").recall("comet")] == ["other"]
    (tmp_path / "a.engram.words").write_bytes(b"ENGRAMW\x00\x01 not zlib at all")
    assert len(Mind(tmp_path / "a.engram").recall("Comet", reinforce=False)) == 3


def test_a_word_index_saved_by_an_older_tokenizer_is_rebuilt(tmp_path, monkeypatch):
    import engram._words as W
    m = Mind(tmp_path / "a.engram")
    fill(m)
    m.recall("Comet")
    m.close()
    stamp = (tmp_path / "a.engram.words").stat().st_mtime_ns
    monkeypatch.setattr(W, "TOKENS", W.TOKENS + 1)
    m = Mind(tmp_path / "a.engram")
    assert len(m.recall("Comet", reinforce=False)) == 3
    assert m._words().changes  # rebuilt, so it will be saved again
    m.close()
    assert (tmp_path / "a.engram.words").stat().st_mtime_ns != stamp
    assert W.Words.load(str(tmp_path / "a.engram.words"), m._itoken) is not None


def test_as_of_finds_each_note_as_it_read_then():
    clock = Clock()
    m = Mind(clock=clock)
    rnd, vocab, weights, ids = _corpus(m, 300, seed=11)
    marks = [clock.t]
    for step in range(200):  # change some notes over time
        nid = rnd.choice(ids)
        if rnd.random() < 0.2:
            m.update(nid, status=rnd.choice(["active", "outdated", "done"]))
        else:
            m.update(nid, text=" ".join(rnd.choices(vocab, weights, k=rnd.randint(3, 20))))
        if step % 40 == 0:
            marks.append(clock.t + 0.5)
            m.remember(f"added at step {step} w1 w2", kind="event")
    idx = m._words()
    for when in marks:
        then = {}
        for nid in m._ids():  # brute force: every note as it was
            try:
                n = m._note(nid, when)
            except Exception:
                continue
            if n.status != "outdated":
                then[nid] = n
        for _ in range(15):
            q = " ".join(rnd.choices(vocab, weights, k=rnd.randint(1, 4)))
            from engram.mind import note_terms
            terms = {nid: note_terms(n) for nid, n in then.items()}
            from engram._words import words as _w
            dfs = {x: sum(1 for t in terms.values() if x in t) for x in set(_w(q))}
            stats = (len(terms), sum(sum(t.values()) for t in terms.values()), dfs)
            weights_q, k0, kl = idx.weights(q, stats)
            want = {}
            for nid, n in then.items():
                t = terms[nid]
                length = sum(t.values())
                s = sum(w * t[x] / (t[x] + k0 + kl * length) for x, w in weights_q.items() if x in t)
                if s > 0:
                    want[nid] = s
            best = sorted(want, key=lambda i: (-want[i], -i))[:8]
            got = m.recall(q, as_of=when, limit=8)
            assert [h.id for h in got] == best, (when, q)
            for h in got:
                assert h.note == then[h.id]
        assert {h.id for h in m.recall(as_of=when, limit=10_000)} == set(then)
