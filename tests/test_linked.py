"""Linked recall: notes used together link up, and recall spreads along links."""
import random

from engram import Mind
from engram.mcp_server import Server

FILLER = [
    "Priya owns the payments code", "The logo uses the teal brand colour",
    "Groceries are ordered online for delivery", "Running shoes need replacing soon",
    "The portfolio site runs on a static host", "Learning Spanish with a short daily lesson",
]
DEPLOY = "Deploys go out blue-green on Tuesdays"
ROLLBACK = "The rollback script lives in ops/undo.sh"


def _mind(path=None):
    m = Mind(path)
    for t in FILLER:
        m.remember(t)
    return m


def _weight(m, a, b):
    return m._cx._links.get(a, {}).get(b, 0.0)


def test_notes_used_together_get_linked():
    m = _mind()
    with m.episode():
        a = m.remember(DEPLOY)
        b = m.remember(ROLLBACK)
    assert _weight(m, a, b) > 0 and _weight(m, b, a) == _weight(m, a, b)
    assert b in [h.id for h in m.related(a)]
    c = m.remember("Outside any episode nothing is linked")
    assert _weight(m, a, c) == _weight(m, b, c) == 0


def test_recall_brings_up_a_linked_note_with_no_shared_words():
    m = _mind()
    a, b = m.remember(DEPLOY), m.remember(ROLLBACK)
    assert b not in [h.id for h in m.recall("deploys tuesdays")]
    m.link(a, b)
    hits = m.recall("deploys tuesdays")
    assert [h.id for h in hits[:2]] == [a, b]
    assert hits[0].via is None and hits[1].via == a
    assert hits[1].score <= 0.5 * hits[0].score + 1e-9
    assert "linked to #%d" % a in hits[1].line() and hits[1].as_dict()["via"] == a
    assert b not in [h.id for h in m.recall("deploys tuesdays", spread=False)]


def test_links_grow_once_per_episode():
    m = _mind()
    a, b = m.remember(DEPLOY), m.remember(ROLLBACK)
    with m.episode():
        for _ in range(5):
            m.recall("deploys tuesdays")
            m.recall("rollback script")
    once = _weight(m, a, b)
    assert once > 0
    with m.episode():
        m.recall("deploys tuesdays")
        m.recall("rollback script")
    assert abs(_weight(m, a, b) - 2 * once) < 1e-9


def test_spread_respects_filters():
    m = _mind()
    a = m.remember(DEPLOY, kind="rule", tags="ops")
    b = m.remember(ROLLBACK, kind="fact")
    c = m.remember("Staging is wiped every night", kind="rule", status="outdated")
    m.link(a, b)
    m.link(a, c)
    assert b not in [h.id for h in m.recall("deploys tuesdays", kind="rule")]
    assert b not in [h.id for h in m.recall("deploys tuesdays", tags="ops")]
    assert c not in [h.id for h in m.recall("deploys tuesdays")]
    assert b in [h.id for h in m.recall("deploys tuesdays")]


def test_only_word_matches_link_from_a_recall():
    """A note brought up by a link does not link onward, so links can't feed themselves."""
    m = _mind()
    a, b = m.remember(DEPLOY), m.remember(ROLLBACK)
    m.link(a, b)
    with m.episode():
        hits = m.recall("deploys tuesdays")
        assert hits[1].id == b and hits[1].via == a
        c = m.remember("Release notes go in the changelog")
    assert _weight(m, c, a) > 0 and _weight(m, c, b) == 0


def test_episode_window():
    m = Mind(None)
    with m.episode():
        ids = [m.remember(f"Separate note number {w}") for w in
               ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
                "omicron pi rho sigma tau upsilon").split()]
    first, last = ids[0], ids[-1]
    assert _weight(m, ids[1], ids[0]) > 0
    assert _weight(m, last, first) == 0
    assert _weight(m, last, ids[-17]) > 0 and _weight(m, last, ids[-18]) == 0


def test_forgotten_notes_are_not_linked():
    m = _mind()
    with m.episode():
        a = m.remember(DEPLOY)
        m.forget(a)
        b = m.remember(ROLLBACK)
    assert a not in m._cx._links.get(b, {})
    assert [h.id for h in m.related(b)] == [h.id for h in m.related(b) if h.id != a]


def test_no_links_means_no_change():
    rng = random.Random(4)
    vocab = "kiln glaze cone stoneware etsy listing photo stitch hoop thread order ship".split()
    m = Mind(None, clock=lambda: 1.8e9)
    for _ in range(300):
        m.remember(" ".join(rng.sample(vocab, 5)))
    for q in ("kiln glaze", "etsy photo listing", "thread hoop", "ship order cone"):
        a = m.recall(q, reinforce=False)
        b = m.recall(q, reinforce=False, spread=False)
        assert [(h.id, h.score) for h in a] == [(h.id, h.score) for h in b]
        assert all(h.via is None for h in a)


def test_links_survive_reopening(tmp_path):
    path = tmp_path / "mem.engram"
    m = _mind(path)
    with m.episode():
        a = m.remember(DEPLOY)
        b = m.remember(ROLLBACK)
    m.close()
    again = Mind(path)
    hits = again.recall("deploys tuesdays")
    assert [h.id for h in hits[:2]] == [a, b] and hits[1].via == a


def test_mcp_session_is_an_episode(tmp_path):
    path = tmp_path / "mem.engram"
    s = Server(Mind(path))
    call = lambda name, **a: s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",  # noqa: E731
                                       "params": {"name": name, "arguments": a}})["result"]
    a = call("remember", text=DEPLOY)["structuredContent"]["id"]
    b = call("remember", text=ROLLBACK)["structuredContent"]["id"]
    later = Server(Mind(path))  # a later session
    res = later.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                        "params": {"name": "recall", "arguments": {"query": "deploys tuesdays"}}})
    text = res["result"]["content"][0]["text"]
    assert f"linked to #{a}" in text and ROLLBACK in text
    notes = res["result"]["structuredContent"]["notes"]
    assert notes[1]["id"] == b and notes[1]["via"] == a


def test_strong_links_keep_a_place_when_word_matches_crowd_in():
    m = Mind(None)
    for i in range(40):
        m.remember(f"Deploys go out on Tuesdays, step {i}")
    a = m.remember(DEPLOY)
    b = m.remember(ROLLBACK)
    with m.episode():  # used together once: a weak link, crowded out
        m.recall("blue-green deploys")
        c = m.remember("The status page is updated by hand")
    assert 0 < _weight(m, a, c) < 0.4
    top = m.recall("deploys tuesdays", reinforce=False)
    assert a in [h.id for h in top] and c not in [h.id for h in top]
    m.link(a, b)  # linked by hand: keeps a place
    hits = m.recall("deploys tuesdays", reinforce=False)
    assert len(hits) == 8 and hits[-1].id == b and hits[-1].via == a
    assert hits[-1].score < min(h.score for h in hits[:-1])
    assert c not in [h.id for h in hits]
    assert sum(h.via is not None for h in m.recall("deploys tuesdays", limit=4,
                                                    reinforce=False)) == 1
