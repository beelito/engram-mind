"""briefing() sorts only the front of a big section, and must give the same
lines as sorting every note."""
import random

import pytest

from engram import Mind
from engram import mind as M

pytest.importorskip("numpy")


def _mind(n, seed):
    g = random.Random(seed)
    m = Mind()
    t = [1_000_000.0]

    def clock():
        t[0] += g.choice([0.5, 60.0, 3600.0, 86400.0])
        return t[0]

    m.clock = clock
    words = "alpha beta gamma delta deploy server cache dentist friday meteor aurora tablet".split()
    with m.batch():
        for i in range(n):
            m.remember(" ".join(g.choice(words) for _ in range(5)) + f" n{i}",
                       kind=g.choice(["fact", "fact", "fact", "decision", "rule", "task"]),
                       subject=g.choice(["", "Meteor", "Aurora"]), merge=False)
    ids = m._ids()
    for nid in g.sample(ids, 40):
        m.pin(nid)
    for nid in g.sample(ids, 300):  # changed since: "Open tasks" and "Recent decisions" go by the last change
        m.update(nid, text=m._val(nid).text + " again")
    for _ in range(300):  # uneven strengths, with ties
        m._cx._reinforce(g.choice(ids), clock())
    end = clock() + 3 * 86400
    m.clock = lambda: end  # the same "now" for each briefing
    return m


def _slow(ids, key, many=None):
    return iter(sorted(ids, key=lambda i: -key(i)))


@pytest.mark.parametrize("seed", range(3))
def test_briefing_matches_full_sort(seed, monkeypatch):
    m = _mind(6000, seed)
    calls = [dict(), dict(budget=20000), dict(budget=200000), dict(subject="Meteor", budget=8000)]
    got = [m.briefing(**c) for c in calls]
    monkeypatch.setattr(M.Mind, "_by_key", staticmethod(_slow))
    want = [m.briefing(**c) for c in calls]
    assert got == want


def test_strengths_match_one_at_a_time():
    np = pytest.importorskip("numpy")
    m = _mind(5000, 7)
    now = m.clock()
    ids = np.array(m._ids(), dtype=np.int64)
    many = m._strengths(ids, now).tolist()
    assert many == [m._cx._strength(int(i), now) for i in ids]


def test_last_changed_matches_times():
    np = pytest.importorskip("numpy")
    m = _mind(5000, 8)
    assert len(m._cx._history) > 100
    ids = np.array(m._ids(), dtype=np.int64)
    assert m._last_changed(ids).tolist() == [m._cx._times(int(i))[-1] for i in ids]
