"""recall(since=, until=): only notes first written in a span, found by binary
search over the notes sorted by when they were written."""
import datetime as dt

from engram import Mind
from engram.mcp_server import Server

DAY = 86400.0
T0 = dt.datetime(2026, 12, 1, 12, tzinfo=dt.timezone.utc).timestamp()


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def daily(tmp_path, n=10):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock)
    ids = []
    for d in range(n):
        clock.t = T0 + d * DAY
        ids.append(m.remember(f"day {d} the deploy went fine", subject="ops"))
    return m, clock, ids


def test_since_and_until_keep_only_notes_written_in_the_span(tmp_path):
    m, _, ids = daily(tmp_path)
    got = {h.id for h in m.recall("deploy", since=T0 + 3 * DAY, until=T0 + 5 * DAY, limit=50)}
    assert got == set(ids[3:6])
    assert {h.id for h in m.recall("deploy", since=T0 + 8 * DAY, limit=50)} == set(ids[8:])
    assert {h.id for h in m.recall("deploy", until=T0 + DAY, limit=50)} == set(ids[:2])


def test_a_bare_day_counts_whole(tmp_path):
    m, _, ids = daily(tmp_path)
    got = {h.id for h in m.recall(None, since="2026-12-03", until="2026-12-04", limit=50)}
    assert got == {ids[2], ids[3]}
    got = {h.id for h in m.recall(None, since=dt.date(2026, 12, 3), until=dt.date(2026, 12, 3))}
    assert got == {ids[2]}


def test_an_empty_span_finds_nothing(tmp_path):
    m, _, _ = daily(tmp_path)
    assert m.recall("deploy", since=T0 + 50 * DAY) == []
    assert m.recall("deploy", since=T0 + 5 * DAY, until=T0 + 4 * DAY) == []


def test_without_a_span_nothing_changes(tmp_path):
    m, _, ids = daily(tmp_path, 4)
    assert {h.id for h in m.recall("deploy", limit=50)} == set(ids)


def test_new_notes_join_the_sorted_index(tmp_path):
    m, clock, ids = daily(tmp_path, 3)
    assert len(m.recall("deploy", since=T0 + 2 * DAY, limit=50)) == 1
    clock.t = T0 + 20 * DAY
    new = m.remember("the deploy broke on day 20")
    got = {h.id for h in m.recall("deploy", since=T0 + 2 * DAY, limit=50)}
    assert got == {ids[2], new}


def test_an_update_keeps_the_note_where_it_was_first_written(tmp_path):
    m, clock, ids = daily(tmp_path, 3)
    clock.t = T0 + 30 * DAY
    m.update(ids[0], text="day 0 the deploy went fine after a retry")
    assert {h.id for h in m.recall("deploy", until=T0, limit=50)} == {ids[0]}


def test_filters_and_span_together(tmp_path):
    m, clock, ids = daily(tmp_path, 4)
    clock.t = T0 + 2 * DAY + 60
    other = m.remember("deploy notes for the shop", subject="shop")
    got = {h.id for h in m.recall("deploy", subject="shop", since=T0 + 2 * DAY, limit=50)}
    assert got == {other}


def test_span_with_as_of(tmp_path):
    m, clock, ids = daily(tmp_path, 4)
    clock.t = T0 + 10 * DAY
    m.update(ids[1], text="day 1 the deploy failed")
    then = m.recall("deploy", as_of=T0 + 5 * DAY, since=T0 + DAY, until=T0 + DAY, limit=50)
    assert [h.id for h in then] == [ids[1]]
    assert "went fine" in then[0].note.text


def test_reopened_store_still_finds_the_span(tmp_path):
    m, clock, ids = daily(tmp_path)
    again = Mind(tmp_path / "m.engram", clock=clock)
    got = {h.id for h in again.recall("deploy", since=T0 + 6 * DAY, until=T0 + 7 * DAY, limit=50)}
    assert got == {ids[6], ids[7]}


def test_mcp_recall_takes_since_and_until(tmp_path):
    m, _, ids = daily(tmp_path)
    server = Server(m)
    out = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "recall", "arguments": {"query": "deploy", "since": "2026-12-09"}}})
    found = out["result"]["structuredContent"]
    assert sorted(h["id"] for h in found["notes"]) == sorted(ids[8:])
