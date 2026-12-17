"""Things that keep a big memory lean: a file reopened often still folds its
saves, and the first write or recall after opening reads no more than it needs."""
import os

import pytest

import engram.mind as mind_mod
from engram import Mind


def test_saves_appended_across_reopens_are_folded(tmp_path, monkeypatch):
    monkeypatch.setattr(mind_mod, "COMPACT_AT", 0)
    p = str(tmp_path / "m.engram")
    with Mind(p) as m:
        m.remember_many([f"starting note number {i}" for i in range(50)])
    for i in range(60):
        with Mind(p) as m:  # each open writes once and closes, as a short-lived tool does
            m.remember(f"a note from session {i}")
    size = os.path.getsize(p)
    with Mind(p) as m:
        assert len(m) == 110
        disk = m._cx._disk
        assert disk.end - disk.base <= disk.base  # the appended part never outgrows the snapshot
        _, folded = m.compact()
    assert size < 2.5 * folded


def test_a_repeat_is_found_after_reopening(tmp_path):
    p = str(tmp_path / "m.engram")
    with Mind(p) as m:
        old = m.remember("The shed timer runs at six", merge=False)
        cur = m.remember("the shed timer runs at SIX", merge=False)
        m.update(old, status="outdated")
        quiet = m.remember("it is what it is")
        accent = m.remember("Café opens at nine")
        for i in range(30):
            m.remember(f"the shed has shelf number {i}")
    with Mind(p) as m:
        assert m._texts is None
        assert m.remember("  the SHED timer   runs at six ") == cur  # the current one, not the outdated
        assert m._texts is None  # found through the word index, not by reading every note
        assert m.remember("It is what it is") == quiet  # no index words: every text is read
    with Mind(p) as m:
        assert m.remember("CAFÉ opens at nine") == accent
        n = len(m)
        assert m.remember("the shed timer runs at seven") not in (old, cur) and len(m) == n + 1


def test_pins_are_found_after_reopening(tmp_path):
    p = str(tmp_path / "m.engram")
    with Mind(p) as m:
        a = m.remember("keep this one", pinned=True)
        b = m.remember("and this", tags="pinned work")
        m.remember("not this", tags="pinnedish")
        c = m.remember("unpinned later", pinned=True)
        m.unpin(c)
    with Mind(p) as m:
        assert {h.id for h in m.pinned()} == {a, b}
        assert m._cx.ids_where(mind_mod.Note, "tags", lambda t: "work" in t.split()) == [b]


def test_lists_kept_between_writes_take_a_new_note_in_place(tmp_path):
    t = [1000.0]
    m = Mind(str(tmp_path / "m.engram"), clock=lambda: t[0])
    for i in range(20):
        t[0] += 10
        m.remember(f"garden bed number {i} gets tomatoes")
    m.recall("tomatoes", reinforce=False)
    m.recall("tomatoes", since=1000, until=1100, reinforce=False)
    ids = m._ids()
    t[0] += 10
    new = m.remember("garden bed with peppers")
    hid = m.remember("garden bed with old peppers", status="outdated")
    assert m._ids() is ids and ids[-2:] == [new, hid]  # the same list, grown
    assert new in m._candidates(None, None, None) and hid not in m._candidates(None, None, None)
    assert [h.id for h in m.recall("peppers", since=t[0] - 1, reinforce=False)] == [new]
    assert list(m._written()[1][-2:]) == [new, hid]


def test_recall_without_words_ranks_many_notes_the_same_fast_or_slow(monkeypatch):
    t = [1_000_000.0]
    m = Mind(None, clock=lambda: t[0])
    with m.batch():
        for i in range(21_000):
            t[0] += 7.0
            m.remember(f"note {i} about item {i % 97}", pinned=(i % 5000 == 0))
    t[0] += 86400.0 * 20
    for nid in m._ids()[100:3000:37]:  # some old notes used lately
        m._cx._reinforce(nid, t[0], 2.0)
    fast = [(h.id, h.score) for h in m.recall(None, reinforce=False, limit=12)]
    monkeypatch.setattr(mind_mod._meaning_mod, "_np", None)
    slow = [(h.id, h.score) for h in m.recall(None, reinforce=False, limit=12)]
    assert fast == slow and len(fast) == 12


def test_one_long_session_still_folds(tmp_path, monkeypatch):
    monkeypatch.setattr(mind_mod, "COMPACT_AT", 0)
    p = str(tmp_path / "m.engram")
    with Mind(p) as m:
        m.remember_many([f"starting note number {i}" for i in range(50)])
        for i in range(80):
            m.remember(f"a note written later, number {i}")
        size = os.path.getsize(p)  # folded as it goes, not only on reopening
    with Mind(p) as m:
        assert len(m) == 130
        _, folded = m.compact()
    assert size < 2.5 * folded


def test_a_big_import_leaves_the_file_folded(tmp_path, monkeypatch):
    monkeypatch.setattr(mind_mod, "COMPACT_AT", 2000)
    p = str(tmp_path / "m.engram")
    with Mind(p) as m:
        m.remember_many([f"first import line {i} about the garden" for i in range(400)])
        for part in range(3):
            m.remember_many([f"import part {part} line {i} about the kitchen" for i in range(300)])
            disk = m._cx._disk
            assert (disk.end - disk.base) * 2 <= disk.base  # the next small write will not fold
    with Mind(p) as m:
        assert len(m) == 1300
        assert m.recall("part 2 line 7 kitchen", reinforce=False, limit=1)[0].note.text == \
            "import part 2 line 7 about the kitchen"


@pytest.mark.parametrize("cpus", [1, 4])
def test_a_fold_reads_back_the_same_on_any_number_of_threads(tmp_path, monkeypatch, cpus):
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    p = str(tmp_path / "m.engram")
    texts = [f"note {i}" + " word" * (i % 40) for i in range(5000)]
    with Mind(p) as m:
        ids = m.remember_many(texts)
        m.forget(ids[17])
        m.compact()
    with Mind(p) as m:
        got = sorted(m.get(i).note.text for i in m._ids())
    assert got == sorted(texts[:17] + texts[18:])
