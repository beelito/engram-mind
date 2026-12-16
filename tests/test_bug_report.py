"""Acceptance tests from a live stress test report (2026-12-13).

Each test is one item of the report, at the report's own scale where it gives
one: 8,594 imported notes, 10,301 in the store, 1,258 duplicate copies.
"""
import os
import random
import subprocess
import sys
import time

import pytest

from engram.mind import Mind

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
WORDS = ("nova plan comet pricing library card biscuit shelter epson ink eye engram "
         "decision tablet stylus beta users etsy shop cpu core watch fpga stitch pattern export "
         "sync cloud release bug fix idea call friday renewal form vet appointment printer paper "
         "budget rent groceries gym run sleep book chapter draft review").split()


def lines(n, seed=1):
    """n distinct bullet lines, like a memory folder's."""
    rnd = random.Random(seed)
    return [f"{' '.join(rnd.choices(WORDS, k=rnd.randint(6, 14)))} ({i})" for i in range(n)]


def test_1_importing_the_same_file_twice_keeps_one_note_each(tmp_path):
    m = Mind(tmp_path / "m.engram")
    file = ["Epson 542 ink is the one that fits the printer",
            "Biscuit shelter takes donations on Fridays",
            "Biscuit eye drops twice a day until the vet says stop",
            "Northside Library needs the renewal form by the 20th"]
    first = m.remember_many([{"text": t, "source": "daily/12-01.md"} for t in file])
    before = {i: m.get(i).strength for i in first}
    count = len(m)
    again = m.remember_many([{"text": "  " + t.upper() + " ", "source": "people/biscuit.md",
                              "subject": "Biscuit", "tags": "pets"} for t in file])
    assert again == first and len(m) == count
    assert all(m.get(i).strength > before[i] for i in first)
    merged = m.get(first[1]).note
    assert merged.source == "daily/12-01.md; people/biscuit.md" and merged.subject == "Biscuit"
    assert merged.tags == "pets"
    top = m.recall("Biscuit", limit=3)
    assert len({h.note.text.casefold() for h in top}) == len(top) == 3  # no copies
    top = m.recall("ink printer Biscuit shelter eye", limit=3)
    assert len({h.note.text for h in top}) == 3


def test_1_recall_collapses_copies_a_store_already_holds(tmp_path):
    m = Mind(tmp_path / "m.engram")
    for src in ("a.md", "b.md", "c.md"):  # an older import that kept copies
        m.remember("Epson 542 ink fits the printer", source=src, merge=False)
    m.remember("Epson ink costs less at the office store", merge=False)
    m.remember("The printer jams on thick paper", merge=False)
    assert len(m) == 5
    top = m.recall("Epson ink printer", limit=3)
    assert len({h.note.text for h in top}) == 3
    assert m.dedupe() == 2 and len(m) == 3
    assert m.recall("Epson 542")[0].note.source == "a.md; b.md; c.md"


def test_2_batch_import_of_8594_notes_is_fast(tmp_path):
    notes = lines(8594)
    t = time.perf_counter()
    fast = Mind(tmp_path / "fast.engram")
    with fast.batch():
        for i, text in enumerate(notes):
            fast.remember(text, subject=["Comet", "Nova", ""][i % 3], source=f"f{i % 183}.md")
    took = time.perf_counter() - t
    assert took < 30, took
    assert len(Mind(tmp_path / "fast.engram")) == 8594
    assert os.path.exists(str(tmp_path / "fast.engram") + ".words")  # index saved at the end


def test_2_batch_import_stores_the_same_as_one_by_one(tmp_path):
    notes = lines(900, seed=2)
    notes += [n.upper() for n in notes[:100]]  # overlapping roots: some lines come twice
    args = [dict(text=t, subject=["Comet", "Nova", ""][i % 3], source=f"f{i % 183}.md",
                 tags="a b" if i % 5 == 0 else "") for i, t in enumerate(notes)]
    fast, slow = Mind(tmp_path / "fast.engram"), Mind(tmp_path / "slow.engram")
    fast.remember_many(args)
    for a in args:
        slow.remember(**a)
    got = [Mind(tmp_path / f"{n}.engram").recall(limit=100_000, reinforce=False) for n in ("fast", "slow")]
    assert len(got[0]) == 900
    assert sorted((h.id, h.note, round(h.strength, 6), h.versions) for h in got[0]) == \
        sorted((h.id, h.note, round(h.strength, 6), h.versions) for h in got[1])


def test_3_forget_then_compact_shrinks_the_file(tmp_path):
    path = tmp_path / "m.engram"
    m = Mind(path)
    texts = lines(9043, seed=3)
    with m.batch():
        for t in texts:
            m.remember(t, source="core.md")
        copies = [m.remember(t, source="again.md", merge=False) for t in texts[:1258]]
    size = os.path.getsize(path)
    with m.batch():
        for i in copies:
            m.forget(i)
    grown = os.path.getsize(path)
    queries = ["nova plan", "biscuit shelter", "epson ink", "library renewal form"]
    before = [[h.id for h in m.recall(q, reinforce=False)] for q in queries]
    was, now = m.compact()
    assert was == grown and now <= size, (size, grown, now)
    m2 = Mind(path)
    assert len(m2) == 9043
    assert [[h.id for h in m2.recall(q, reinforce=False)] for q in queries] == before


def test_3_dedupe_compacts_by_itself(tmp_path):
    path = tmp_path / "m.engram"
    m = Mind(path)
    texts = lines(2000, seed=4)
    with m.batch():
        for src in ("a.md", "b.md"):
            for t in texts[:1258 if src == "b.md" else 2000]:
                m.remember(t, source=src, merge=False)
    size = os.path.getsize(path)
    assert m.dedupe() == 1258 and len(m) == 2000
    assert os.path.getsize(path) <= size


def test_4_subject_briefing_leads_with_the_subject(tmp_path):
    m = Mind(tmp_path / "m.engram")
    m.remember("Replies short, answer first", kind="preference")
    m.remember("Never send money without asking", kind="rule")
    ros = [m.remember("Call Northside Library about the renewal form", kind="task",
                      subject="Northside", status="open"),
           m.remember("Decided to use Northside Library, not a bookstore", kind="decision",
                      subject="northside"),
           m.remember("Northside's office is open Tuesday and Thursday"),
           m.remember("The card number is on the letter in the blue folder", subject="Northside")]
    for t in lines(1795, seed=5):
        m.remember(t)
    text = m.briefing("Northside")
    head, *rest = text.split("\n\n")
    assert head == f"Memory briefing for Northside: 4 notes about it ({len(m)} in all)."
    first = rest[0].splitlines()
    assert first[0] == "Open tasks:" and f"#{ros[0]}" in first[1]
    body = text.split("General rules and preferences:")[0]
    shown = [ln for ln in body.splitlines() if ln.startswith("- [#")]
    assert sorted(int(ln[4:].split(" ")[0]) for ln in shown) == sorted(ros)
    assert "Replies short" in text.split("General rules and preferences:")[1]


def test_5_first_recall_after_opening_a_10301_note_store(tmp_path):
    path = tmp_path / "m.engram"
    m = Mind(path)
    notes = lines(9043, seed=6)
    with m.batch():  # import, as the report did, then a second pass over some files
        for i, t in enumerate(notes + notes[:1258]):
            m.remember(t, source=f"f{i % 183}.md", merge=i < 9043)
    assert len(m) == 10301
    m.close()
    code = ("import sys, time; sys.path.insert(0, sys.argv[1]); t = time.perf_counter();"
            "from engram.mind import Mind; m = Mind(sys.argv[2]); a = time.perf_counter();"
            "m.recall('biscuit shelter epson ink', reinforce=False); b = time.perf_counter();"
            "print(a - t, b - a)")
    runs = [tuple(map(float, subprocess.run([sys.executable, "-c", code, SRC, str(path)],
                                            capture_output=True, text=True, check=True).stdout.split()))
            for _ in range(3)]
    first_recall = sorted(r[1] for r in runs)[1]
    assert first_recall < 0.1, runs
