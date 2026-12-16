"""Pinned notes: they keep their strength, the sleep pass and fade() keep them,
and the briefing lists them."""
import os
import shutil
import subprocess

import pytest

from engram import Mind
from engram.mcp_server import Server

DAY = 86400.0


class Clock:
    def __init__(self, t=1_765_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def call(server, name, **args):
    out = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": name, "arguments": args}})
    return out["result"]


def test_pinned_note_keeps_its_strength_while_others_fade(tmp_path):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock)
    gotcha = m.remember("Deploys fail if the cache volume is still mounted", kind="gotcha",
                        pinned=True)
    plain = m.remember("The staging box runs Ubuntu 24.04")
    assert m.get(gotcha).note.pinned and not m.get(plain).note.pinned
    start = m.get(gotcha).strength
    clock.t += 365 * DAY
    assert m.get(gotcha).strength == pytest.approx(start)
    assert m.get(plain).strength < 0.01
    # still true after the file is opened again by another session
    again = Mind(tmp_path / "m.engram", clock=clock)
    assert again.get(gotcha).strength == pytest.approx(start)
    assert [h.id for h in again.pinned()] == [gotcha]


def test_pin_and_unpin_an_existing_note(tmp_path):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock)
    nid = m.remember("Rotate the signing key every March", tags="ops")
    clock.t += 60 * DAY  # it has faded to a quarter
    faded = m.get(nid).strength
    note = m.pin(nid)
    assert note.pinned and note.tag_set() == {"ops", "pinned"}
    held = m.get(nid).strength
    assert held == pytest.approx(faded + 0.5)  # pinning counts as a use
    clock.t += 300 * DAY
    assert m.get(nid).strength == pytest.approx(held)
    assert m.pin(nid) == m.get(nid).note  # pinning twice changes nothing
    assert len(m.history(nid)) == 2  # the pin is one version in the history
    m.unpin(nid)
    assert not m.get(nid).note.pinned and m.get(nid).note.tag_set() == {"ops"}
    after = m.get(nid).strength
    assert after == pytest.approx(held + 0.5)  # no sudden drop: fading starts now
    clock.t += 30 * DAY
    assert m.get(nid).strength == pytest.approx(after / 2)
    assert m.pinned() == []


def test_recall_strengthens_a_pinned_note_without_losing_the_pin(tmp_path):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock)
    nid = m.remember("Prod database needs the read replica paused before migrations",
                     pinned=True)
    clock.t += 400 * DAY
    before = m.get(nid).strength
    hits = m.recall("read replica migrations")
    assert hits[0].id == nid
    after = m.get(nid).strength
    assert after > before  # used, so stronger, and still held there
    clock.t += 100 * DAY
    assert m.get(nid).strength == pytest.approx(after)


def test_sleep_and_fade_never_forget_pinned_notes(tmp_path):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock)
    keep = m.remember("The billing cron must run in UTC", pinned=True)
    gone = m.remember("Lunch order went to the wrong desk")
    clock.t += 400 * DAY
    preview = m.sleep()
    assert [h.id for h in preview.faded] == [gone]
    done = m.sleep(apply=True)
    assert [h.id for h in done.faded] == [gone]
    assert m.get(keep).note.pinned
    other = m.remember("A note that will fade")
    clock.t += 400 * DAY
    assert m.fade(0.05) == [other]
    assert keep in {h.id for h in m.recall(limit=10, reinforce=False)}


def test_a_repeat_can_pin_and_new_tags_do_not_unpin(tmp_path):
    m = Mind(tmp_path / "m.engram", clock=Clock())
    nid = m.remember("Tag releases from main only")
    assert m.remember("tag releases from MAIN only", pinned=True) == nid
    assert m.get(nid).note.pinned
    assert m.remember("Tag releases from main only", tags="git") == nid  # a repeat keeps it
    assert m.get(nid).note.tag_set() == {"git", "pinned"}
    m.update(nid, tags="release")  # Mind.update replaces tags as given
    assert not m.get(nid).note.pinned


def test_briefing_lists_pinned_notes_after_rules(tmp_path):
    clock = Clock()
    m = Mind(None, clock=clock)
    m.remember("Answer in short sentences", kind="preference")
    for i in range(30):
        m.remember(f"Busy note number {i} about the Kiln app")
        m.recall(f"number {i}")
    pin = m.remember("Never deploy on Friday after 3pm", pinned=True)
    clock.t += 200 * DAY
    text = m.briefing(budget=600)
    assert "Pinned:" in text
    assert text.index("Rules and preferences:") < text.index("Pinned:")
    assert f"#{pin}" in text.split("Pinned:")[1].split("\n\n")[0]
    assert m.recall(tags="pinned", reinforce=False)[0].id == pin
    assert "pinned" in m.get(pin).line()
    assert m.get(pin).as_dict()["pinned"] is True


def test_branch_pins_merge_back(tmp_path):
    clock = Clock()
    m = Mind(tmp_path / "m.engram", clock=clock)
    nid = m.remember("Webhooks retry for 72 hours")
    b = m.branch()
    b.pin(nid)
    assert b.get(nid).note.pinned and not m.get(nid).note.pinned
    m.merge(b)
    assert m.get(nid).note.pinned
    held = m.get(nid).strength
    clock.t += 300 * DAY
    assert m.get(nid).strength == pytest.approx(held)


def test_mcp_pin_unpin_and_remember_pinned(tmp_path):
    s = Server(Mind(tmp_path / "mem.engram"))
    tools = s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert {"pin", "unpin"} <= {t["name"] for t in tools}
    r = call(s, "remember", text="Restart the queue worker after a schema change", pinned=True)
    nid = r["structuredContent"]["id"]
    assert "pinned" in r["content"][0]["text"]
    assert s.mind.get(nid).note.pinned
    call(s, "update", id=nid, tags=["queue"])  # new tags keep the pin
    assert s.mind.get(nid).note.tag_set() == {"queue", "pinned"}
    r = call(s, "unpin", id=nid)
    assert r["content"][0]["text"] == f"Unpinned #{nid}."
    assert not s.mind.get(nid).note.pinned
    r = call(s, "pin", id=nid)
    assert r["content"][0]["text"].startswith(f"Pinned #{nid}")
    assert call(s, "pin", id=nid)["content"][0]["text"] == f"#{nid} was already pinned."
    r = call(s, "recall", tags=["pinned"])
    assert r["structuredContent"]["notes"][0]["pinned"] is True
    assert call(s, "pin", id=999)["isError"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_repository_memory_pins(tmp_path):
    from engram.code import CodeMemory
    from engram.code_server import CodeServer
    r = str(tmp_path / "proj")
    os.makedirs(r)
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    run = lambda *a: subprocess.run(("git", *a), cwd=r, check=True, capture_output=True,  # noqa: E731
                                    env=env)
    run("init", "-q", "-b", "main")
    with open(os.path.join(r, "deploy.sh"), "w") as f:
        f.write("echo hi\n")
    run("add", "deploy.sh")
    run("-c", "commit.gpgsign=false", "commit", "-q", "-m", "start")
    with CodeMemory(r) as mem:
        s = CodeServer(mem)
        out = call(s, "remember", text="Deploy needs the old container stopped first",
                   kind="gotcha", files=["deploy.sh"], pinned=True)
        nid = out["structuredContent"]["id"]
        assert mem.mind.get(nid).note.pinned
        mem.update(nid, files=["deploy.sh"], tags=["ops"])  # new tags keep the pin
        assert {"ops", "pinned"} <= mem.mind.get(nid).note.tag_set()
        assert "Pinned:" in mem.briefing()
        call(s, "unpin", id=nid)
        assert not mem.mind.get(nid).note.pinned
        call(s, "pin", id=nid)
        assert mem.mind.get(nid).note.pinned
