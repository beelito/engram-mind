"""The sleep pass: fold repeats, forget faint notes, list notes said often."""
from engram import Mind
from engram.mcp_server import Server

DAY = 86400


def _mind(path=None):
    t = [1.8e9]
    m = Mind(path, clock=lambda: t[0])
    ids = {
        "rule": m.remember("Always run tests before pushing", kind="rule"),
        "decision": m.remember("Chose Flutter for the Kiln app", kind="decision"),
        "person": m.remember("Priya is the payments lead", kind="person"),
        "task": m.remember("Ship the booking page", kind="task", status="open"),
        "old": m.remember("The old staging box ran Ubuntu 20.04"),
        "idea": m.remember("Logo could use a kiln outline", kind="idea"),
        "fresh": m.remember("Glaze order arrives Friday"),
        "repeat": m.remember("User prefers dark mode in the editor"),
    }
    m.remember("The user likes dark mode in their editor")  # a near repeat
    t[0] += 200 * DAY  # long enough to fade
    m.recall("glaze order")  # keeps this one strong
    m.recall("glaze order")
    for _ in range(3):  # said three more times
        m.remember("Commit messages start with a verb")
    return m, t, ids


def test_dry_run_changes_nothing_and_matches_the_real_pass(tmp_path):
    path = tmp_path / "mem.engram"
    m, t, ids = _mind(path)
    before = [(h.id, h.note) for h in m.recall(limit=50, reinforce=False)]
    preview = m.sleep()
    assert not preview.applied
    assert [(h.id, h.note) for h in Mind(path, clock=m.clock).recall(limit=50, reinforce=False)] == before
    done = m.sleep(apply=True)
    assert done.applied
    assert done.folded == preview.folded == 1
    assert [h.id for h in done.faded] == [h.id for h in preview.faded]
    assert [(h.id, n) for h, n in done.recurring] == [(h.id, n) for h, n in preview.recurring]
    assert "folded 1 repeat" in done.summary() and "would fold 1 repeat" in preview.summary()


def test_faint_notes_go_and_kept_kinds_stay(tmp_path):
    path = tmp_path / "mem.engram"
    m, t, ids = _mind(path)
    gone = {h.id for h in m.sleep(apply=True).faded}
    assert {ids["old"], ids["idea"]} <= gone
    assert not gone & {ids["rule"], ids["decision"], ids["person"], ids["task"], ids["fresh"]}
    again = Mind(path, clock=m.clock)
    left = {h.id for h in again.recall(limit=50, reinforce=False)}
    assert ids["old"] not in left and {ids["rule"], ids["task"], ids["fresh"]} <= left


def test_notes_said_often_are_listed_as_rules_to_be(tmp_path):
    m, t, ids = _mind()
    r = m.sleep()
    said = {h.note.text: n for h, n in r.recurring}
    assert said == {"Commit messages start with a verb": 3}
    assert r.recurring[0][0].note.kind == "fact"  # listed, not changed
    m.update(r.recurring[0][0].id, kind="rule")
    assert m.sleep().recurring == []


def test_folded_repeats_count_towards_said_often():
    t = [1.8e9]
    m = Mind(None, clock=lambda: t[0])
    m.remember("User prefers dark mode in the editor")
    t[0] += 60
    m.remember("The user likes dark mode in their editor")
    t[0] += 60
    m.remember("User prefers dark mode in the editor")
    r = m.sleep(apply=True)
    assert r.folded == 1 and [n for _, n in r.recurring] == [3]


def test_server_previews_then_applies(tmp_path):
    path = tmp_path / "mem.engram"
    m, t, ids = _mind(path)
    s = Server(Mind(path, clock=m.clock))

    def call(tool, **a):
        return s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": tool, "arguments": a}})["result"]

    res = call("sleep")
    text = res["content"][0]["text"]
    assert "would fold 1 repeat" in text and "Nothing was changed" in text
    assert "Commit messages start with a verb (said 3 times)" in text
    assert not res["structuredContent"]["applied"] and len(Mind(path)) == 10
    res = call("sleep", apply=True)
    assert res["structuredContent"]["applied"] and "Forgot:" in res["content"][0]["text"]
    assert len(Mind(path, clock=m.clock)) == 10 - 1 - len(res["structuredContent"]["faded"])
