"""Branches for plans: Mind.branch/diff/merge and the plan tools of the MCP server."""
import pytest

from engram import MergeConflict, Mind
from engram.mcp_server import Server


def _mind(path=None):
    m = Mind(path)
    a = m.remember("Kiln app uses Flutter", subject="Kiln app")
    b = m.remember("Booking page has a calendar picker", subject="Kiln app")
    c = m.remember("Ship the booking page", kind="task", status="open")
    return m, a, b, c


def test_branch_changes_stay_apart_until_merged(tmp_path):
    path = tmp_path / "mem.engram"
    m, a, b, c = _mind(path)
    plan = m.branch()
    new = plan.remember("Plan: move state to Riverpod", subject="Kiln app")
    plan.update(a, text="Kiln app uses Flutter 3.24")
    plan.update(c, status="done")
    plan.forget(b)
    assert len(m) == 3 and m.get(a).note.text == "Kiln app uses Flutter"
    assert not m.recall("riverpod") and plan.recall("riverpod")
    ch = m.diff(plan)
    assert [h.note.text for h in ch.added] == ["Plan: move state to Riverpod"]
    assert [h.id for h in ch.changed] == [a] and ch.before[a].text == "Kiln app uses Flutter"
    assert [h.id for h in ch.done] == [c] and [h.id for h in ch.forgotten] == [b]
    assert ch.counts() == "1 new, 1 changed, 1 done, 1 forgotten"
    ids = m.merge(plan)
    assert set(ids) == {new}
    again = Mind(path)
    assert again.get(ids[new]).note.text == "Plan: move state to Riverpod"
    assert again.get(a).note.text == "Kiln app uses Flutter 3.24"
    assert again.get(c).note.status == "done"
    with pytest.raises(KeyError):
        again.get(b)
    assert len(again.history(a)) == 2  # the old wording stays in history


def test_dropping_a_branch_changes_nothing(tmp_path):
    path = tmp_path / "mem.engram"
    m, a, b, c = _mind(path)
    plan = m.branch()
    plan.remember("Plan: rewrite in Kotlin")
    plan.forget(a)
    del plan
    assert len(Mind(path)) == 3 and not Mind(path).recall("kotlin")


def test_both_sides_change_the_same_field():
    m, a, b, c = _mind()
    plan = m.branch()
    plan.update(a, text="Kiln app uses React Native")
    m.update(a, text="Kiln app uses Flutter 3.24")
    with pytest.raises(MergeConflict):
        m.merge(plan)
    assert m.get(a).note.text == "Kiln app uses Flutter 3.24"
    m.merge(plan, prefer="theirs")
    assert m.get(a).note.text == "Kiln app uses React Native"


def test_new_notes_elsewhere_get_new_ids(tmp_path):
    """Another session adds a note while the plan is open: both are kept."""
    path = tmp_path / "mem.engram"
    m, *_ = _mind(path)
    plan = m.branch()
    mine = plan.remember("Plan: add a waitlist")
    Mind(path).remember("Glaze order arrives Friday")
    ids = m.merge(plan)
    texts = {h.note.text for h in Mind(path).recall(limit=20)}
    assert {"Plan: add a waitlist", "Glaze order arrives Friday"} <= texts
    assert ids[mine] != mine


def _server(path):
    s = Server(Mind(path))

    def call(tool, **a):
        return s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": tool, "arguments": a}})["result"]
    return s, call


def test_plan_tools(tmp_path):
    path = tmp_path / "mem.engram"
    s, call = _server(path)
    a = call("remember", text="Kiln app uses Flutter")["structuredContent"]["id"]
    assert call("plan_changes")["isError"]
    assert "Started plan 'riverpod'" in call("start_plan", name="riverpod")["content"][0]["text"]
    assert call("start_plan", name="other")["isError"]
    r = call("remember", text="Move state management to Riverpod")
    assert r["content"][0]["text"].startswith("(In plan 'riverpod'.)")
    call("update", id=a, text="Kiln app uses Flutter 3.24")
    assert len(Mind(path)) == 1 and Mind(path).get(a).note.text == "Kiln app uses Flutter"
    assert call("recall", query="riverpod")["structuredContent"]["notes"]
    ch = call("plan_changes")
    assert "1 new, 1 changed" in ch["content"][0]["text"]
    assert ch["structuredContent"]["added"][0]["text"] == "Move state management to Riverpod"
    merged = call("merge_plan")
    assert "Merged plan 'riverpod'" in merged["content"][0]["text"]
    assert {n.note.text for n in Mind(path).recall(limit=10)} == {
        "Kiln app uses Flutter 3.24", "Move state management to Riverpod"}
    assert not call("recall", query="flutter")["content"][0]["text"].startswith("(In plan")
    call("start_plan", name="kotlin")
    call("remember", text="Rewrite the app in Kotlin")
    assert "Dropped plan 'kotlin'" in call("drop_plan")["content"][0]["text"]
    assert not Mind(path).recall("kotlin") and call("drop_plan")["isError"]


def test_plan_merge_conflict_asks_which_side(tmp_path):
    path = tmp_path / "mem.engram"
    s, call = _server(path)
    a = call("remember", text="Kiln app uses Flutter")["structuredContent"]["id"]
    call("start_plan", name="rn")
    call("update", id=a, text="Kiln app uses React Native")
    Mind(path).update(a, text="Kiln app uses Flutter 3.24")  # another session
    res = call("merge_plan")
    assert res["isError"] and "nothing was merged" in res["content"][0]["text"]
    assert Mind(path).get(a).note.text == "Kiln app uses Flutter 3.24"
    assert call("merge_plan", prefer="sideways")["isError"]
    assert not call("merge_plan", prefer="memory").get("isError")
    assert Mind(path).get(a).note.text == "Kiln app uses Flutter 3.24"
