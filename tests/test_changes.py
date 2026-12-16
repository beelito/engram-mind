"""What changed since last time: Mind.changes, the session mark and the briefing."""
from engram import Mind
from engram.mcp_server import Server

DAY = 86400


def _mind(path=None):
    t = [1.8e9]
    m = Mind(path, clock=lambda: t[0])
    ids = {
        "rule": m.remember("Always run tests before pushing", kind="rule"),
        "fact": m.remember("Kiln app uses Flutter", subject="Kiln app"),
        "task": m.remember("Ship the booking page", kind="task", status="open"),
        "idea": m.remember("Logo could use a kiln outline", kind="idea"),
        "quiet": m.remember("Groceries are ordered online"),
    }
    return m, t, ids


def _session(m, t, ids):
    t[0] += DAY
    new = m.remember("Never force push to main", kind="rule")
    m.update(ids["fact"], text="Kiln app uses Flutter 3.24")
    m.update(ids["task"], status="done")
    m.update(ids["idea"], status="outdated")
    m.recall("groceries")  # being recalled is not a change
    return new


def test_changes_sorts_notes_by_what_happened():
    m, t, ids = _mind()
    t[0] += DAY
    since = t[0]
    new = _session(m, t, ids)
    ch = m.changes(since)
    assert [h.id for h in ch.added] == [new]
    assert [h.id for h in ch.changed] == [ids["fact"]]
    assert [h.id for h in ch.done] == [ids["task"]]
    assert [h.id for h in ch.outdated] == [ids["idea"]]
    assert ch.before[ids["fact"]].text == "Kiln app uses Flutter"
    assert ch.counts() == "1 new, 1 changed, 1 done, 1 outdated"
    lines = ch.lines()
    assert lines[0].startswith("- new [") and "(was: Kiln app uses Flutter)" in lines[1]
    assert not m.changes(t[0] + 1) and m.changes(t[0] + 1).counts() == "nothing changed"
    assert len(m.changes("1970-01-01").added) == 6


def test_changed_back_is_no_change():
    m, t, ids = _mind()
    t[0] += DAY
    since = t[0]
    m.update(ids["fact"], text="Kiln app uses React Native")
    m.update(ids["fact"], text="Kiln app uses Flutter")
    assert not m.changes(since)


def test_session_mark_is_kept_in_the_file_and_is_not_a_note(tmp_path):
    path = tmp_path / "mem.engram"
    m, t, ids = _mind(path)
    assert m.last_seen() is None and m.mark_seen() is None
    first = m.last_seen()
    t[0] += DAY
    assert m.mark_seen() == first
    assert len(m) == 5 and all(h.note.text for h in m.recall(limit=50))
    assert Mind(path).last_seen() == t[0]
    assert m.fade(below=2.0) and Mind(path).last_seen() == t[0]  # fading notes keeps the mark


def test_briefing_lists_changes_first():
    m, t, ids = _mind()
    t[0] += DAY
    since = t[0]
    _session(m, t, ids)
    text = m.briefing(since=since)
    head, _, rest = text.partition("\n")
    assert "1 new, 1 changed, 1 done, 1 outdated" in head
    assert rest.lstrip().startswith("Since ")
    assert "outdated" in text and "Logo could use a kiln outline" in text
    assert text.count("Never force push to main") == 1  # not repeated under the rules
    assert "Since" not in m.briefing()
    about = m.briefing("Kiln app", since=since)
    assert "1 changed" in about and "force push" not in about.split("General rules")[0]


def test_briefing_change_list_fits_the_budget():
    m, t, ids = _mind()
    t[0] += DAY
    since = t[0]
    for i in range(60):
        m.remember(f"New note number {i} about the kiln schedule and glaze tests")
    text = m.briefing(since=since, budget=1200)
    assert len(text) <= 1200 + 80 and "60 new" in text and "more not shown" in text


def test_server_compares_with_the_last_session(tmp_path):
    path = tmp_path / "mem.engram"
    t = [1.8e9]

    def server():
        return Server(Mind(path, clock=lambda: t[0]))

    def call(s, name, **a):
        return s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": name, "arguments": a}})["result"]

    s1 = server()
    assert "first session" in call(s1, "changes")["content"][0]["text"]
    call(s1, "briefing")
    call(s1, "remember", text="The kiln is fired on Saturdays")
    t[0] += DAY
    s2 = server()
    text = call(s2, "briefing")["content"][0]["text"]
    assert "1 new" in text and "fired on Saturdays" in text
    res = call(s2, "changes")
    assert [n["text"] for n in res["structuredContent"]["added"]] == ["The kiln is fired on Saturdays"]
    t[0] += DAY
    s3 = server()
    assert "nothing changed" in call(s3, "changes")["content"][0]["text"]
    old = call(s3, "changes", since="2020-01-01")["structuredContent"]
    assert len(old["added"]) == 1
