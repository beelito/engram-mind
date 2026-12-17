"""The store viewer: what it reads out of a memory, and the local page that shows it."""
import http.client
import json
import os
import threading

import pytest

from engram import Mind
from engram.viewer import FADING, Viewer, serve

DAY = 86400
THEMES = {
    "ui": ("button", "colour", "panel", "toolbar", "layout", "font"),
    "files": ("save", "export", "file", "disk", "format", "pes"),
    "speed": ("lag", "slow", "fast", "frame", "render", "cache"),
}


class Themes:
    """A stand-in meaning model: one number per theme."""

    name = "themes:v1"

    def _vec(self, text):
        ws = {w.strip(".,[]>") for w in text.lower().split()}
        return [float(len(ws & set(g))) for g in THEMES.values()] + [0.01]

    def __call__(self, text):
        return self._vec(text)

    def many(self, texts):
        return [self._vec(t) for t in texts]

    def query(self, text):
        return self._vec(text)


def _store(path=None, embed=None):
    t = [1.8e9]
    m = Mind(path, clock=lambda: t[0], embed=embed)
    ids = {
        "rule": m.remember("Always run tests before pushing", kind="rule"),
        "old": m.remember("[setup > Install] The old staging box ran Ubuntu 20.04"),
        "pin": m.remember("[setup > Install] Use Python 3.11 or newer"),
        "task": m.remember("Ship the booking page", kind="task", status="open"),
    }
    m.pin(ids["pin"])
    t[0] += 400 * DAY  # long enough for an untouched fact to fade to nothing
    ids["fresh"] = m.remember("[ui-notes > Toolbar] The toolbar button colour follows the theme")
    return m, ids, t


def test_summary_counts_kinds_pins_and_fading():
    m, ids, _ = _store()
    s = Viewer(m).summary()
    assert s["notes"] == 5 and s["pinned"] == 1
    assert s["kinds"] == {"fact": 3, "rule": 1, "task": 1}
    assert s["fading"] == 1 and s["faint"] == 1  # only the old fact: kept kinds and pins never fade
    assert sum(s["strength"]) == 5
    assert s["meaning"] is False and s["topics"] == 0


def test_groups_follow_the_file_each_note_came_from():
    m, ids, _ = _store()
    groups = {g["name"]: g for g in Viewer(m).groups()}
    assert groups["setup"]["count"] == 2 and groups["setup"]["headings"] == 1
    assert groups["ui-notes"]["count"] == 1


def test_note_lists_filter_and_sort():
    m, ids, _ = _store()
    v = Viewer(m)
    assert [r["id"] for r in v.notes({"view": "pinned"})["rows"]] == [ids["pin"]]
    assert [r["id"] for r in v.notes({"view": "fading"})["rows"]] == [ids["old"]]
    assert [r["id"] for r in v.notes({"view": "faint"})["rows"]] == [ids["old"]]
    assert {r["id"] for r in v.notes({"group": "setup"})["rows"]} == {ids["old"], ids["pin"]}
    assert [r["id"] for r in v.notes({"group": "setup", "heading": "Install", "kind": "fact",
                                      "sort": "oldest"})["rows"]] == [ids["old"], ids["pin"]]
    assert [r["id"] for r in v.notes({"kind": "task"})["rows"]] == [ids["task"]]
    assert [r["id"] for r in v.notes({"status": "open"})["rows"]] == [ids["task"]]
    assert v.notes({"sort": "newest"})["rows"][0]["id"] == ids["fresh"]
    weakest = v.notes({"sort": "weakest"})["rows"]
    assert ids["old"] in [r["id"] for r in weakest[:3]] and weakest[0]["strength"] < FADING
    assert weakest[-1]["id"] in (ids["fresh"], ids["pin"])
    hit = v.notes({"q": "staging box"})
    assert hit["rows"][0]["id"] == ids["old"]
    row = hit["rows"][0]
    assert row["group"] == "setup" and row["heading"] == "Install" and row["text"].startswith("The old")


def test_looking_changes_nothing(tmp_path):
    path = str(tmp_path / "m.engram")
    m, ids, _ = _store(path)
    m.close()
    m = Mind(path, clock=m.clock)
    before = open(path, "rb").read()
    strength = m.get(ids["old"]).strength
    v = Viewer(m)
    v.summary(), v.groups(), v.notes({"q": "staging"}), v.note(ids["old"])
    m.close()
    assert open(path, "rb").read() == before  # a search from the viewer reinforces nothing
    assert m.get(ids["old"]).strength == strength


def test_one_note_in_full():
    m, ids, _ = _store()
    m.update(ids["old"], text="[setup > Install] The old staging box ran Ubuntu 22.04")
    d = Viewer(m).note(ids["old"])
    assert d["group"] == "setup" and d["heading"] == "Install"
    assert d["body"] == "The old staging box ran Ubuntu 22.04"
    assert len(d["history"]) >= 2
    assert d["fate"] in ("fading", "the next sleep pass would forget it", "holding")
    assert Viewer(m).note(ids["pin"])["fate"] == "pinned: never fades"
    assert Viewer(m).note(ids["rule"])["fate"].startswith("kept")


def test_topics_without_meaning_say_why():
    m, _, _ = _store()
    got = Viewer(m).topics()
    assert got["count"] == 0 and "meaning" in got["why"]


def test_topics_group_notes_by_meaning(tmp_path):
    path = str(tmp_path / "m.engram")
    with Mind(path, embed=Themes()) as m:
        made = {name: [m.remember(f"note {i} about the {' '.join(ws[i % 6:i % 6 + 2])}") for i in range(12)]
                for name, ws in THEMES.items()}
        m.embed_notes()
    v = Viewer(Mind(path))  # no model needed: the saved vectors are read from the file
    got = v.topics()
    assert got["count"] >= 3 and got["why"] is None
    for t in got["topics"]:
        assert 0 <= t["x"] <= 1 and 0 <= t["y"] <= 1 and t["name"]
    for nids in made.values():  # every theme's notes share topics with no other theme's
        mine = {v._member[n] for n in nids}
        others = {v._member[n] for name2, more in made.items() if more is not nids for n in more}
        assert not mine & others
    first = made["ui"][0]
    rows = v.notes({"topic": str(v._member[first])})["rows"]
    assert first in [r["id"] for r in rows] and all(r["id"] in made["ui"] for r in rows)
    assert v.note(first)["topic"] == v._member[first]


def _get(port, path, host="127.0.0.1"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path, headers={"Host": f"{host}:{port}"})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, r.getheader("Content-Type"), body


@pytest.fixture
def server():
    m, ids, _ = _store()
    s = serve(m, port=0, open_browser=False)
    th = threading.Thread(target=s.serve_forever, daemon=True)
    th.start()
    yield s.server_address[1], ids
    s.shutdown()
    s.server_close()


def test_the_page_and_its_api(server):
    port, ids = server
    status, kind, body = _get(port, "/")
    assert status == 200 and kind.startswith("text/html") and b"<html" in body.lower()
    status, _, body = _get(port, "/api/summary")
    assert status == 200 and json.loads(body)["notes"] == 5
    status, _, body = _get(port, "/api/notes?view=pinned")
    assert [r["id"] for r in json.loads(body)["rows"]] == [ids["pin"]]
    status, _, body = _get(port, f"/api/note?id={ids['old']}")
    assert status == 200 and json.loads(body)["id"] == ids["old"]
    assert _get(port, "/api/note?id=999")[0] == 404
    assert _get(port, "/api/note?id=x")[0] == 400
    assert _get(port, "/api/nothing")[0] == 404


def test_only_this_computer_may_ask(server):
    port, _ = server
    assert _get(port, "/api/summary", host="evil.example")[0] == 403
    assert _get(port, "/", host="localhost")[0] == 200


def test_the_server_takes_no_writes(server):
    port, _ = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/api/notes", body=b"{}", headers={"Host": f"127.0.0.1:{port}"})
    assert c.getresponse().status == 501
    c.close()


def test_the_command_refuses_a_missing_store(tmp_path):
    from engram.viewer import main
    with pytest.raises(SystemExit):
        main([str(tmp_path / "nope.engram"), "--no-open"])
    assert not os.path.exists(tmp_path / "nope.engram")
