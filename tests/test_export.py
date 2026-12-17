"""Writing a memory back out as Markdown files, by file and heading."""
import os
import re

import pytest

from engram import Mind
from engram.export import place_of, safe_path
from engram.mcp_server import Server

SETUP = """Intro line above any heading.

## Install

Run the installer first.

- step one
- step two

## Config

| key | value |
| --- | --- |
| port | 8080 |

Set the port before starting.
"""


def chunks(text, stem):
    """The notes one file turns into, the way a vault import makes them."""
    heading, cur, out = stem, [], []

    def flush():
        if cur:
            out.append(f"[{stem} > {heading}] " + " ".join(cur) if heading != stem
                       else f"[{stem}] " + " ".join(cur))
            cur.clear()

    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            flush()
            heading = m.group(1).strip()
        elif not line.strip():
            flush()
        else:
            if re.match(r"^([-*+]\s|\d+[.)]\s|\|)", line):
                flush()
            cur.append(line.strip())
    flush()
    return out


def test_where_a_note_goes():
    class N:
        def __init__(self, text, subject="", source="", kind="fact"):
            self.text, self.subject, self.source, self.kind = text, subject, source, kind
    assert place_of(N("[setup > Install] Run it.")) == ("setup", "Install", "Run it.")
    assert place_of(N("[setup] Intro.")) == ("setup", None, "Intro.")
    assert place_of(N("Plain.", source="docs/a.md")) == ("docs/a", None, "Plain.")
    assert place_of(N("Plain.", source="chat; notes/b.md")) == ("notes/b", None, "Plain.")
    assert place_of(N("Plain.", subject="Kiln")) == ("Kiln", None, "Plain.")
    assert place_of(N("Plain.")) == ("notes", None, "Plain.")
    assert place_of(N("[not a lead]Text")) == ("notes", None, "[not a lead]Text")
    assert place_of(N("[Backlog > Release (see [[Legal]])] - [ ] Patent")) == (
        "Backlog", "Release (see [[Legal]])", "- [ ] Patent")  # a wiki link in the heading


def test_paths_stay_inside_the_folder():
    assert safe_path("../../etc/passwd") == "etc/passwd.md"
    assert safe_path("/abs/x") == "abs/x.md"
    assert safe_path('a<b>:c|d?') == "a-b--c-d-.md"
    assert ".." not in safe_path("a/../../b")
    assert safe_path("") == "notes.md"


def test_round_trip_rebuilds_the_same_notes(tmp_path):
    m = Mind(str(tmp_path / "m.engram"))
    notes = chunks(SETUP, "setup") + chunks("## Why\n\nWe chose SQLite.\n", "decisions")
    with m.batch():
        for t in notes:
            m.remember(t, source="vault")
    out = tmp_path / "out"
    r = m.export_markdown(str(out))
    assert r["files"] == 2 and r["notes"] == len(notes)
    text = (out / "setup.md").read_text()
    assert text.startswith("Intro line above any heading.")
    assert "## Install" in text and "## Config" in text
    assert "- step one\n- step two" in text  # list items stay together
    assert "| key | value |\n| --- | --- |\n| port | 8080 |" in text  # so do table rows
    again = chunks(text, "setup") + chunks((out / "decisions.md").read_text(), "decisions")
    assert sorted(again) == sorted(notes)
    m.close()


def test_other_notes_by_source_subject_and_kind(tmp_path):
    m = Mind(str(tmp_path / "m.engram"))
    m.remember("Deploys go out on Fridays.", kind="rule", subject="Kiln")
    m.remember("Picked Kotlin for the tablet app.", kind="decision", subject="Kiln")
    m.remember("The release notes live here.", source="docs/release.md")
    m.remember("A stray thought.")
    out = tmp_path / "out"
    r = m.export_markdown(str(out))
    assert sorted(r["paths"]) == ["Kiln.md", "docs/release.md", "notes.md"]
    kiln = (out / "Kiln.md").read_text()
    assert kiln.index("## Rules") < kiln.index("Deploys") < kiln.index("## Decisions")
    assert "A stray thought." in (out / "notes.md").read_text()
    m.close()


def test_outdated_left_out_unless_asked_and_meta(tmp_path):
    m = Mind(str(tmp_path / "m.engram"))
    a = m.remember("[todo > Next] Ship the beta.", kind="task", status="open")
    b = m.remember("[todo > Next] Old plan.", kind="task")
    m.update(b, status="outdated")
    m.pin(a)
    out = tmp_path / "out"
    m.export_markdown(str(out))
    assert "Old plan." not in (out / "todo.md").read_text()
    m.export_markdown(str(out), outdated=True, meta=True, overwrite=True)
    text = (out / "todo.md").read_text()
    assert text.index("Ship the beta.") < text.index("## Outdated") < text.index("Old plan.")
    assert f"<!-- engram #{a} · task · open · pinned · strength" in text
    m.close()


def test_never_replaces_without_overwrite_and_leaves_other_files(tmp_path):
    m = Mind(str(tmp_path / "m.engram"))
    m.remember("[a] One.")
    m.remember("[b] Two.")
    out = tmp_path / "out"
    out.mkdir()
    (out / "b.md").write_text("mine")
    (out / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        m.export_markdown(str(out))
    assert not (out / "a.md").exists()  # nothing written at all
    assert (out / "b.md").read_text() == "mine"
    m.export_markdown(str(out), overwrite=True)
    assert (out / "b.md").read_text() == "Two.\n"
    assert (out / "keep.txt").read_text() == "keep"
    m.close()


def test_same_name_in_another_case_is_one_file(tmp_path):
    m = Mind(str(tmp_path / "m.engram"))
    m.remember("[Setup] One.")
    m.remember("[setup] Two.")
    r = m.export_markdown(str(tmp_path / "out"))
    assert r["paths"] == ["Setup.md"]
    m.close()


def test_mcp_export_tool(tmp_path):
    s = Server(Mind(str(tmp_path / "m.engram")))
    s.mind.remember("[guide > Start] Open the app.")
    out = tmp_path / "out"
    res = s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "export", "arguments": {"folder": str(out)}}})["result"]
    assert "Wrote 1 notes into 1 files" in res["content"][0]["text"]
    assert (out / "guide.md").read_text() == "## Start\n\nOpen the app.\n"
    res = s.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "export", "arguments": {"folder": str(out)}}})["result"]
    assert "Nothing written" in res["content"][0]["text"]
