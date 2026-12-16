"""Tests for the repository memory behind the Claude Code plugin."""
import io
import json
import os
import shutil
import subprocess
import time

import pytest

from engram.code import CodeMemory, enc, summarize
from engram.code_hooks import run
from engram.code_server import CodeServer

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(repo, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    return subprocess.run(("git", *args), cwd=repo, check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


def commit(repo, path, text, msg, when=None):
    p = os.path.join(repo, path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text)
    git(repo, "add", path)
    env_args = ["-c", "commit.gpgsign=false"]
    git(repo, *env_args, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = str(tmp_path / "proj")
    os.makedirs(r)
    git(r, "init", "-q", "-b", "main")
    commit(r, "lib/app.dart", "v1", "start")
    return r


def mem(repo):
    return CodeMemory(repo)


def test_store_lives_in_git_folder(repo):
    with mem(repo) as m:
        assert m.path == os.path.join(repo, ".git", "engram", "memory.engram")
        m.remember("Use tabs.", kind="convention")
    assert os.path.exists(os.path.join(repo, ".git", "engram", "memory.engram"))
    assert "engram" not in git(repo, "status", "--porcelain")


def test_outside_git_uses_ignored_folder(tmp_path):
    d = str(tmp_path / "plain")
    os.makedirs(d)
    with CodeMemory(d) as m:
        m.remember("Plain folder note.")
        assert len(m.recall("plain")) == 1
    with open(os.path.join(d, ".engram", ".gitignore")) as f:
        assert f.read().strip() == "*"


def test_branch_notes_stay_on_their_branch_until_merged(repo):
    with mem(repo) as m:
        m.remember("The app uses Riverpod for state.", kind="decision")
        git(repo, "checkout", "-q", "-b", "feature/sync")
        m.remember("Sync retries three times with backoff.", kind="decision",
                   files=["lib/sync.dart"])
        assert len(m.recall("sync retries")) == 1
        git(repo, "checkout", "-q", "main")
        time.sleep(1.1)  # branch is cached for a second
        assert m.recall("sync retries") == []
        assert len(m.recall("sync retries", everywhere=True)) == 1
        assert len(m.recall("riverpod")) == 1
        # the branch makes a commit and is merged
        git(repo, "checkout", "-q", "feature/sync")
        commit(repo, "lib/sync.dart", "retry", "sync")
        git(repo, "checkout", "-q", "main")
        git(repo, "merge", "-q", "--no-ff", "-m", "merge", "feature/sync")
        time.sleep(1.1)
        assert m.sync_branches() == {"merged": ["feature/sync"], "abandoned": []}
        hits = m.recall("sync retries")
        assert len(hits) == 1 and hits[0].branch == "main"
        assert "merged-from:feature/sync" in hits[0].hit.note.tags


def test_branch_without_commits_is_not_merged(repo):
    with mem(repo) as m:
        git(repo, "checkout", "-q", "-b", "idea")
        m.remember("Maybe try a new renderer.", kind="idea")
        git(repo, "checkout", "-q", "main")
        commit(repo, "lib/app.dart", "v2", "main moves on")
        time.sleep(1.1)
        assert m.sync_branches() == {"merged": [], "abandoned": []}
        assert m.recall("renderer") == []


def test_abandoned_branch_notes_are_outdated(repo):
    with mem(repo) as m:
        git(repo, "checkout", "-q", "-b", "spike")
        commit(repo, "lib/spike.dart", "x", "spike")
        m.remember("The spike renders with Skia directly.", kind="decision")
        git(repo, "checkout", "-q", "main")
        git(repo, "branch", "-q", "-D", "spike")
        time.sleep(1.1)
        assert m.sync_branches() == {"merged": [], "abandoned": ["spike"]}
        assert m.recall("skia", everywhere=True) == []
        old = m.recall("skia", everywhere=True, status="outdated")
        assert len(old) == 1 and "abandoned" in old[0].hit.note.tags


def test_squash_merge_counts_as_merged(repo):
    with mem(repo) as m:
        git(repo, "checkout", "-q", "-b", "fix")
        m.remember("The fix keeps the cache warm.", kind="decision")  # before any commit
        commit(repo, "lib/fix.dart", "fixed", "fix 1")
        commit(repo, "lib/fix.dart", "fixed better", "fix 2")
        git(repo, "checkout", "-q", "main")
        git(repo, "merge", "-q", "--squash", "fix")
        git(repo, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "squash fix")
        git(repo, "branch", "-q", "-D", "fix")
        time.sleep(1.1)
        assert m.sync_branches()["merged"] == ["fix"]
        assert len(m.recall("cache warm")) == 1


def test_file_recall_before_edit(repo):
    with mem(repo) as m:
        m.remember("Never call setState inside build in app.dart.", kind="gotcha",
                   files=["lib/app.dart"])
        m.remember("Unrelated note about the website.", files=["website/index.html"])
        m.remember("Prefer const constructors.", kind="convention")
        got = m.for_file(os.path.join(repo, "lib", "app.dart"))
        assert [s.hit.note.kind for s in got] == ["gotcha"]
        assert m.for_file(os.path.join(repo, "lib", "other.dart")) == []


def test_paths_with_spaces_and_case(repo):
    with mem(repo) as m:
        m.remember("The vault home page lists every area.", files=["Comet Vault/Home.md"])
        got = m.for_file(os.path.join(repo, "Comet Vault", "Home.md"))
        assert len(got) == 1 and got[0].files == ["Comet Vault/Home.md"]
        assert f"file:{enc('Comet Vault/Home.md')}" in got[0].hit.note.tags
        assert len(m.for_file(os.path.join(repo, "comet vault", "home.md"))) == 1
    from engram.code import dec
    for v in ("Feature/PES^x 100%, a#b", "main", "ÄÖ/ü"):
        assert dec(enc(v)) == v and enc(v) == enc(v).lower()


def test_same_text_strengthens_and_adds_files(repo):
    with mem(repo) as m:
        a, new = m.remember("Run flutter test before pushing.", kind="rule")
        b, again = m.remember("Run flutter test before pushing.", kind="rule",
                              files=["test/widget_test.dart"])
        assert a == b and new and not again
        assert m.recall("flutter test")[0].files == ["test/widget_test.dart"]


def test_known_at_commit(repo):
    with mem(repo) as m:
        first = git(repo, "rev-parse", "HEAD")
        time.sleep(1.1)
        nid, _ = m.remember("Stitches are stored in tenths of a millimetre.", kind="decision")
        time.sleep(1.1)
        second = commit(repo, "lib/app.dart", "v2", "after the note")
        time.sleep(1.1)
        m.update(nid, text="Stitches are stored in hundredths of a millimetre.")
        _, then = m.known_at(first)
        assert then == []
        _, mid = m.known_at(second)
        assert [s.hit.note.text for s in mid] == ["Stitches are stored in tenths of a millimetre."]
        # a note from a branch that never reached this commit is left out
        git(repo, "checkout", "-q", "-b", "other")
        commit(repo, "lib/o.dart", "o", "other work")
        m.remember("Other branch note.")
        git(repo, "checkout", "-q", "main")
        time.sleep(1.1)
        third = commit(repo, "lib/app.dart", "v3", "later on main")
        _, later = m.known_at(third)
        assert [s.hit.note.text for s in later] == [
            "Stitches are stored in hundredths of a millimetre."]
        with pytest.raises(ValueError):
            m.known_at("no-such-commit")


def test_briefing_sections(repo):
    with mem(repo) as m:
        assert "no notes yet" in m.briefing()
        m.remember("Use 2-space indents.", kind="convention")
        m.remember("Finish the export dialog.", kind="task", files=["lib/export.dart"])
        m.remember("Stitch files are parsed in an isolate.", kind="decision")
        m.remember("The OnePlus Pad needs the lite 3D profile.", kind="gotcha")
        m.session_note("s1", [os.path.join(repo, "lib/app.dart")], "Fixed the preview lag.")
        text = m.briefing()
        for title in ("Rules and conventions", "Open tasks", "Recent decisions", "Gotchas",
                      "Last sessions"):
            assert title in text
        assert "Finish the export dialog" in text and "open" in text
        assert len(m.briefing(budget=300)) <= 400


def test_tidy_retires_old_sessions(repo):
    with mem(repo) as m:
        for i in range(8):
            m.session_note(f"s{i}", ["lib/app.dart"], f"Session {i} work.")
        assert m.tidy()["sessions_retired"] == 3
        assert len(m.recall(kind="session", status="active", limit=50)) == 5
        assert len(m.recall(kind="session", status="done", limit=50)) == 3


def test_summarize():
    assert summarize("Done. ```code``` More text here.") == "Done. More text here."
    long = "First sentence here. " * 30
    s = summarize(long)
    assert s.endswith(".") and len(s) <= 280


# ------------------------------------------------------------------ hooks
def hook(repo, event, sid="sess-1", env=None, **data):
    data = {"session_id": sid, "cwd": repo, "hook_event_name": event, **data}
    return run(event, data, env or {})


def test_hooks_session_flow(repo):
    out, code = hook(repo, "SessionStart", source="startup")
    assert code == 0 and "no notes yet" in json.loads(out)["hookSpecificOutput"]["additionalContext"]
    with mem(repo) as m:
        m.remember("app.dart must stay under 500 lines.", kind="rule", files=["lib/app.dart"])
    path = os.path.join(repo, "lib", "app.dart")
    out, _ = hook(repo, "PreToolUse", tool_name="Edit", tool_input={"file_path": path})
    ctx = json.loads(out)["hookSpecificOutput"]
    assert ctx["hookEventName"] == "PreToolUse" and "500 lines" in ctx["additionalContext"]
    out, _ = hook(repo, "PreToolUse", tool_name="Edit", tool_input={"file_path": path})
    assert out == ""  # once per file per session
    for name in ("lib/app.dart", "lib/a.dart", "lib/b.dart"):
        hook(repo, "PostToolUse", tool_name="Edit",
             tool_input={"file_path": os.path.join(repo, name)})
    out, _ = hook(repo, "Stop", stop_hook_active=False,
                  last_assistant_message="I split app.dart into three files.")
    assert json.loads(out)["decision"] == "block"
    out, _ = hook(repo, "Stop", stop_hook_active=True, last_assistant_message="Saved.")
    assert out == ""
    out, _ = hook(repo, "Stop", stop_hook_active=False, last_assistant_message="Done.")
    assert out == ""  # nudged once only
    hook(repo, "SessionEnd", reason="other")  # no message: the summary stays
    with mem(repo) as m:
        sessions = m.recall(kind="session")
        assert len(sessions) == 1 and "lib/a.dart" in sessions[0].hit.note.text
        assert sessions[0].hit.note.text.endswith("It ended with: Done.")


def test_nudge_skipped_when_remembered_or_off(repo):
    for i, name in enumerate(("a", "b", "c")):
        hook(repo, "PostToolUse", sid="s2", tool_name="Write",
             tool_input={"file_path": os.path.join(repo, f"{name}.txt")})
    hook(repo, "PostToolUse", sid="s2", tool_name="mcp__plugin_engram-memory_engram__remember",
         tool_input={"text": "x"})
    out, _ = hook(repo, "Stop", sid="s2", stop_hook_active=False)
    assert out == ""
    for name in ("a", "b", "c"):
        hook(repo, "PostToolUse", sid="s3", tool_name="Write",
             tool_input={"file_path": os.path.join(repo, f"{name}.txt")})
    out, _ = hook(repo, "Stop", sid="s3", env={"CLAUDE_PLUGIN_OPTION_NUDGE": "false"},
                  stop_hook_active=False)
    assert out == ""


def test_hooks_ignore_files_outside_repo(repo, tmp_path):
    out, _ = hook(repo, "PreToolUse", tool_name="Write",
                  tool_input={"file_path": str(tmp_path / "elsewhere.txt")})
    assert out == ""
    hook(repo, "PostToolUse", tool_name="Write",
         tool_input={"file_path": str(tmp_path / "elsewhere.txt")})
    out, _ = hook(repo, "Stop", stop_hook_active=False)
    assert out == ""


def test_hook_main_never_fails(repo, monkeypatch, capsys):
    from engram import code_hooks
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    with pytest.raises(SystemExit) as e:
        code_hooks.main(["SessionStart"])
    assert e.value.code == 0


# ----------------------------------------------------------------- server
def call(server, name, **args):
    r = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": name, "arguments": args}})
    return r["result"]


def test_server_tools(repo):
    with mem(repo) as m:
        s = CodeServer(m)
        init = s.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                         "params": {"protocolVersion": "2025-06-18"}})
        assert init["result"]["serverInfo"]["name"] == "engram"
        names = [t["name"] for t in s.handle({"jsonrpc": "2.0", "id": 1,
                                              "method": "tools/list"})["result"]["tools"]]
        assert names == ["briefing", "remember", "recall", "known_at", "update", "pin",
                         "unpin", "forget", "history"]
        r = call(s, "remember", text="Embroidery files use DST as the default.",
                 kind="decision", files=["lib/io/dst.dart"])
        nid = r["structuredContent"]["id"]
        r = call(s, "recall", files=["lib/io/dst.dart"])
        assert r["structuredContent"]["notes"][0]["files"] == ["lib/io/dst.dart"]
        assert r["structuredContent"]["notes"][0]["tags"] == []
        git(repo, "checkout", "-q", "-b", "exp")
        r = call(s, "remember", text="Experiment note.")
        assert "stays with branch exp" in r["content"][0]["text"]
        r = call(s, "remember", text="Shared rule from a branch.", kind="rule", scope="shared")
        git(repo, "checkout", "-q", "main")
        time.sleep(1.1)
        r = call(s, "recall", query="shared rule")
        assert len(r["structuredContent"]["notes"]) == 1
        r = call(s, "recall", query="experiment")
        assert r["structuredContent"]["notes"] == []
        r = call(s, "update", id=nid, status="outdated")
        assert not r.get("isError")
        r = call(s, "known_at", commit="HEAD")
        assert "As of HEAD" in r["content"][0]["text"]
        r = call(s, "history", id=nid)
        assert len(r["structuredContent"]["versions"]) == 2
        r = call(s, "remember", text="x", scope="everywhere")
        assert r["isError"]
