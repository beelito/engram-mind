"""Simulated Claude Code sessions against a git repository, using the plugin as
Claude Code runs it: the hook script and the memory server as separate
processes, fed the same JSON Claude Code sends.

    python3 claude-plugin/simulate.py /path/to/repo-clone

The repository is cloned again into a scratch folder first, so the given clone
is left as it is and nothing is pushed anywhere.
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.join(HERE, "plugins", "engram-memory")
HOOK = os.path.join(PLUGIN, "scripts", "hook.py")
SERVER = os.path.join(PLUGIN, "scripts", "server.py")
PY = sys.executable
TIMES: dict[str, list[float]] = {}
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))


def git(repo: str, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "sim", "GIT_AUTHOR_EMAIL": "sim@example.com",
           "GIT_COMMITTER_NAME": "sim", "GIT_COMMITTER_EMAIL": "sim@example.com"}
    return subprocess.run(("git", "-c", "commit.gpgsign=false", *args), cwd=repo, check=True,
                          capture_output=True, text=True, env=env).stdout.strip()


def hook(repo: str, event: str, session: str, env: dict | None = None, **data) -> dict | str:
    payload = {"session_id": session, "cwd": repo, "hook_event_name": event,
               "transcript_path": "/dev/null", "permission_mode": "default", **data}
    t = time.perf_counter()
    out = subprocess.run((PY, HOOK, event), input=json.dumps(payload), capture_output=True,
                         text=True, timeout=30, env={**os.environ, "CLAUDE_PROJECT_DIR": repo,
                                                     "CLAUDE_PLUGIN_ROOT": PLUGIN, **(env or {})})
    TIMES.setdefault(event, []).append((time.perf_counter() - t) * 1000)
    assert out.returncode == 0, out.stderr
    text = out.stdout.strip()
    return json.loads(text) if text.startswith("{") else text


def context(result) -> str:
    return result["hookSpecificOutput"]["additionalContext"] if isinstance(result, dict) else ""


class Server:
    def __init__(self, repo: str) -> None:
        self.p = subprocess.Popen((PY, SERVER, "--project", repo), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  env={**os.environ, "CLAUDE_PROJECT_DIR": repo})
        self.n = 0
        self.lock = threading.Lock()
        r = self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": "sim", "version": "1"}})
        assert r["serverInfo"]["name"] == "engram"
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
                           + "\n")
        self.p.stdin.flush()

    def rpc(self, method: str, params: dict) -> dict:
        with self.lock:
            self.n += 1
            self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method,
                                           "params": params}) + "\n")
            self.p.stdin.flush()
            reply = json.loads(self.p.stdout.readline())
        assert "error" not in reply, reply
        return reply["result"]

    def tool(self, name: str, **args) -> dict:
        t = time.perf_counter()
        r = self.rpc("tools/call", {"name": name, "arguments": args})
        TIMES.setdefault(f"tool {name}", []).append((time.perf_counter() - t) * 1000)
        return r

    def text(self, name: str, **args) -> str:
        return self.tool(name, **args)["content"][0]["text"]

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait(timeout=10)


def session(repo: str, sid: str, *, source: str = "startup") -> str:
    return context(hook(repo, "SessionStart", sid, source=source))


def edit(repo: str, sid: str, rel: str) -> str:
    path = os.path.join(repo, rel)
    before = context(hook(repo, "PreToolUse", sid, tool_name="Edit",
                          tool_input={"file_path": path, "old_string": "a", "new_string": "b"}))
    hook(repo, "PostToolUse", sid, tool_name="Edit",
         tool_input={"file_path": path, "old_string": "a", "new_string": "b"},
         tool_response={"success": True})
    return before


def main(source_repo: str) -> int:
    scratch = tempfile.mkdtemp(prefix="engram-sim-")
    repo = os.path.join(scratch, "comet")
    subprocess.run(("git", "clone", "-q", "--no-hardlinks", source_repo, repo), check=True)
    default = git(repo, "symbolic-ref", "--short", "HEAD")
    print(f"Scratch clone: {repo} (default branch {default}, {git(repo, 'rev-list', '--count', 'HEAD')} commits here)")
    start_commit = git(repo, "rev-parse", "HEAD")
    srv = Server(repo)
    try:
        # ---------------------------------------------------- session 1
        b = session(repo, "s1")
        check("first session: empty briefing", "no notes yet" in b, b)
        decisions = [
            ("The Mac build runs without the App Sandbox, so multi-position exports can write "
             "their _B and _C files and timelapse can run ffmpeg.", "decision",
             ["macos/Runner/Release.entitlements"]),
            ("Lettering fixes must be general rules measured on the whole corpus, never "
             "one-letter patches.", "rule", ["lib/features/lettering"]),
            ("In-house lettering satins use no push compensation.", "decision", []),
            ("Every stacked list reads top = on top = sewn last; the panels must agree with "
             "the hoop.", "convention", ["lib/features/digitizing/presentation/tool_catalog.dart"]),
        ]
        for text, kind, files in decisions:
            r = srv.tool("remember", text=text, kind=kind, files=files)
            assert not r.get("isError"), r
        for rel in ("lib/features/digitizing/data/sequence_optimizer.dart",
                    "lib/features/digitizing/data/color_sort.dart",
                    "lib/core/app_updater.dart"):
            edit(repo, "s1", rel)
        stop = hook(repo, "Stop", "s1", stop_hook_active=False,
                    last_assistant_message="I made colour sorting keep the sewing order "
                                           "inside each object. ```dart\ncode\n```")
        check("Stop asks once to save notes after 3 edited files and no remember in that session",
              isinstance(stop, dict) and stop.get("decision") == "block", str(stop))
        r = srv.tool("remember", text="Colour sort must keep the sewing order inside each "
                                      "object; only whole objects move.", kind="gotcha",
                     files=["lib/features/digitizing/data/color_sort.dart"])
        hook(repo, "PostToolUse", "s1", tool_name="mcp__plugin_engram-memory_engram__remember",
             tool_input={"text": "..."}, tool_response={})
        stop2 = hook(repo, "Stop", "s1", stop_hook_active=True,
                     last_assistant_message="Saved the colour sort gotcha. Done.")
        check("second Stop lets the session end", stop2 == "", str(stop2))
        hook(repo, "SessionEnd", "s1", reason="prompt_input_exit")
        srv.tool("remember", text="Finish PES export for multi-position designs.", kind="task",
                 files=["lib/features/digitizing/data/applique_cut_exporter.dart"])

        # ---------------------------------------------------- session 2
        b = session(repo, "s2")
        check("briefing lists rules, tasks, decisions, gotchas and the last session",
              all(t in b for t in ("Rules and conventions", "Open tasks", "Recent decisions",
                                    "Gotchas", "Last sessions", "App Sandbox", "Session ")), b)
        check("session log names edited files and how it ended",
              "color_sort.dart" in b and "Saved the colour sort gotcha" in b, b)
        before = edit(repo, "s2", "lib/features/digitizing/data/color_sort.dart")
        check("notes linked to a file arrive before its first edit",
              "sewing order" in before and "color_sort.dart" in before, before)
        again = edit(repo, "s2", "lib/features/digitizing/data/color_sort.dart")
        check("same file again in the same session adds nothing", again == "", again)
        none = edit(repo, "s2", "lib/core/crash_log.dart")
        check("file with no notes adds nothing", none == "", none)
        mac = edit(repo, "s2", "macos/Runner/Release.entitlements")
        check("Mac entitlements edit recalls the sandbox decision", "App Sandbox" in mac, mac)
        stop = hook(repo, "Stop", "s2", stop_hook_active=False, last_assistant_message="Done.")
        check("3 files edited and nothing saved: asked once", isinstance(stop, dict), str(stop))
        session(repo, "s2b")
        edit(repo, "s2b", "lib/core/app_info.dart")
        edit(repo, "s2b", "lib/core/open_link.dart")
        stop = hook(repo, "Stop", "s2b", stop_hook_active=False, last_assistant_message="Done.")
        check("no nudge with fewer than 3 edited files", stop == "", str(stop))

        # ------------------------------------------- branch: kept separate
        git(repo, "checkout", "-q", "-b", "feature/pes-export")
        session(repo, "s3")
        r = srv.text("remember", text="PES export writes one file per hoop position with "
                                      "_A, _B, _C suffixes.", kind="decision",
                     files=["lib/features/digitizing/data/applique_cut_exporter.dart"])
        check("a note on a feature branch says it stays with the branch",
              "stays with branch feature/pes-export" in r, r)
        with open(os.path.join(repo, "lib", "features", "digitizing", "data",
                               "applique_cut_exporter.dart"), "a") as f:
            f.write("\n// PES multi-position export\n")
        git(repo, "commit", "-qam", "PES export: one file per position")
        branch_brief = session(repo, "s3b", source="resume")
        check("the branch sees its own note", "_A, _B, _C" in branch_brief, branch_brief)
        git(repo, "checkout", "-q", default)
        b = session(repo, "s4")
        check("the default branch does not see the unmerged branch's note",
              "_A, _B, _C" not in b, b)
        r = srv.text("recall", query="PES export suffixes")
        check("recall on the default branch leaves it out", "_A, _B, _C" not in r, r)
        r = srv.text("recall", query="PES export suffixes", all_branches=True)
        check("recall with all_branches finds it", "_A, _B, _C" in r, r)

        # ---------------------------------------------------- merge
        git(repo, "merge", "-q", "--no-ff", "-m", "Merge feature/pes-export",
            "feature/pes-export")
        b = session(repo, "s5")
        check("after the merge the note applies on the default branch",
              "_A, _B, _C" in b and "merged branch(es) feature/pes-export" in b, b)

        # ---------------------------------------------------- abandoned
        git(repo, "checkout", "-q", "-b", "spike/gpu-fabric")
        srv.tool("remember", text="Fabric preview renders on the GPU with a custom shader.",
                 kind="decision", files=["lib/features/digitizing/data/fabric_gpu.dart"])
        with open(os.path.join(repo, "lib", "features", "digitizing", "data",
                               "fabric_gpu.dart"), "a") as f:
            f.write("\n// spike\n")
        git(repo, "commit", "-qam", "spike")
        git(repo, "checkout", "-q", default)
        git(repo, "branch", "-q", "-D", "spike/gpu-fabric")
        b = session(repo, "s6")
        r = srv.text("recall", query="fabric gpu shader", all_branches=True)
        check("notes of a branch deleted unmerged are left out everywhere",
              "custom shader" not in b and "custom shader" not in r, r)
        r = srv.text("recall", query="fabric gpu shader", all_branches=True, status="outdated")
        check("they stay in history, marked outdated", "custom shader" in r, r)

        # ---------------------------------------------------- squash merge
        git(repo, "checkout", "-q", "-b", "fix/updater")
        srv.tool("remember", text="The updater checks GitHub releases at most once a day.",
                 kind="decision", files=["lib/core/app_updater.dart"])
        with open(os.path.join(repo, "lib", "core", "app_updater.dart"), "a") as f:
            f.write("\n// once a day\n")
        git(repo, "commit", "-qam", "updater: once a day")
        git(repo, "checkout", "-q", default)
        git(repo, "merge", "-q", "--squash", "fix/updater")
        git(repo, "commit", "-qm", "Updater: once a day (squashed)")
        git(repo, "branch", "-q", "-D", "fix/updater")
        b = session(repo, "s7")
        check("a squash-merged branch's notes apply on the default branch",
              "once a day" in b, b)

        # ---------------------------------------------------- time travel
        time.sleep(1.1)
        srv.tool("update", id=1, text="The Mac build now runs inside the App Sandbox for the "
                                     "Mac App Store.")
        r = srv.text("known_at", commit=start_commit, query="mac sandbox")
        check("known_at the starting commit: nothing known yet", "Nothing was known" in r, r)
        merge_commit = git(repo, "rev-parse", "HEAD")
        r = srv.text("known_at", commit=merge_commit, query="mac sandbox")
        check("known_at the latest commit shows the old wording, before the update",
              "without the App Sandbox" in r and "inside the App Sandbox" not in r, r)
        r = srv.text("recall", query="mac sandbox")
        check("recall now shows the new wording", "inside the App Sandbox" in r, r)
        r = srv.tool("history", id=1)
        check("history keeps both versions",
              len(r["structuredContent"]["versions"]) == 2, json.dumps(r)[:300])

        # ---------------------------------------------------- concurrency
        errors: list[str] = []

        def worker(i: int) -> None:
            try:
                sid = f"par{i}"
                session(repo, sid)
                for k in range(3):
                    edit(repo, sid, f"lib/core/text/file_{i}_{k}.dart")
                hook(repo, "Stop", sid, stop_hook_active=False, last_assistant_message=f"w{i}")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        def remembers() -> None:
            try:
                for i in range(30):
                    srv.tool("remember", text=f"Parallel note number {i}.", kind="fact")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        threads.append(threading.Thread(target=remembers))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        r = srv.tool("recall", query="parallel note number", limit=50)
        sessions = srv.tool("recall", kind="session", limit=50)["structuredContent"]["notes"]
        par = [s for s in sessions if "file_" in s["text"]]
        check("8 sessions of hooks and 30 server saves at once: nothing lost",
              not errors and len(r["structuredContent"]["notes"]) == 30 and len(par) >= 5,
              f"errors={errors[:2]} notes={len(r['structuredContent']['notes'])} sessions={len(par)}")
        # 8 session logs written; tidy keeps 5 active per branch at the next start
        session(repo, "after-par")
        active = srv.tool("recall", kind="session", status="active", limit=50)
        check("old session logs are retired, newest 5 per branch kept",
              len(active["structuredContent"]["notes"]) <= 5,
              str(len(active["structuredContent"]["notes"])))

        # ---------------------------------------------------- store
        store = os.path.join(repo, ".git", "engram", "memory.engram")
        check("the store is one file inside .git, invisible to git status",
              os.path.exists(store) and "engram" not in git(repo, "status", "--porcelain"),
              git(repo, "status", "--porcelain")[:200])
        print(f"Store size: {os.path.getsize(store) / 1024:.0f} KB")
    finally:
        srv.close()

    # ---------------------------------------------------- fading (in process)
    sys.path.insert(0, os.path.join(PLUGIN, "lib"))
    from engram.code import CodeMemory
    now = [time.time()]
    fade_repo = os.path.join(scratch, "fade")
    shutil.copytree(os.path.join(repo, ".git", "engram"), os.path.join(scratch, "fade-store"))
    os.makedirs(fade_repo)
    subprocess.run(("git", "init", "-q", fade_repo), check=True)
    with CodeMemory(fade_repo, store=os.path.join(scratch, "fade-store", "memory.engram"),
                    clock=lambda: now[0]) as m:
        m.remember("A fresh fact everyone keeps using: builds go to the GitHub release.")
        stale, _ = m.remember("A stale fact nobody needs: the old splash used a GIF.")
        keep, _ = m.remember("Recall keeps this one alive: thread colours come from the "
                             "palette file.")
        now[0] += 90 * 86400
        for _ in range(3):
            m.recall("thread colours palette")
        order = [s.hit.note.text for s in m._all() if "fact" in s.hit.note.text
                 or "alive" in s.hit.note.text]
        strong = {s.hit.id: s.hit.strength for s in m._all()}
        check("after 90 untouched days a stale note sinks below one that was recalled",
              strong[keep] > strong[stale] * 5, f"keep={strong[keep]:.3f} stale={strong[stale]:.3f}")
        check("the briefing lists the recalled note before the stale one",
              m.briefing(budget=20000).find("palette file") < m.briefing(budget=20000).find("GIF"))
        level = strong[stale] * 1.5
        m.tidy(forget_below=level)
        left = {s.hit.id for s in m._all(everywhere=True)}
        check("optional forgetting removes notes faded below a level, keeps recalled ones",
              stale not in left and keep in left, f"level={level:.3f}")

    # ---------------------------------------------------- summary
    print("\nHook and tool times (ms, median / max):")
    for k, v in sorted(TIMES.items()):
        print(f"  {k:24s} {statistics.median(v):7.1f} / {max(v):7.1f}  (n={len(v)})")
    passed = sum(ok for _, ok, _ in RESULTS)
    print(f"\n{passed}/{len(RESULTS)} checks passed")
    shutil.rmtree(scratch, ignore_errors=True)
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
