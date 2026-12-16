# Engram memory for Claude Code

Long-term memory for each git repository you work in with Claude Code.

- **Briefing at session start:** rules and conventions, open tasks, recent
  decisions, gotchas and the last sessions on this branch.
- **Notes before edits:** before Claude first edits a file in a session, the
  notes linked to that file are added (at most 3, gotchas first).
- **Session logs:** when Claude stops, the session is logged as one note
  (branch, files edited, how it ended). Once per session, if Claude edited 3 or
  more files and saved nothing, it is asked to save what is worth keeping.
- **Branch-aware:** a note made on a feature branch is seen only there. When
  the branch is merged (a merge commit, fast-forward, or squash merge) its notes
  apply everywhere; when it's deleted unmerged, its notes are marked outdated.
- **Time travel:** `known_at` shows what was known at a commit or tag.
- **Fading:** untouched notes lose strength (half-life 30 days) and sink in the
  briefing; recalled notes get stronger. Only the newest 5 session logs per
  branch stay active.
- **Pins:** a rare note that costs a lot when missed, like a deploy gotcha you
  hit twice a year, can be pinned. A pinned note never fades, is never
  forgotten for fading, and is listed right after the rules in the briefing.

Everything stays on your computer: one file per repository at
`.git/engram/memory.engram`, never committed. It needs Python 3.10 or newer and
nothing else.

## Install

From the folder that holds `.claude-plugin/marketplace.json`:

```bash
claude plugin marketplace add ./engram-plugin
claude plugin install engram-memory@engram --config python_command=python3 --config nudge=true --config meaning_model=
```

On Windows use `--config python_command=python` (or `py`). The Python command
must be set: Claude Code doesn't apply the default on its own.

Meaning search is optional. Add `--config meaning_model=fastembed` (after
`pip install fastembed numpy` for that Python) or
`--config meaning_model=ollama:nomic-embed-text` (with Ollama running), and
`recall` also finds notes that share no words with the question. Set it to an
empty value to turn it off. The hooks that run before an edit still match by
words only.

## Tools

`briefing`, `remember` (text, kind, files, tags, scope, pinned), `recall`
(query, kind, files, all_branches), `known_at` (commit), `update`, `pin`,
`unpin`, `forget`, `history`.
The bundled `memory` skill tells Claude when to use them.
