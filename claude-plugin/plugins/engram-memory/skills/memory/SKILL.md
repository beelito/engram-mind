---
name: memory
description: When and how to save and recall long-term notes about this repository with the engram memory tools (remember, recall, known_at, update, pin). Use when a decision is made, a gotcha or convention is found, work is left open, or past context about this codebase is needed.
---

# Repository memory (Engram)

This repository has a long-term memory that outlasts sessions. A briefing of
it is added when a session starts, and notes linked to a file are added
before that file is first edited. Its tools come from the `engram` server of
this plugin.

## What to save

Save a note with `remember` when something is learned that a later session
would otherwise have to rediscover:

| kind | when | example |
| :- | :- | :- |
| `decision` | a choice was made, with its reason | "Stitch files are parsed in an isolate so the UI never stalls." |
| `gotcha` | a trap and how to avoid it | "The OnePlus Pad crashes with the full 3D profile; use the lite one." |
| `convention` / `rule` | how code here is written or must be checked | "Run flutter test before every release tag." |
| `task` | work left open at the end of a session | "Export dialog still lacks the PES format." |
| `fact` | anything else durable | "Release builds upload straight to the GitHub release." |

- One short, self-contained sentence per note, with the reason when there is one.
- Pass `files` with the paths the note is about, so it comes back before those
  files are edited.
- On a feature branch, notes stay with the branch until it is merged. Use
  `scope: "shared"` for something true on every branch right away, such as a
  repository-wide convention.
- Don't save secrets, passing chatter, or what the code or git log already says
  plainly.

## Keeping notes true

- When a note stops being true, `update` it: new text, or status `outdated`
  (old versions stay in its history). Mark a `task` as status `done` when it's
  finished.
- `forget` removes a note for good; use it only when the user asks.
- When the user says a note must never be lost (a rare but costly gotcha, like
  a deploy step that bites twice a year), `pin` it, or pass `pinned: true` to
  `remember`. Pinned notes never fade and lead the briefing after the rules.
  `unpin` only when the user asks.

## Recalling

- Before saying something about this codebase's history isn't known, `recall`
  with a few distinctive words, or with `files`.
- `recall` with `all_branches: true` also shows notes from other branches.
- `known_at` with a commit, tag or branch shows what the memory held at that
  point, for questions like "what did we know when 0.9.9 shipped?".

The store is one local file inside this repository's `.git` folder, so it is
never committed or shared.
