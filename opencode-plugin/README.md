# Engram for opencode

`opencode-engram-mind` gives [opencode](https://opencode.ai) the same
per-repository memory as the Engram Claude Code plugin. Nothing else to set up:
the plugin carries Engram with it and only needs Python 3.10 or newer.

What it does in every project that is a git repository:

- **Registers the Engram MCP server** (tools `engram_briefing`,
  `engram_remember`, `engram_recall`, `engram_update`, `engram_pin` and the rest).
  The memory lives in `.git/engram/memory.engram`, the same store the Claude
  Code plugin uses, so both tools share one memory.
- **Briefs the model when a session starts**: recent decisions, pinned notes
  and the last sessions go into the system prompt.
- **Shows linked notes when a file is edited**: after an edit, the notes tied to
  that file are added to the tool result, so the model sees "don't put settings
  in code" right when it touches the file.
- **Keeps a log of each session**, and once per session, if the model edited 3
  or more files and saved nothing, asks it whether anything is worth
  remembering.

## Install

From npm (once published), for every project:

```
opencode plugin opencode-engram-mind -g
```

From a clone of this repository, before that:

```
git clone https://github.com/beelito/engram-mind
opencode plugin ./engram-mind/opencode-plugin -g
```

Leave out `-g` to add it to the current project only. Restart opencode after
installing.

### Windows

The plugin looks for Python as `py -3`, then `python`, then `python3`. If yours
lives elsewhere, set it in `opencode.json`:

```json
{"plugin": [["opencode-engram-mind", {"python": "C:\\Python312\\python.exe"}]]}
```

or set the `ENGRAM_PYTHON` environment variable.

## Options

Pass them as the second item of the plugin entry, as above.

| Option   | Default | What it does |
|----------|---------|--------------|
| `python` | found   | Python to run Engram with |
| `embed`  | none    | Meaning model, e.g. `fastembed` (needs `pip install fastembed`) |
| `brief`  | `true`  | Put the briefing in the system prompt |
| `nudge`  | `true`  | Ask once per session to save a note after a big change |

To run the MCP server yourself instead, add an `mcp.engram` entry to your
config; the plugin then leaves it alone and only adds the briefing and hooks.

## Just the tools, no plugin

If you'd rather have only the MCP tools, install Engram with
`pip install engram-mind` and add this to `opencode.json`:

```json
{"mcp": {"engram": {"type": "local",
                    "command": ["engram-code-mcp", "--project", "."]}}}
```

You get the tools but not the briefing, the edit notes or the save nudge.

## Keeping it in sync

`lib/engram/` is a copy of `src/engram/`. After changing the library, copy it
again before publishing.
