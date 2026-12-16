# Engram memory plugin for Claude Code

This folder is a Claude Code plugin marketplace with one plugin,
`engram-memory`. See `plugins/engram-memory/README.md` for what it does.

## Install on your computer

1. Copy this folder somewhere it can stay, for example `~/engram-plugin`
   (Windows: `C:\Users\you\engram-plugin`). Claude Code loads it from there.
2. Make sure Python 3.10 or newer is installed (`python3 --version`, or
   `python --version` on Windows).
3. Add the marketplace and install the plugin:

   ```bash
   claude plugin marketplace add ~/engram-plugin
   claude plugin install engram-memory@engram --config python_command=python3 --config nudge=true
   ```

   On Windows: `--config python_command=python`.
4. Start Claude Code in a repository. `/mcp` lists the `engram` server, and
   the first session says "no notes yet".

To remove it: `claude plugin uninstall engram-memory@engram` and
`claude plugin marketplace remove engram`. Each repository's notes stay in
`.git/engram/` until you delete that folder.

## For development

- `python3 build.py` copies `../src/engram` into the plugin after a change.
- `python3 simulate.py /path/to/a/repo` runs 30 checks of simulated sessions
  (hooks and server as separate processes) on a scratch clone of that repo.
- `claude plugin validate ./plugins/engram-memory` checks the plugin.
