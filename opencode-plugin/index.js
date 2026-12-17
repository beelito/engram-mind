// Engram memory for opencode: one memory per git repository, shared with the
// Claude Code plugin (it lives in .git/engram/memory.engram).
//
// What it does, with nothing to set up:
//   - adds the "engram" memory server (remember, recall, update, pin ...)
//   - puts the repository's briefing in the system prompt of every session
//   - the first time a session edits a file, shows the notes linked to it
//   - when a session goes idle, writes its log note; once per session, if it
//     edited several files and saved nothing, asks it to save what matters
//
// The memory itself is the Python library bundled in ./lib (Python 3.10+).
// Options (in opencode.json: "plugin": [["opencode-engram", { ... }]]):
//   python   the Python command, e.g. "py" on Windows (found by itself if left out)
//   embed    a meaning model for recall, e.g. "fastembed" (default: words only)
//   nudge    false to never ask a session to save notes (default true)
//   brief    false to leave the briefing out of the system prompt (default true)

import { spawn, spawnSync } from "node:child_process"
import path from "node:path"
import { fileURLToPath } from "node:url"

const HERE = path.dirname(fileURLToPath(import.meta.url))
const LIB = path.join(HERE, "lib")
const EDIT_TOOLS = new Set(["edit", "write", "multiedit", "patch", "apply_patch"])
const HOOK_TIMEOUT = 20_000

let python = null // [command, ...args] once found

function findPython(wanted) {
  if (python) return python
  const tries = wanted ? [String(wanted).split(" ").filter(Boolean)]
    : process.platform === "win32" ? [["py", "-3"], ["python"], ["python3"]] : [["python3"], ["python"]]
  for (const t of tries) {
    const r = spawnSync(t[0], [...t.slice(1), "-c", "import sys; print(sys.version_info >= (3, 10))"],
      { encoding: "utf8", timeout: 10_000, windowsHide: true })
    if (r.status === 0 && r.stdout.trim() === "True") return (python = t)
  }
  return null
}

function env() {
  const sep = process.platform === "win32" ? ";" : ":"
  const old = process.env.PYTHONPATH
  return { ...process.env, PYTHONPATH: old ? LIB + sep + old : LIB, PYTHONIOENCODING: "utf-8" }
}

// Runs one of the shared hooks (engram.code_hooks) and returns its JSON answer, or null.
function hook(event, data) {
  const py = python
  if (!py) return Promise.resolve(null)
  return new Promise((resolve) => {
    const child = spawn(py[0], [...py.slice(1), "-m", "engram.code_hooks", event],
      { env: env(), windowsHide: true })
    let out = ""
    const timer = setTimeout(() => child.kill(), HOOK_TIMEOUT)
    child.stdout.on("data", (b) => (out += b))
    child.on("error", () => { clearTimeout(timer); resolve(null) })
    child.on("close", () => {
      clearTimeout(timer)
      try { resolve(out.trim() ? JSON.parse(out) : null) } catch { resolve(null) }
    })
    child.stdin.end(JSON.stringify(data))
  })
}

const context = (answer) => answer?.hookSpecificOutput?.additionalContext || ""

// The files an edit tool call changes.
function editedFiles(tool, args) {
  if (!args) return []
  const one = args.filePath || args.file_path || args.path
  if (one) return [one]
  const text = args.patchText || args.patch || args.input || ""
  const found = []
  for (const m of String(text).matchAll(/^\*\*\* (?:Add|Update|Delete) File: (.+)$/gm)) found.push(m[1].trim())
  return found
}

export const EngramPlugin = async ({ client, directory, worktree }, options = {}) => {
  const opts = options || {}
  const py = findPython(opts.python || process.env.ENGRAM_PYTHON)
  const folder = worktree || directory
  const briefs = new Map() // sessionID -> Promise<string>
  const pending = new Map() // callID -> notes to show after the edit
  const children = new Map() // sessionID -> is a subagent session
  if (!py) {
    console.error("[engram] Python 3.10 or newer was not found; set the plugin option \"python\".")
    return {}
  }

  const isChild = async (sessionID) => {
    if (!children.has(sessionID)) {
      try {
        const s = await client.session.get({ path: { id: sessionID } })
        children.set(sessionID, Boolean(s?.data?.parentID))
      } catch { children.set(sessionID, false) }
    }
    return children.get(sessionID)
  }

  return {
    async config(cfg) {
      cfg.mcp = cfg.mcp || {}
      if (cfg.mcp.engram) return // the user's own setting wins
      const command = [...py, "-m", "engram.code_server", "--project", folder]
      if (opts.embed) command.push("--embed", String(opts.embed))
      cfg.mcp.engram = { type: "local", command, environment: { PYTHONPATH: env().PYTHONPATH }, enabled: true }
    },

    async "experimental.chat.system.transform"(input, output) {
      if (opts.brief === false || !input.sessionID) return
      if (!briefs.has(input.sessionID)) {
        briefs.set(input.sessionID, hook("SessionStart", {
          cwd: folder, session_id: input.sessionID, source: "startup",
        }).then(context))
      }
      const text = await briefs.get(input.sessionID)
      if (text) output.system.push(text)
    },

    async "tool.execute.before"(input, output) {
      if (!EDIT_TOOLS.has(input.tool)) return
      const notes = []
      for (const file of editedFiles(input.tool, output.args)) {
        const text = context(await hook("PreToolUse", {
          cwd: folder, session_id: input.sessionID, tool_name: "Edit", tool_input: { file_path: file },
        }))
        if (text) notes.push(text)
      }
      if (notes.length) pending.set(input.callID, notes.join("\n\n"))
    },

    async "tool.execute.after"(input, output) {
      if (EDIT_TOOLS.has(input.tool)) {
        for (const file of editedFiles(input.tool, input.args)) {
          await hook("PostToolUse", {
            cwd: folder, session_id: input.sessionID, tool_name: "Edit", tool_input: { file_path: file },
          })
        }
        const notes = pending.get(input.callID)
        if (notes) {
          pending.delete(input.callID)
          output.output = (output.output ? output.output + "\n\n" : "") + notes
        }
      } else if (/^engram_remember$/.test(input.tool)) {
        await hook("PostToolUse", { cwd: folder, session_id: input.sessionID, tool_name: "engram__remember" })
      }
    },

    async event({ event }) {
      if (event.type !== "session.idle") return
      const sessionID = event.properties?.sessionID
      if (!sessionID || (await isChild(sessionID))) return
      let last = ""
      try {
        const res = await client.session.messages({ path: { id: sessionID } })
        const msgs = res?.data || []
        for (let i = msgs.length - 1; i >= 0; i--) {
          if (msgs[i].info?.role !== "assistant") continue
          last = (msgs[i].parts || []).filter((p) => p.type === "text").map((p) => p.text).join("\n")
          if (last) break
        }
      } catch {}
      const answer = await hook("Stop", { cwd: folder, session_id: sessionID, last_assistant_message: last })
      if (opts.nudge !== false && answer?.decision === "block" && answer.reason) {
        const send = client.session.promptAsync || client.session.prompt
        try {
          await send.call(client.session, { path: { id: sessionID }, body: { parts: [{ type: "text", text: answer.reason }] } })
        } catch {}
      }
    },
  }
}

export default { id: "engram", server: EngramPlugin }
