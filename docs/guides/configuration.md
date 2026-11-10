---
title: Configuration
description: .logician.json, environment variables, and runtime settings.
---

# Configuration

Logician resolves configuration once at startup from user settings, trusted
project settings, and environment overrides. The resolved snapshot is passed to
the runtime; the harness and subagents do not reread files independently.

## Live configuration writes

Interactive `cfg://` writes require approval or an existing session grant.
Concurrent writes are processed in order, so each approval shows the value
committed by the preceding cfg write. Interruption cancels queued or uncommitted
changes; a late answer cannot apply them or grant approval for future writes.
The TUI closes the cancelled question by ID, preserving any newer prompt.
Saving a value still reports underlying project/environment precedence, even
after an earlier cfg session override.

Cfg reads use the running session’s values for live settings, including changes
made through the UI or `/auto`. Approval prompts use those same current values.
Settings that require a restart still show resolved file/environment values;
save warnings retain the underlying project/environment provenance.

## Question cancellation

The `ask` tool forwards its execution signal to the question handler. Cancelling
a turn or reaching a tool deadline withdraws the question and closes its matching
TUI popup. Legacy handlers that ignore the signal no longer keep the tool call
waiting; a late answer cannot become a successful tool response.

## Permission cancellation

Tool approval callbacks receive an optional abort signal. Cancelling a turn
withdraws pending approvals, closes the matching TUI popup, and prevents late
answers from installing a session grant. Core tool preparation also releases
legacy callbacks that ignore cancellation. Overlapping requests with the same
tool-call ID are denied rather than replacing an active approval.

## Todo policy

`"todoEnabled": false` omits the todo tool and its eager requirement. CLI settings
default to disabled. With `"todoEnabled": true`, todo policy can request an initial
phased plan and inject bounded reminders for unfinished work. Questions use the
current request when deciding whether to request a todo. Successful read-only
results do not advance the mutation reminder counter.

Todo policy composes with existing startup hooks and post-tool diagnostics.
Completion reminders enter steering so the current run can continue; an explicit
stop decision from an earlier hook is preserved.

## RTK command proxying

`"rtkProxyEnabled": true` asks the installed `rtk` executable to rewrite
supported bash commands before execution. Unsupported commands, a missing
executable, and rewrite failures use the original command. Changing this setting
through runtime settings also updates an existing agent session; the next
submitted turn uses the new value. The active turn keeps its starting snapshot.

## Configuration file

Put user-wide settings in `~/.logician/settings.json` and trusted project
overrides in `.logician.json`:

```json
{
  "baseUrl": "http://127.0.0.1:8080",
  "model": "model-id",
  "maxTokens": 8192,
  "temperature": 0.7,
  "permissionMode": "ask",
  "permissions": {
    "allow": ["read", "grep"],
    "deny": []
  },
  "inferenceMode": "none",
  "thinkingLevel": "off",
  "verifiedStopEnabled": true,
  "compaction": {
    "enabled": true,
    "reserveTokens": 16384,
    "keepRecentTokens": 20000
  },
  "maxParallelAgents": 4,
  "mcpServers": {
    "docs": {
      "command": "docs-mcp",
      "args": []
    }
  },
  "plugins": {}
}
```

Object-valued sections are merged recursively across user and project layers,
including `permissions`, `compaction`, `lsp.serverOverrides`, MCP servers, and
truncation limits. A project override therefore does not erase unrelated user
settings in the same section. Project configuration is ignored until the
workspace is trusted.

`verifiedStopEnabled` activates the built-in deterministic stop policy. After
a file mutation, the agent must produce successful evidence from a relevant
test, typecheck, lint, check, or build command before the run can settle.

Writes made by selectors and `/settings` update only the selected field in the
user file via an atomic replacement. Starting Logician, switching sessions, or
applying a resolved setting never writes configuration.

## Legroom SDK mode

Legroom can compress the outbound provider payload through a persistent Python
worker, without enabling its HTTP proxy. Install `legroom` in the Python
environment used to launch Logician, then configure:

```json
{
  "legroom": {
    "mode": "sdk",
    "python": "python3",
    "args": ["-m", "legroom.sdk_worker"],
    "failOpen": true,
    "timeoutMs": 30000,
    "config": {
      "protect_recent": 2,
      "use_model_profile": true,
      "ccr_enabled": false
    }
  }
}
```

The worker starts lazily on the first provider request and exits with Logician.
Only outbound `messages` are transformed; stored session history remains
unchanged. `failOpen` defaults to `true`, returning the original messages if
the worker is unavailable, rejects a request, or exceeds `timeoutMs`.

## Environment variables

Logician also loads `~/.logician/.env` at startup. Use it for secrets referenced by MCP header or process-environment placeholders; do not commit secrets to project configuration.

| Variable | Description | Default |
|---|---|---|
| `LOGICIAN_LLM_URL` | LLM API endpoint | `http://127.0.0.1:8080` |
| `LOGICIAN_MODEL` | Model name | configured model |
| `LOGICIAN_SYSTEM_PROMPT` | System prompt override | configured prompt |
| `LOGICIAN_CONTEXT_WINDOW` | Context-window token count | provider/config value |
| `LOGICIAN_HOOKS` | Enable runtime hooks (`0` disables) | config value |
| `LOGICIAN_REASONER` | Structured pre-reasoner ID | `none` |

## Structured reasoners

Reasoners are opt-in and disabled by default. When enabled, the selected reasoner produces advisory analysis before the normal agent loop; the agent still verifies that analysis and can use tools normally.

```json
{
  "reasoner": "reflexion",
  "reasonerConfig": {
    "maxTrials": 2
  }
}
```

Available IDs are `ssr`, `tot`, `got`, `reflexion`, `self_consistency`, `best_of_n`, `auto_cot`, `in_context_cot`, and `cover`. Use `none` to disable them. The `/reasoner` command changes and persists the active mode.

## Persistent memory (memoriam)

Persistent memory is provided by the standalone
[memoriam](https://github.com/lseman/memoriam) engine, embedded as an
out-of-process JSON-lines SDK worker (the same pattern as Legroom above).
Enable it with a `memoriam` block:

```json
{
  "memoriam": {
    "mode": "sdk",
    "python": "/path/to/memoriam/.venv/bin/python",
    "args": ["-m", "memoriam.integration.sdk_worker"],
    "failOpen": true,
    "timeoutMs": 30000,
    "config": { "db_path": "~/.logician/memories.db" }
  }
}
```

Omit the block or set `"mode": "off"` to run without persistent memory.
`failOpen` (default `true`) keeps the agent turn alive if the worker is
unreachable or slow; `config.db_path` is the SQLite database path.

Each turn, the worker retrieves a compact memory context and the runtime
prepends it to the provider payload. `/memory` and `/obs` in the TUI drive the
worker directly — listing, searching, consolidating, and clearing memories and
observations. Memory retrieval searches both durable memories and the episodic
observation store; current-session observations are never reinjected because
they already exist in the active transcript, so retrieval surfaces prior
sessions' knowledge instead.

See [Evolving memory](../architecture/evolving-memory.md) for lifecycle,
validity, and consolidation details.

## Runtime settings

View and modify settings during a session:

```text
/settings
/permissions acceptEdits
/thinking off
/mode
/reasoner reflexion
```

## Priority

Configuration is resolved in this order (highest priority first):
1. Environment variables
2. Explicit runtime selections (which persist only when the user changes them)
3. Trusted project `.logician.json`
4. User `~/.logician/settings.json`
5. Built-in defaults

Run `logician doctor --json` to inspect the selected config path, validation
warnings, and effective backend, permission, MCP, and diagnostics settings.
The report also includes a config precedence table (`config.provenance`)
attributing every key you set to the layer that supplied its value
(`global`, `project`, or `env`), which is the fastest way to find out where
a surprising value comes from. The doctor is read-only and does not connect
to the model or MCP servers.
