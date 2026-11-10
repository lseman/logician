---
title: Terminal UI
description: TUI features, keybindings, layouts, and terminal compatibility.
---

# Terminal UI

The Logician TUI is designed for real terminal environments — SSH sessions,
tmux, and local terminals. Its layout adapts to narrow terminals while keeping
the transcript, composer, and current execution state visible.

## Layout

```text
◆ LOGICIAN

  RESPONSE
  I found the failing boundary and updated the parser.

  COMMAND  bun test packages/log-core
  OUTPUT   42 pass, 0 fail

  COMPOSER             / Enter commands · @ files · Enter send · Ctrl+E steer
  › Ask Logician…
  ──────────────────────────────────────────────────────────────────────────────
  ● READY │ model │ cwd │ branch │ thinking mode
```

The main transcript is scrollable. Tool activity is rendered as compact cards
that can be focused and expanded, while longer-lived workflows can open a work
surface or fullscreen overlay without replacing the conversation. An empty
session shows project-aware starting actions; typing `/` opens the searchable
command palette, `@` starts file mention completion, and internal resource
URLs (`skill://`, `memory://`, `local://`, `log://`, `ssh://`) get inline
completion as you type the token before the cursor.

## Keybindings

| Key | Action |
|---|---|
| `Enter` | Submit instruction |
| `Ctrl+E` | Immediately steer the active turn with the composer text |
| `Esc`, `Esc` | Clear the composer, then safely interrupt the active turn and restore its prompt |
| `Ctrl+C` | Immediately request interruption |
| `Ctrl+O` | Expand or collapse all tool results |
| `Alt+J` / `Alt+K` | Focus the next or previous tool result |
| `Alt+Enter` | Expand or collapse the focused tool result |
| `Ctrl+L` | Open the model selector |
| `Ctrl+S` | Open the session manager |
| `Ctrl+K` | Cycle the sandbox command/device profile |
| `Ctrl+P` | Toggle plan/act permission mode |
| `Ctrl+I` | Toggle autonomous/minimal execution policy (enhanced keyboard protocol) |
| `Ctrl+M` / `Alt+M` | Open the inference-mode selector |
| `Ctrl+G` | Jump to a file in the current working set |
| `Ctrl+Shift+T` | Cycle the thinking display mode |
| `Ctrl+A` | Open the autoresearch dashboard |
| `/` | Open command palette |
| `/help` | Show the live command reference |

## Goals, Auto, and sandbox commands

`/goal <objective>` starts work immediately and checks the outcome after each
agent turn using the configured provider and actual conversation/tool results.
For example, `/goal fix the failing parser tests or stop after 5 turns` sets a
five-turn budget; the default is 50. Use `/goal status`, `/goal pause`,
`/goal resume`, or `/goal clear` to control it. Interrupting pauses the goal and
cancels its work. A blocked run or a request for user input pauses it too. Goals
are saved per conversation under `.logician/goals` and restore paused; returning
to a saved session never starts unattended work. The last evaluator finding and
its turn number survive pause/restore separately from status messages. Resuming
includes that historical checkpoint and asks the agent to revalidate it against
current state. Attempt counts are saved before admitted turns begin. If a save
fails, active goal work pauses; restore storage access and use `/goal resume`
to retry. It does not automatically resume when storage becomes writable.
Completion is a model judgement
from bounded recent evidence, so review the reported verification results.

`/auto status` explains the execution mode and iteration limit. `/auto on` enables
the harness's built-in continuation and verification policies, subject to their
individual settings; `/auto off` selects Minimal. `/auto toggle` switches modes.
The TUI saves changes to the execution preference. Changes apply to the next
submitted turn; the active run retains its starting policy. Permissions and
sandbox settings remain independent. A saved `/goal` has its own
turn budget and explicit pause/resume controls.

`/sandbox echo "hello world"` or `/sandbox run <command>` executes the complete
shell expression directly, with no model request. `/sandbox profile code` selects
a profile for this runtime; `/sandbox status` reports its scope and Bubblewrap
availability. Profiles are `none` (host execution), `code` (read-only host and
workspace, private writable temporary files and home, no network), and `full`
(the same filesystem policy with additional namespaces). Isolated profiles use a
small inherited environment without provider API credentials, and fail closed
when Bubblewrap cannot run. They still expose the host filesystem for reading;
this is not a secret-files isolation boundary. The default command timeout is
60 seconds, and interruption terminates the child process group.

The footer's `sbx-tool` indicator applies to `/sandbox` and `xd://sandbox`.
Ordinary tools such as bash, Python, MCP, and file editing use their own execution
and permission policies. Sandbox profiles are user controlled; model arguments
cannot select a weaker profile.

## Terminal compatibility

Works with any VT100-compatible terminal:
- `xterm`, `gnome-terminal`, `konsole`, `alacritty`, `kitty`
- SSH sessions (local or remote)
- tmux and screen
- Windows Terminal

## Input modes

- **Normal** — type instructions naturally
- **Steering** — press `Ctrl+E` during a turn to interrupt and steer now
- **Paste** — pasted text is processed as a single instruction
- **Bash** (`$` prefix) — input bar highlights in bash mode color
- **Python** (`$` with Python prompt) — input bar highlights in Python mode color

The input bar uses theme-aware color caching: mode colors, placeholder text, and clipping indicators are re-rendered only when the theme or width changes, reducing flicker during rapid typing.

## Streaming output

Provider output and tool progress stream in real time:
- Thinking content appears when the provider exposes it and thinking is enabled
- Tool calls show before execution
- Results display immediately after completion
- Tool cards remain compact by default and can be focused or expanded with the
  keybindings above

## Code, files, and diffs

Fenced code in responses and expanded reasoning uses the same compact frame:
its header shows the language and logical line count, and open blocks show their
streaming state. Both backtick and tilde fences are supported, including longer
fences containing shorter backtick runs. Blank source rows and indentation are
preserved. Long code lines soft-wrap at the available terminal width, with ANSI
colors and Unicode graphemes carried across the wrap.

File previews have padded line-number gutters. Continuation rows leave the line
number blank, so a long source line remains visibly one logical line. Collapsed
previews highlight only their visible prefix. Diffs keep addition/removal markers
in their semantic colors while preserving syntax colors and repeated spaces in
wrapped code.

Highlighting follows the active palette and updates when the theme changes.
Unknown language labels remain readable as plain code. Nix, Dart, Dockerfile,
and CMake join the common language set; extensionless build files and modern
module filename extensions are recognized. Vue, Svelte, and Astro currently use
XML highlighting rather than framework-specific grammars.

Automatic grammar detection is skipped for inputs over 12,000 characters;
explicit-language highlighting is skipped over 200,000 characters. The source
still renders as plain code. The parsing cache is bounded by both entry count
and retained text size so long sessions do not retain every historical block.

For visual review of the actual renderers in dark and light palettes:

```sh
bun packages/log-tui/src/__tests__/preview-code-surfaces.ts /tmp/logician-code-surfaces.html
```

Open the generated HTML in a browser. This fixture renders the same response,
file, diff, and streaming surfaces as the TUI; it is not a screenshot of a live
terminal session.
