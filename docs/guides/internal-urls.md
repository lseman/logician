---
title: Internal Resources
description: rag://, pr://, issue://, local://, and other internal URL schemes.
---

# Internal Resources

Logician exposes internal resources through special `scheme://target` URLs that
you can pass to the `read` and `write` tools. Schemes are case-insensitive.
Prefix a literal filename with `./` if it contains `://`.

## RAG — `rag://`

Retrieval-Augmented Generation operations on the document vector store:

| URL | Action |
|---|---|
| `read rag://` | Shows usage help |
| `read rag://list` | Lists indexed document IDs |
| `write rag://search` | Search docs — pass JSON `{"query":"...", "k?:number"}` |
| `write rag://ingest` | Ingest a document — pass JSON `{"path":"...", "docId?:string"}` |
| `write rag://delete` | Remove a document — pass JSON `{"docId":"..."}` |

`rag://` also has corresponding core tools (`rag_search`, `rag_ingest`,
`rag_list`, `rag_delete`) available for direct invocation. The URL form is
generally preferred when working from the agent prompt.

## GitHub — `pr://` and `issue://`

Read pull requests and issues through your configured GitHub MCP server:

### `pr://`

| URL | Action |
|---|---|
| `pr://owner/repo` | List open PRs |
| `pr://owner/repo/1428` | PR details |
| `pr://owner/repo/1428/files` | Changed files |
| `pr://owner/repo/1428/comments` | Comments |
| `pr://owner/repo/1428/reviews` | Reviews |
| `pr://owner/repo/1428/commits` | Commits |

### `issue://`

| URL | Action |
|---|---|
| `issue://owner/repo` | List open issues |
| `issue://owner/repo/42` | Issue details |
| `issue://owner/repo/42/comments` | Comments |
| `issue://owner/repo/42/sub-issues` | Sub-issues |

Both require a GitHub MCP server configured; they return a diagnostic message
when unavailable.

## Local workspace and artifacts — `local://`

Reads files under `.logician/artifacts/`. Supports writes. Numeric hosts access artifacts by ID; line-range selectors work on artifacts.

| URL | Action |
|---|---|
| `read local://<path>` | Read a file in the artifacts directory |
| `read local://0` | Read artifact by numeric ID |
| `read local://0:10-30` | Artifact with line range |
| `read local://0:raw` | Artifact verbatim |
| `read local://` | List artifacts directory |
| `write local://<path>` | Write a file in the artifacts directory |
## Merge conflicts — `conflict://`

Lists merge conflicts in a file; `conflict://<file>:<index>` reads one block.
`write conflict://<file>` with `content` set to `ours`, `theirs`, `ours+theirs`,
or `base` resolves that block (or every block for the bare form).

## Subagents — `agent://`

Lists and reads completed subagent results. Use `agent://` to list, `agent://<id>` for the full result, and dot-notation for field access.

| URL | Action |
|---|---|
| `read agent://` | List completed agent IDs |
| `read agent://<id>` | Full result as JSON |
| `read agent://<id>/content` | Final output text only |
| `read agent://<id>/status` | Completion status |
| `read agent://<id>/details.metrics.turns` | Agent metrics |

## Documentation — `log://`

Reads documentation in the workspace `docs/` directory:

| URL | Action |
|---|---|
| `log://` | List documentation |
| `log://guides/` | List doc categories |
| `log://<path>` | Read a doc file |

## Remote hosts — `ssh://`

Reads and writes files on remote hosts via SSH/scp:

| URL | Action |
|---|---|
| `ssh://` | List configured hosts (see `~/.logician/ssh.json`) |
| `ssh://<host>/path` | Read a remote file |
| `write ssh://<host>/path` | Write a remote file |

Writes stage to a temporary file on the remote host and move it into place,
so a failed write never corrupts the target. Existing regular files are
replaced in place (inode and permission bits preserved); directories and
special files are refused; symlinks are replaced with regular files rather
than written through.

## Skills — `skill://`

Reads a loaded skill's full instructions. The `<name>` must be an exact skill
name; invalid names are rejected. Extra paths, queries, and fragments are not
supported.

## `memory://`

| URL | Action |
|---|---|
| `memory://list` | List observations |
| `memory://memories` | List durable memories |

## `xd://` device addresses

Tools that support it can also be invoked via `xd://` device addresses. This is
an alternative way to call tools, using the `write` tool to dispatch JSON
payloads.

| Device | Tool |
|---|---|
| `xd://git` | Git operations |
| `xd://sandbox` | Sandbox commands |
| `xd://file_diff` | File diff |
| `xd://browser` | Browser automation |
| `xd://lsp` | Language server protocol |
| `xd://hub` | Named processes; peer coordination when a message bus is supplied |

To list available devices: `read path="xd://"`

To view a device's schema: `read path="xd://<device>"`

Default tools created for an `AgentRuntime` use a runtime-owned process registry
and log directory. Separate runtime instances may use the same process name
without sharing the process or its output. Closing that runtime drains its
non-detached launches and rejects later launches through its manager.

Named-process readiness can require a log pattern, a listening TCP port, or both.
Log patterns can span output chunks; TCP probes retry until the readiness
deadline. A process that closes before satisfying readiness fails the check.
Process exit waits report the recorded exit code and signal. A pattern wait
requires the requested output even when the process is already running.

Interrupting a process startup while it waits for readiness terminates that
startup's child process group and waits for it to close. Interrupting an
observation wait cancels the wait while leaving the named process running.
On POSIX, named children use separate process groups. Children started inside
a runtime's process scope participate in its shutdown unless the launch
explicitly requests `detached`, which keeps them outside runtime cleanup.

Stopping a named process sends TERM to its POSIX process group and waits for
output pipes to close. It force-kills surviving group members when the leader
exits, or after the five-second grace deadline. This allows the leader's graceful
cleanup to finish while preventing descendants from keeping the stop operation
open. Explicit manager cleanup also terminates process groups.

Process names must be 1–48 letters, digits, dots, underscores, or hyphens,
starting with a letter or digit. Launch validation runs before replacing an
existing process. Named processes currently use pipes; PTY allocation,
automatic restart policies, and persistent restoration are unavailable. Requests
for `pty: true`, `persist: true`, or a restart policy other than `no` fail with
an error. Use the explicit `restart` operation to relaunch a saved launch spec.

Named-process log previews retain at most 10,000 completed lines and 1,048,576
UTF-16 code units of recent text. Oversized lines keep their tail. Log cursors
are absolute line positions, so they continue working after older lines are
evicted. An unfinished final line is marked partial and does not advance the
cursor until it completes; a later read can return its updated contents.
Truncated previews identify the disk log path, and disk capture errors are
reported. Disk-write backpressure pauses child output until the log can accept
more data.

To invoke a device: `write path="xd://<device>" content="<json>"`

## Project rules (`rule://`)

`read path="rule://list"` lists the runtime's available rules, and
`read path="rule://<name>"` reads one rule's content and source. Rule names are
opaque internal targets. Each runtime has its own catalog, so opening another
workspace does not replace its rule content or completions. Project-authored
rules load only for trusted projects, and main-turn startup waits for that
discovery to finish. Rules are read-only through this protocol.

## `read_skill` tool

The `read_skill` tool loads a skill's full instructions on demand. The system
prompt only advertises a compact skill catalog (name + description); the agent
calls `read_skill` with an exact skill name to pull the full SKILL.md body when
it decides to use a skill.

```
read_skill(name: string): string
```
