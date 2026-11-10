---
title: Subagents
description: Delegate bounded tasks to child agents and collect their results.
---

# Subagents

Subagents run self-contained tasks with isolated conversation context. They share the configured workspace unless a workflow explicitly creates a Git worktree, so delegation is not automatically file-isolated.

```mermaid
flowchart LR
    Parent[Parent agent] -->|spawn task| ChildA[Child agent A]
    Parent -->|spawn task| ChildB[Child agent B]
    ChildA -->|events and final result| Parent
    ChildB -->|events and final result| Parent
    Parent --> Workspace[(Shared workspace by default)]
    ChildA --> Workspace
    ChildB --> Workspace
```

## Good delegation boundaries

Delegate work that is concrete, independently verifiable, and unlikely to overlap another writer: a focused investigation, one test suite, a bounded component, or a source review. Keep tightly coupled edits in one agent.

## Configuration

Use the flat bridge settings rather than a nested `subagents` object:

```json
{
  "maxParallelAgents": 4
}
```

The parent controls concurrency. Individual agent definitions can set their own model and turn limits. Child results and lifecycle events flow back to the parent, which remains responsible for integration and final verification.

Children use the same `AgentSession` harness as interactive runs. They inherit
the parent's Auto/Minimal profile and continuation, guard, retry, and parallel
tool settings. Auto can continue a length-truncated response when continuation
is enabled; Minimal and explicit continuation-off do not add that nudge.
The child still has its own prompt, scoped tools, process ownership, and
definition/task budgets. A length-truncated result is not evidence that the task
was completed; the parent remains responsible for verification.

Delegated tool metrics count entries into the underlying tool implementation,
including implementations that throw. They are recorded even when no tool budget
is configured. Calls denied by a delegated budget are excluded from execution
counts; a budget violation still makes the overall task result fail. Per-tool
limits do not prevent another permitted tool from running. Cached responses do
not enter the implementation and therefore are not new executions in these counts.

## Requirements and host verification

`expected_output` and `success_criteria` become written instructions in the
child's task. They are not independent graders: text-only contracts report
`acceptance.status: "not-required"`, make zero validation attempts, and do not
trigger fabricated verification retries.

Embedding callers of `runDelegatedAgent` can supply trusted commands through
`config.acceptance.verify`. These checks run after a child attempt, independently
of Auto/Minimal, and their actual results populate the acceptance receipt.
Failed checks can trigger bounded retries using the original task and failure
evidence. Whole-task deadlines include these commands. Passing checks do not
override cancelled, blocked, input-required, or iteration-exhausted runs.
Parent task verifiers are not automatically inherited by spawned children, and
model-supplied text criteria do not create executable verification commands.

## Commands and tools

- `/spawn <task>` starts a child task from the TUI.
- `/agents` (when contributed by the active capability set) shows child state.
- Programmatic agents use the registered delegation tools to spawn, message, interrupt, or wait for children.

## Child process ownership

Each delegated run owns its named-process registry, log directory, and shell
process scope. Siblings can use the same process name without sharing its state
or output. Non-detached processes are cleaned up before the child reports its
result, including on interruption. Explicitly detached hub launches opt out of
this cleanup. Peer messages use the shared bus described below.

Peer coordination does not grant process access. A child whose tool filter
excludes the process hub, including the built-in explorer, receives only peer
operations when a message bus is supplied. Its hub schema omits launch and
process-target fields; execution also rejects process operations and named
process targets. It can still send messages, wait for peers, list jobs, and read
its inbox.

## Definition validation

Custom Markdown agent definitions require a non-empty description. `name` falls
back to the filename when omitted; supplied names and model overrides must be
non-empty strings. `tools` accepts an array of non-empty tool names or a
comma-separated string. An omitted or explicitly empty array keeps the existing
all-parent-tools behavior; malformed allowlists are rejected rather than treated
as omitted.

`max-turns`, `max-tool-calls`, and each `tool-limits` value must be positive safe
integers. `tool-limits` must be an object keyed by non-empty tool names.
`max-execution-seconds` accepts finite durations of at least one millisecond,
rounds to milliseconds, and must fit the platform timer range (2,147,483,647 ms).
Invalid files are skipped before replacing an earlier definition, including a
built-in definition. Later valid definitions retain their existing precedence.

## Inter-subagent coordination

When `spawn_agents` runs multiple children concurrently, they share a message bus for peer communication. The unified `hub` tool exposes these operations:

- **`hub` with `op: "send"` and `to`** — Deliver a message to a specific sibling agent or broadcast to all (`"*"`).
- **`hub` with `op: "wait"` and `handles`** — Block until messages arrive from specified sibling agent IDs.
- **`hub` with `op: "jobs"`** — List all registered sibling agents and their current status.
- **`hub` with `op: "inbox"`** — Drain the agent's incoming message queue.

Peer waits observe messages addressed to the calling agent from the requested
handles, including broadcasts from those peers. They do not inspect the peers'
own inboxes or consume the messages; use `inbox` to drain received messages.
Interruption cancels the wait promptly. Timeout, bus reset, unregister, and peer
completion also release pending wait resources.

By default the bus is created for one `spawn_agents` invocation. Embedding callers may supply an existing bus to share coordination across invocations or singular `spawn_agent` calls. Named-process registries remain private to each child regardless of bus sharing.

```mermaid
flowchart LR
    Parent[Parent agent] -->|spawn_agents| Batch[Batch]
    Batch -->|register| Hub[(session-local bus)]
    Batch -->|hub send| Sibling[Sibling agent]
    Sibling -->|register| Hub
    Sibling -->|hub inbox| Hub
    Parent -->|results| Output[Final output]
```

Do not assume a child committed changes or used a worktree unless the task explicitly required and verified that workflow.
