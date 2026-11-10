---
title: Durability & Recovery
description: Continuation tracking, the thread ledger, file checkpoints, and run recovery.
---

# Durability & Recovery

Logician does not keep a single monolithic execution ledger. Durability is
split across a few focused, purpose-built mechanisms inside `log-core`,
each owning one kind of state.

::: tip Renamed from "Run Kernel"
Earlier versions of Logician centered durability on a single append-only
event ledger called the Run Kernel. It was replaced by a continuation-based
harness: less machinery, with durability distributed to the component that
actually needs it (thread state, file state, run status).
:::

## Continuation tracking

The harness turn loop (`execution/agent-loop.ts`) drives each
turn through intake, model call, tool execution, and hooks. In-memory runtime
status — phase (`idle` / `turn` / `compaction` / `branch_summary`),
streaming state, pending tool calls, retry attempts, and the last run
outcome — is projected by `events/runtime-state.ts` from the harness's
own event stream. This projection drives UI-facing status; it is
intentionally ephemeral and rebuilds from the next turn if lost.

Run-scoped policy (budgets, stop conditions, acceptance checks) is owned by
`policy/run-controller.ts`, `policy/run-budget.ts`, and
`policy/execution-policy.ts`; the pure vocabulary those files consume
(`RunBudgetLimits`, `RunOutcomeStatus`) lives under `contracts/` so
other layers can reference it without depending on the enforcement classes.
Task status shown to the harness comes from an optional, capability-supplied
`TaskLedger` (`contracts/task-ledger.ts`) — a read-only snapshot, not a
durable store itself.

## Runtime shutdown

Runtime shutdown is coordinated by
`packages/log-runtime/src/application/services/runtime-lifecycle.ts`. It first cancels work
and ends plugin hooks, then attempts each registered resource cleanup in order,
awaiting asynchronous operations including goal checkpoint flushing and kernel
shutdown. One cleanup failure cannot skip later resources or turn-state reset.
The shared shutdown promise rejects with the original error, or an
`AggregateError` containing all failures when more than one operation fails.

Detached children registered by shell tools are owned by an asynchronous process
scope (`packages/log-runtime/src/utilities/process-scope.ts`). Runtime turns, goal turns,
direct shell commands, and sandbox commands enter their runtime's scope. Stopping
that runtime kills its registered children; it does not use process-wide cleanup.
Inherited asynchronous work that registers a child after scope closure kills
that child immediately. Persistent bash terminal names resolve through a pool
per scope, so separate runtimes can each use `default` without sharing shell state.
Standalone tools retain their default pool, and the public shell utility still
offers explicit process-wide cleanup for hosts terminating every runtime.

## Thread ledger

`persistence/thread-ledger.ts` is the append-only record of
conversation changes. Rather than mutating history in place, rewinds,
branch merges, and compactions append a `projection` item with the
replacement messages and a typed reason (`restore`, `rewind`,
`branch-discard`, `branch-merge`, `compaction`, `clear`, `run-commit`). The
current message projection is derived from the entry list, so provenance
for how the transcript reached its current shape is preserved rather than
erased.

## File checkpoints

`persistence/file-checkpoints.ts` provides a `FileCheckpoints` instance owned by
each `ConversationState`. Its tool hooks capture files before the agent writes,
so `/rewind` can restore those paths alongside the conversation. Clearing or
rewinding another session does not change this stack. Frames are held in memory;
restored sessions start without earlier file frames.

Capture and restore behavior:

- One frame is opened per prompt and popped on rewind; within a frame, only
  the **first** write to a path records its pre-state — that's what the
  frame restores to.
- `write` / `edit` calls capture regular-file bytes before the write, with
  a 1 MB limit. Special files and symlinks are skipped. Only an observed
  missing path creates a deletion checkpoint; read errors are not absence.
- `bash` calls snapshot the working tree to a git tree object (via a
  temporary index; the real index and worktree are untouched) before and
  after the command. The diff identifies which paths the command mutated,
  and their pre-call contents come from the "before" tree. Git capture is
  asynchronous and cancellable; hooks await it without blocking terminal input.
  A private temporary directory owns the separate index and is cleaned afterward.
  This requires a git repository; gitignored and >1MB files are not captured.
- Restores touch only recorded paths. A later external edit to one of those
  paths can be overwritten by rewind; this is a snapshot restore, not a merge.
  A recorded regular file replaced by a symlink or special file is skipped.
  Binary bytes are preserved by both direct and Git-based capture.

Git failures during capture are silent; the corresponding bash mutation is
then simply not captured for that frame.

## Compaction checkpoints

When a transcript has been compacted repeatedly and keeps re-growing,
`packages/log-compaction/src/context/checkpoint.ts` resets it to a small, structured
handoff instead of compacting again. The current run's request is anchored before
compaction and retained verbatim, including images. Ordinary compaction also
re-inserts that request when its summary omitted it. Structured resets keep it
separate from the generated handoff, preventing later resets from treating the
handoff itself as the objective. Steering and follow-up messages delivered from
this run's session queues carry stable provenance IDs. Compaction preserves
them verbatim in delivery order after the historical data, so later constraints
remain authoritative. Inputs before the current submitted request are not pinned
into a new run.

The generated data summary bounds task fields, prioritizes unfinished tasks,
reports omitted task counts, and retains recent tool IDs, status/exit metadata,
head/tail output excerpts, and the last assistant state. Historical observations
are explicitly labeled as data requiring workspace revalidation. The preserved
request sets a minimum context size; it is not truncated to force a summary
budget. These mechanisms retain the submitted request rather than guaranteeing
that every earlier conversation detail survives compaction.

## Recovery model

Recovery responsibilities are split by what changed:

- **Conversation state** recovers by replaying the thread ledger's
  projection — a fresh `AgentRuntimeState` is rebuilt from the next event.
- **Workspace state** recovers via `/rewind`, using the file-checkpoint
  frame stack.
- **Context budget pressure** recovers via compaction, escalating to a run
  checkpoint reset if compaction alone isn't keeping pace.

There is deliberately no single global "replay this session from byte zero"
operation. Each mechanism is scoped to the state it owns and recovers
independently.
