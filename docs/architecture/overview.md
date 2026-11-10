---
title: System Overview
description: High-level architecture of the Logician system.
---

# System Overview

Logician is a TypeScript monorepo whose packages form a layered runtime.

## Package layers

```mermaid
graph LR
  subgraph Presentation
    A["@logician/log-tui"]
  end
  subgraph Runtime
    C["@logician/log-core"]
    D["@logician/log-runtime"]
    H["@logician/log-eoh"]
  end
  subgraph DataAndEvaluation["Data and evaluation"]
    M["memoriam + log-rag"]
    E["log-autoresearch + log-eval"]
  end
  A --> C
  A --> D
  D --> C
  D --> H
  D --> M
  D --> E
  C --> L[LLM Backend]
```

## Package details

### log-core

The foundation layer. Handles:
- LLM backend (OpenAI-compatible HTTP client)
- Agent loop execution
- Provider-facing runtime configuration
- Append-only agent session journal
- Compaction (context window management)
- Hook system
- Tool registry and execution

Context compaction lives in the foundation package `log-compaction`, which
depends on shared contracts and native engines rather than on `log-core`.

Inside the package, top-level modules declare dependency layers; nested
folders group execution phases, session coordination, and provider handling. A module imports (at runtime) only from its own layer or
below; `src/__tests__/architecture-boundaries.test.ts` enforces this, and
every new top-level folder must declare its layer there.

```text
0  contracts/ lifecycle/ events/         vocabulary, cancellation, event journal + runtime state
1  tools/ configuration/ evaluation/        tool registry/permissions, settings + model caps, trajectories
2  providers/                         LLM backend, adapters, message helpers, tokenizer
3  persistence/ guards/ rules/ policy/    journal + checkpoints, loop/output guards, stream rules,
   context/                          run policy and budgets, adaptive context
5  execution/ hooks/ extensions/          the agent loop + tool batches, hook bus, extension runner
6  agent/                          AgentSession: the stateful owner of a running agent
```

`contracts/` holds pure vocabulary (`TaskLedger`, `RunBudgetLimits`,
`AcceptanceConfig`, and similar) with no behavior, so every layer can share
one definition without a circular dependency. Product composition — wiring
log-core into a running agent — lives in `log-runtime`, not inside log-core
itself. The harness uses immutable configuration revisions, an append-only
thread ledger, a run-scoped policy controller, and an adaptive context
controller that plans request-scoped contributions under a token budget and
learns source utility from run outcomes.

Execution durability is split across the thread ledger, file checkpoints,
and run-scoped policy state — see
[Durability & Recovery](/architecture/run-kernel).

The evidence and invariants behind the current runtime boundaries are recorded
in [Runtime Design Decisions](/architecture/modernization).

### Client protocol

The dependency-free, versioned client protocol lives inside `log-core` and is
exported as `@logician/log-core/protocol`; its event vocabulary is exported as
`@logician/log-core/events`. `log-runtime` translates internal agent events into
ordered protocol notifications before they cross the application boundary.
The TUI and headless clients subscribe through `AgentRuntime.events` rather
than depending on runtime internals.

### log-runtime

Composes log-core into a running agent and hosts every optional product
capability. Source groups application services, optional features, and adapters; the module import graph is kept
acyclic by `src/__tests__/architecture.test.ts`, which also pins the set of
top-level folders:

```text
application/   AgentRuntime facade (agent-runtime.ts), session runner, TTSR coordinator,
               concern groups (commands/, configuration/, conversation/, goals/,
               lifecycle/, events/, delegation/, tasks/, rules/) and support/
features/  one folder per optional capability (see below)
tools/         the built-in tool set; builtin-blocks.ts assembles tools from capabilities
resources/     internal-URL router and protocols (cfg://, rule://, skill://, memory://, ssh://, …)
configuration/ settings schema registry, config loading/validation, env overrides, provenance
context/       system prompt, @file mentions, context inspection and learning store
events/        runtime event bus and agent-event mapping
transcript/    transcript model and selectors for clients
persistence/   TUI-facing session service
trust/         project trust store and checks
diagnostics/   doctor and native-addon diagnostics
adapters/      Claude Code plugin compatibility
utilities/     package-wide utilities (paths, JSON, shell, truncation, diffs, native addon)
```

Capabilities under `features/`:
- `reasoning/` — ToT, SSR, Reflexion, Best-of-N, Self-Consistency, Auto-CoT,
  In-Context CoT, GoT, plus a shared base and registry
- `delegation/` — subagent spawning and definitions
- `tasks/` — runtime-owned phased todo state and tool adapters
- `ask/` — structured mid-turn prompts back to the user
- `rag/` — retrieval-backed tools (backed by `@logician/log-rag`)
- `eoh/` — the `/eoh` controller for `@logician/log-eoh`
- `memoriam/`, `legroom/`, `lsp/`, `mcp/`, `skills/`, `interactions/`,
  `extensions/`, `repository-map/`, `prompts/`, `commands/`, `hub/`, `eval/`,
  `browser/`, `sdk/` — the remaining capability seams

`application/` is the orchestration layer on top. `AgentRuntime` remains the stable
client-facing facade, while application modules behind it own distinct state
transitions:

```text
AgentRuntime (compatibility facade)
├── TurnOrchestrator + SessionRunner       turn admission and execution
├── ConversationSession                   harness, history, queues, branches
├── ConversationIdentity                  session/event/hook/memory identity
├── CommandDispatcher                     slash, skill, and prompt routing
├── PluginLifecycle                       startup, resources, hooks, shutdown
├── RuntimeConfiguration + RuntimeActivity settings and observable run state
├── RuntimeWork + RuntimeLifecycle         busy state, cancellation, shutdown
└── ToolRouter + capability gateways      product capability adapters
```

Configuration owners live together under `application/configuration/`:
`packages/log-runtime/src/application/configuration/model-selector.ts` owns model
selection, and `packages/log-runtime/src/application/configuration/settings-gateway.ts`
normalizes settings mutations and projects their client view beside RuntimeConfiguration
and settings-patch parsing. Delegation's concrete subagent adapter lives at
`packages/log-runtime/src/application/delegation/subagent-coordinator.ts`, beside
AgentCoordinator. The generic support directory is not the home for these owners.

These seams keep orchestration policy out of the presentation layer and avoid
making the facade the owner of every subsystem. Tests exercise each module
through the same interface used by `AgentRuntime`.

`packages/log-runtime/src/application/lifecycle/runtime-work.ts` owns worker
membership for busy checks, cancellation, and shutdown admission. Cancellation
starts every adapter and drains all results, retaining every failure. Shutdown
closes all admissions synchronously, shares a single stop promise, and still
runs ordered lifecycle cleanup if an admission closer fails. Goal evaluation is
active work for conversation-switch admission.


`packages/log-runtime/src/application/tasks/runtime-tasks.ts` owns native task
state, the live ledger, policy synchronization, progress projection, and observer
lifetime. The facade supplies host callbacks and delegates hooks, clear, and close.
Task policy snapshots copy task objects so progress observers cannot mutate policy
through their event data.

Goal policy text and checkpoint rendering live in
`packages/log-runtime/src/features/commands/goal-prompts.ts`. The goal controller
uses the same objective/checkpoint format for initial work, resume, and continuation;
findings remain bounded data instead of becoming new instructions.

### Source navigation

The source layout separates coordination from execution and storage:

| Package | Main responsibilities |
| --- | --- |
| `log-core` | `agent/` owns interactive sessions; `execution/phases/` runs turns; `execution/provider/` handles model responses; `persistence/` stores conversations. |
| `log-runtime` | `application/` groups command, configuration, conversation, goal, lifecycle, event, task, rule, and delegation composition; `features/` contains optional capabilities; Claude hooks, plugin files, and validation live under separate adapter folders. |
| `log-tui` | `cli/` isolates bootstrap, trust prompting, and lazily loaded commands; `application/controllers/`, `application/sessions/`, and `application/goals/` coordinate the UI; terminal image and input protocols have separate folders. |
| `log-compaction` | `engine/` separates token estimates, cuts, summaries, trimming, and compaction; `context/` handles serialization and checkpoints. |
| `log-snapcompact` | `text/`, `rendering/`, and `archive/` separate text preparation, PNG generation, and archive layout. |
| `log-autoresearch`, `log-eoh` | `session.ts` owns session state; experiments/evolution, persistence, dashboards, and compaction have their own modules. |
| `log-rag` | Ingestion, model adapters, retrieval, storage, text processing, and evaluation have separate folders. |
| `log-eval` | `contracts/`, `execution/`, and `reporting/` separate input definitions, evaluation runs, and output. |

Package entry points remain facades. Explicit package export names stay stable;
source imports and export targets follow the new locations. Architecture tests
check the core layers and runtime module graph.

### log-eoh

Evolution of Heuristics ([arXiv:2401.02051](https://arxiv.org/abs/2401.02051)):
an evolutionary optimization engine with its own session logic, population
management, compaction, and dashboard. It's a standalone workspace package
that `log-runtime` wires in directly as one more capability. Not on the
runtime's critical path; opt-in.

### tui

The presentation layer. Handles:
- Terminal UI rendering
- Input handling
- Streaming output
- State management
- Layout and theming

### memoriam and log-rag

Workspace-scoped durable memory and document/repository retrieval, with hybrid
ranking, provenance, context budgets, and component evaluation. `memoriam` is a
standalone Python engine (`ecosystem/memoriam`) that the runtime embeds as an
out-of-process JSON-lines SDK worker, mirroring the `legroom` integration.
Memory claims use gated lifecycles, executable validity predicates, and
outcome-linked shadow learning; see [Evolving memory](./evolving-memory.md).

### log-autoresearch and log-eval

Measured experiment loops and independently graded coding-task trials. Agent
evaluation treats repository state and executable checks as authoritative; an
agent's own completion claim is retained only as diagnostic evidence.

Task ownership is explicit: `packages/log-runtime/src/features/tasks/state.ts`
owns atomic mutations and observer snapshots;
`packages/log-runtime/src/features/tasks/operations.ts` validates commands and
resolves phase/task selection; `packages/log-runtime/src/features/tasks/format.ts`
owns text and Markdown conversion; `packages/log-runtime/src/features/tasks/todo.ts`
binds them to the tool schema and read-only policy ledger. The runtime injects
its own store. Explicit phase selection is honored, and repeated labels require
a phase when the selection would otherwise be ambiguous.


## Data flow

```mermaid
flowchart LR
    User --> TUI --> Runtime["log-runtime"] --> Core["log-core"] --> Provider
    Provider --> Core
    Core --> Tools
    Tools --> Core
    Core --> Runtime
    Runtime --> Protocol["versioned notifications"] --> TUI --> User
```

### Worker and capability ownership

`AgentRuntime.memory` and `AgentRuntime.compression` expose capability operations.
Callers use these instead of top-level memory/compression forwarding methods or
raw worker accessors. Their interfaces omit lifecycle and enablement controls.
Configuration changes go through `updateSettings`; runtime shutdown closes the
capability gateways.

Each gateway owns its enabled state and its private worker. Workers translate
domain operations and responses. The shared internal `JsonlWorker` owns process
startup, ordered initialization, request IDs, timers, pending requests, and
shutdown. Responses, timeouts, write failures, and process termination settle
requests through one removal operation. Pending requests belong to a process
generation, so a late event from an old process cannot affect its replacement.
A request timeout retires the process generation and rejects its remaining
pending requests, preventing later work from queuing behind a blocked serial
SDK. A subsequent request starts a new process and repeats initialization;
timed-out operations are not automatically replayed.
Disposal is idempotent. Retired child processes receive SIGTERM followed by
SIGKILL after a two-second grace period if still running; child closure clears
the escalation timer. This targets the worker child, not arbitrary descendants,
and the synchronous close interface does not await process exit.

Context inspection and runtime status share measureInspectionTokens in
`packages/log-runtime/src/context/context-inspector.ts`. It measures the current
rendered system prompt once, excluding stale embedded system messages, alongside
conversation and tool definitions. Source-map conversation rows exclude system
messages. This remains synchronous heuristic inspection, not an exact provider
token count or a view of request-time memory injection.

Runtime skill and prompt discovery lives under application/resources:
`packages/log-runtime/src/application/resources/resource-catalog.ts` owns
asynchronous snapshots and reset guards, while
`packages/log-runtime/src/application/resources/resource-directories.ts` owns
resource search paths. Optional plugin-listing or command-discovery failures emit
a warning and leave local skill discovery available. Reload retries plugin
integration; local skill-loader failures still propagate for retry.

For protocol and execution details, use [Provider Requests](./providers.md) and
[Evaluation Kernels](./evaluation-kernels.md). [Durability & Recovery](./run-kernel.md)
focuses on retained conversation/file state and shutdown ownership.
