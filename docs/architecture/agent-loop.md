---
title: Agent Loop
description: The core cycle of the Logician agent — from input to output.
---

# Agent Loop

The agent loop is the core execution cycle that drives all agent behavior.

## Verification process lifetime

`guards/acceptance-contract.ts` resolves verification policy and preserves result
order. `guards/verification-process.ts` owns command execution in the configured
host working directory. On POSIX each command has a process group; abort,
deadline, and output overflow terminate that group, and the result waits for
output pipe closure. Capture is bounded to 1 MiB combined output. Deadline and
abort resources are released on closure, and leader exit cleans up remaining
group members. These receipts describe command execution; overall acceptance
still follows the configured verification and allowed-failure policy.

## Session composition

Applications use `AgentSession` from `@logician/log-core/session`. It owns the interactive lifecycle and invokes the lower-level functional harness for each prepared turn. The harness has no session state or reverse dependency. Applications can assemble reusable capability bundles with `defineHarnessModule()` instead of wrapping or subclassing the session:

```ts
import { AgentSession, defineHarnessModule } from "@logician/log-core/session";

const diagnostics = defineHarnessModule({
  name: "diagnostics",
  config: {
    tools: [diagnosticsTool],
    maxRetries: 2,
  },
  observers: [{ event: event => telemetry.record(event) }],
});

const session = new AgentSession({
  backend,
  config: { baseUrl, model },
  modules: [diagnostics],
});
```

Modules are inert: construction composes their configuration, tools, and observers before any run begins. Direct session configuration wins over module defaults. Tool and module names must be unique, so ambiguous installations fail immediately with `HarnessConfigurationError`.

Runtime configuration goes through `session.configure(patch)`. Tool patches rebuild the live registry and emit the same durable/session notifications as other tool changes. Observation uses one multi-listener seam:

```ts
const unsubscribe = session.observe({
  phaseChange: (phase, previous) => {},
  queueChange: queues => {},
  settled: nextTurnCount => {},
  event: event => {},
});
```

## Tool discovery and execution

The runtime registers every enabled execution target with the core registry.
Provider visibility is independent: `Tool.deferred` withholds its schema until
`search_tools` selects it, and MCP tools defer by default. Device-only built-ins
are also deferred. This keeps `xd://` aliases executable without putting every
schema into each provider request. Redirection resolves to the target before
permissions and hooks run, so a device cannot borrow the write tool's policy.

`search_tools` uses a session-local incremental lexical index over names,
server provenance, descriptions, and parameter names. It returns at most five
tools by default (explicit `limit` supports 1–20); repeat searches can rediscover
already loaded tools. The `xd://` catalog shares that index implementation and
offers bounded pages and capability search through `read xd://?q=<keywords>`.
Search results include schemas that fit the catalog budget; oversized schemas
remain available at their exact device URL. Discovery never executes a tool.

Stable provider-prefix snapshots compare the complete serialized prompt and
definitions, including nested schemas and provider flags. They own frozen copies,
so caller mutation cannot silently alter a previously reported prefix.

## Loop diagram

```mermaid
sequenceDiagram
    participant User
    participant TUI
    participant Agent
    participant Backend
    participant Tools

    User->>TUI: Submit instruction
    TUI->>Agent: Process input
    Agent->>Agent: Load skills & context
    Agent->>Agent: Build system prompt
    Agent->>Backend: Stream request
    Backend-->>Agent: Stream tokens
    Agent->>Agent: Parse response
    alt Tool calls found
        Agent->>Tools: Execute tools
        Tools-->>Agent: Results
        Agent->>Backend: Continue with results
        Backend-->>Agent: More tokens
        Agent->>Agent: Parse response
    end
    Agent->>TUI: Render output
    TUI-->>User: Display result
```

## Loop stages

| Stage | Description | Hook points |
|---|---|---|
| 1. Input | Receive user instruction | — |
| 2. Context | Load skills, tools, context files | `beforeAgentStart`, `transformContext` |
| 3. Prompt | Build system prompt with tools | `beforeProviderRequest`, `beforeProviderPayload` |
| 4. Request | Call LLM with streaming | — |
| 5. Parse | Extract tool calls from response | `afterProviderResponse` |
| 6. Execute | Run tool calls | `beforeToolCall`, `afterToolCall` |
| 7. Repeat | Feed results back to LLM | `prepareNextTurn`, `shouldStopAfterTurn` |
| 8. Output | Render final response | — |

## Tool execution ownership

`execution/tools/batch.ts` coordinates a batch through focused modules:

| Module | Responsibility |
| --- | --- |
| `preparation.ts` | Deterministic argument preparation, pre-tool hooks, permission checks, and output-limit rejection. |
| `permissions.ts` | Permission decisions and interactive approval handling. |
| `scheduler.ts` | Bounded parallel stages, sequential barriers, slot refill, and draining failures. |
| `execution.ts` | One prepared call, progress delivery, post-tool hooks, and final result events. |
| `types.ts` | Internal batch contracts; the existing batch entry point reexports its public option/result types. |

The complete preflight remains ordered before execution. Parallel stages default
to eight active calls, configurable with `maxParallelTools`; an explicit
sequential setting uses one slot. Free slots refill without waiting for other
calls in the stage. Sequential tools wait for the preceding stage and finish
before the next starts. Conversation results retain model-call order.

On a hook or host event-consumer failure, the batch stops admission, signals
active siblings, drains started work, then rejects with the first failure.
Ordinary tool errors remain tool results. User cancellation still produces an
ordered result for each call and does not launch queued tool bodies. Tools must
cooperate with their abort signal.

Provider callbacks and tool progress callbacks share `execution/events/delivery.ts`.
It invokes sinks immediately, observes asynchronous failures as they occur, and
drains pending deliveries before terminal processing. Tool completion cannot
overtake pending progress delivery; late progress callbacks are ignored. A host
sink that never settles can hold completion open, and independently asynchronous
sinks remain responsible for their own write ordering.

## Adaptive context planning

At each user-initiated turn, `AgentSession` asks the adaptive context controller
to build one request-scoped plan. The controller deduplicates context already in
the conversation, ranks contributions using declared priority, lexical relevance
to the current objective, learned source utility, and a bounded exploration
bonus, then packs individual messages under an injection budget. Automatically
activated skills, plugin hooks, extensions, and application context cross this
same seam as separately attributed sources. Queued next-turn user guidance is
control-plane input and remains outside the adaptive budget.

The controller records whether the resulting run passed acceptance checks (or,
when no acceptance report exists, completed successfully). That outcome updates
an in-memory utility estimate for the included sources, influencing later turns
without making context selection nondeterministic. The plan and its feedback are
request-scoped; injected messages never become durable conversation history.

The public module interface is intentionally small:

```ts
const plan = controller.buildContext(request);
controller.recordOutcome(plan.id, { success: true });
```

Persistence is not part of this interface. It should be introduced only when a
host needs a durable adapter in addition to the current in-memory behavior.

## Error handling

The backend classifies errors into categories:

| Category | Retryable | Action |
|---|---|---|
| `context_full` | No | Compact session |
| `rate_limit` | Yes | Backoff retry |
| `transient` | Yes | Backoff retry |
| `client` | No | Report to user |
| `poisoned_history` | No | Compaction |
| `unknown` | No | Report to user |

## Iteration limits

```json
{
  "maxIterations": 10,
  "maxTokens": 8192
}
```

The loop terminates when:
- The agent produces a final response (no tool calls)
- `maxIterations` is reached
- `maxTokens` is exceeded
- The user cancels


## Session-level compaction events

Core observers receive both start and completion records for session compaction.
Completed records with token counts also reach the configured application event
callback, including automatic compaction before the first turn snapshot exists.
The runtime adapter uses that canonical completion record instead of fabricating
a second manual-compaction record. Start-only records do not imply completed
compaction in the application stream.
