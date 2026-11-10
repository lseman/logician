# `@logician/log-core`

The foundational, product-independent agent engine.

It owns the provider loop, execution harness, interactive agent sessions, hooks,
policies, tool contracts, conversation state, durable session storage, and
compaction. It must not import Logician feature or product packages. Runtime
integrations belong in `@logician/log-runtime`. Context compaction is supplied
by the foundation package `@logician/log-compaction`; it does not depend on core.

The lifecycle roles are intentionally distinct:

- `AgentHarness` is the functional execution kernel: a prepared context and
  prompts go in; newly produced messages and events come out.
- `AgentSession` owns interactive coordination: configuration, history, queues,
  persistence, branches, continuation, hooks, and turn lifecycle.
- `AgentSession` calls `AgentHarness`; the harness never imports or retains a session.
- `SessionStore` persists the durable JSONL conversation tree.

Dependency direction:

```text
wire / log-natives / log-compaction <- log-core <- log-runtime <- log-tui
log-rag / log-eoh / log-autoresearch ------------^
```

Applications use `@logician/log-core/session`. Lower-level engines and tests may
use `@logician/log-core/harness` directly.

## Source layout

- `contracts/` defines shared vocabulary and client protocol types.
- `agent/` owns interactive sessions, conversation state, queues, and lifecycle.
- `execution/` runs turns, with separate phases, tool execution, context, and provider handling.
- `providers/` implements model backends and adapters.
- `persistence/` stores conversation trees and checkpoints.
- `hooks/`, `rules/`, and `policy/` hold interception, stream rules, and execution policy.

The explicit package exports, including `/harness` and `/session`, retain their
names while pointing to these implementation modules.

## Event journal

Hosts that need diagnostics, reconnection replay, or late subscribers can attach
the opt-in bounded journal to their existing event sink:

```ts
import { EventJournal, runAgentLoop } from "@logician/log-core";
import type { AgentEvent } from "@logician/log-core";

const events = new EventJournal<AgentEvent>({ capacity: 2_000 });

await runAgentLoop(context, prompts, {
  ...config,
  onEvent: event => events.append(event),
});

// Resume a client strictly after its last acknowledged journal cursor.
const missed = events.snapshot({ afterId: lastSeenId });
```

Journal cursors are monotonic even after `clear()`. A capacity of zero disables
retention while preserving live subscriptions. Subscriber failures are isolated
and can be reported through `onSubscriberError`.

## Cancellation and recovery

`CancellationScope` centralizes parent cancellation, typed deadline reasons,
and deterministic LIFO cleanup. The harness turn controller and tool registry
use this module instead of managing independent abort listeners and timers.

Session JSONL is authoritative. Metadata is written through an fsynced temporary
file and atomic rename after the journal append itself reaches stable storage,
then reconciled from the journal on startup. Missing or invalid metadata is
rebuilt during registry scans. A truncated final JSONL record is removed safely;
corruption before the tail raises the typed `SessionCorruptionError` rather than
silently discarding history.
