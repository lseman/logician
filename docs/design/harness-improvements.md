# Harness improvements

## Propagate tool-driven question cancellation

The `ask` tool previously dropped its execution signal when entering the
question gateway. A tool timeout could leave an orphaned popup/resolver, and
a direct tool caller could remain blocked on a legacy question handler forever.
Question callback contracts now accept an optional signal throughout the core
config, registry, tool context, and runtime adapter. The ask feature forwards
that signal using the shared cancellation scope and checks abort before returning
an answer. Existing one-argument handlers remain supported.

Regressions cover an uncooperative handler and its late answer, actual
ask-to-gateway withdrawal, pre-cancelled calls that publish no question, and
a real registry tool deadline that returns an error while withdrawing the popup.

Validation: final `bun run ci` passed (1,874 Bun tests plus 71 EoH tests,
zero failures), including type/lint/format/dependency/documented-source checks.
`git diff --check` passed. The modernization goal remains active.

## Carry cancellation through permission approvals

Core permission callbacks now receive an optional abort signal. The approval
wait uses the shared cancellation scope, so a legacy callback that never answers
cannot hold a cancelled tool batch open. Cancellation bypasses policy-denial
accounting and cannot install a late `always` session grant. Runtime callbacks
and the Claude Code compatibility adapter forward the signal to the gateway.

The gateway releases permission resolvers/listeners on abort, answer, shutdown
cleanup, or publication failure. It publishes an ID-specific withdrawal event
for cancelled approvals, and the TUI closes only that matching overlay. Ordinary
user answers retain their existing UI flow. Overlapping call IDs fail closed
instead of overwriting an active resolver. Regression coverage checks the real
core tool batch with an uncooperative callback, live gateway cleanup, late grants,
headless compatibility, and stale-ID TUI cancellation.

Validation: final `bun run ci` passed (1,870 Bun tests plus 71 EoH tests,
zero failures), including type/lint/format/dependency/documented-source gates.
`git diff --check` passed. A fresh health request to `127.0.0.1:8080` still
could not connect; live-model quality remains unverified and the goal is active.

## Dismiss withdrawn runtime questions in the TUI

The configuration cancellation path released its runtime resolver but left the
terminal question popup visible. Added a typed `question_cancelled` runtime event
when a pending question is dismissed or withdrawn, including shutdown cleanup.
The TUI closes only the matching runtime question and removes its specific
overlay; stale cancellation cannot dismiss a newer question or a local preview.
The turn reducer tracks the pending question ID and leaves terminal phases intact.
Normal answers do not emit cancellation. Pre-aborted requests still emit nothing.

Focused regressions exercise real gateway cancellation, exactly-once emission,
late answers, the TUI event handler, stale-ID/terminal-state behavior, and
synchronous abort during publication. Settlement is idempotent, so that reentrant
abort path publishes withdrawal only once.

Validation: `bun run ci` passed (1,865 Bun tests plus 71 EoH tests, zero
failures), including type, lint, format, dependency and documented-source checks.
`git diff --check` passed. The broader modernization goal remains active.

## Reconcile cfg reads with the live session

The runtime now supplies its current live settings to the cfg handler. Only
keys already permitted for live writes can override the resolved file/env view.
This fixes stale reads and approval previous-values after UI or `/auto` changes,
including a UI change following an earlier cfg write. Returning a live value to
its resolved baseline restores the underlying source label. Save shadow warnings
continue using independent file/environment provenance. Standalone hosts without
a live-value provider retain their existing override behavior.

A regression covers external changes before and after cfg writes, approval
previous-values, and baseline source restoration. This closes the read-view gap
noted in the preceding configuration transaction audit. Validation: `bun run ci`
passed (1,861 Bun tests plus 71 EoH tests, zero failures), including type, lint,
format, dependency, and documented-source checks; `git diff --check` passed.

## Serialized cancellable configuration writes

The live configuration audit found that queued writes captured their previous
value before earlier approvals committed. Approval cancellation could also leave
a late answer able to install a session grant or apply a stale change. Saved
values lost underlying project/environment precedence warnings after a prior
cfg session override.

Cfg writes now serialize their state snapshot, approval, and synchronous commit
as one flow. Each write and approval uses the shared cancellation scope: queued
cancellation returns promptly, active cancellation unblocks later writes even
if a legacy host never answers, and abort is rechecked before commit or grant
installation. The runtime approval adapter passes cancellation to the question
gateway, which removes its resolver/listener and rejects late UI answers.
Save warnings consult underlying provenance independently of cfg session values.
Extracted the adapter into `application/services/runtime-cfg.ts`; the runtime
facade now has 1,390 lines and keeps only the dependency binding.

Six new controls cover committed-value approval snapshots, active and queued
cancellation, late session answers, precedence after a session override, and
question cancellation/answer cleanup through the real adapter. All 22 focused
configuration/interaction tests pass. This serializes cfg transactions; it does
not provide rollback after persistence succeeds or reconcile every direct TUI
setting mutation into the cfg read view. That broader view audit remains open.

Full `bun run ci` passed: 1,860 Bun tests and 71 EoH checks (1,931 total),
plus the documented-source-path gate. `git diff --check` passed.

## Runtime-owned rule lifecycle and protocol

Extracted rule defaults, discovery, protocol projection, judge lifetime, and hook
composition into `application/services/runtime-rules.ts`, reducing the runtime
facade, which now contains 1,442 lines. The old facade synchronized every runtime into
one global `rule://` store; construction/discovery of another runtime could
replace the first one's content and completions. Runtime handlers now resolve
their own stores. Standalone handlers retain the explicit legacy store adapter.

Main-turn startup and initialization wait for trusted rule discovery. Close
suppresses late publication, aborts pending judge requests, rejects late judge
entry, and invalidates old coordinator verdicts. Runtime event/hook matching
remains the single matching owner; the session's optional core matcher is
explicitly disabled, avoiding double-feeding the same manager. The old session
dependency had instead captured an uninitialized manager. Canonical rule reads
also now use the opaque target: `rule://name` and `rule://list` previously looked
up `/` because the handler preferred a browser-style pathname.

Three new tests cover trust/late-discovery closure, judge interruption without
late warnings or new requests, and actual isolated runtime instances using
same-named project rules. The runtime test uses a separate subprocess with an
isolated home and MCP/hooks disabled; it checks content, listing, and completion
after both runtime initializations. Existing coordinator tests also pass. This
establishes rule-state ownership and lifecycle, not global isolation of every
resource scheme.

Final full `bun run ci` passed: 1,854 Bun tests and 71 EoH checks (1,925 total),
plus the documented-source-path gate. `git diff --check` passed.
Public `eval:smoke` matched all nine expected outcomes; report:
`/tmp/logician-harness-smoke-LZFGZS/smoke-report.json`.

## Delegated requirements and host verification receipts

Fixed the open acceptance wiring gap after the verifier lifecycle pass. The
runner previously discarded configured verification commands, never populated
its ledger, and retried text-only criteria as though a checker had failed.
Extracted `features/delegation/acceptance.ts` to own written requirements,
host-configured check snapshots, bounded attempts, repair evidence, and receipts.
Expected output and criteria now reach the model in the task prompt. Without
command checks they require one attempt, report zero validation attempts, and
return `not-required` rather than a fabricated passing grade.

Trusted commands supplied by the embedding caller through
`config.acceptance.verify` run once after an attempt through the public core
verifier, independently of the child profile's built-in policies. Actual command
results and final status populate the ledger. Failed checks supply evidence and
the original task to bounded retries; tool accounting and iteration/deadline
budgets remain shared across attempts. Passing checks no longer promote an
exhausted child run to completion. Cancellation, blocking, or input-required
outcomes retain precedence. Spawned children do not automatically inherit their
parent task's verifiers, and model-supplied criteria cannot create commands.

All 57 focused delegation tests pass. Six new controls verify text delivery
without fake retries, false-completion rejection under both profiles, actual
file repair and a passing final receipt, iteration-limit precedence, and
whole-task cancellation during a real host verification command. The deadline
case confirms the checker PID is gone before return. Text requirements remain
ungraded unless the caller supplies adequate independent checks; a passing
command receipt proves only what those commands cover.

Full `bun run ci` passed: 1,851 Bun tests and 71 EoH checks (1,922 total),
plus the documented-source-path gate. Public `eval:smoke` matched all nine
expected outcomes; report: `/tmp/logician-harness-smoke-jdyKKR/smoke-report.json`.
`git diff --check` passed.

## Verification process lifetime before acceptance receipt wiring

The delegated receipt audit confirmed that its configured verification commands
are overwritten and its ledger remains unset; those wiring issues remain open.
Tracing the shared verifier found a prerequisite lifecycle problem: an outer
timer returned a result before process cleanup, and cancellation was only checked
before `execFile`, not observed while the command ran.

Extracted execution into `log-core/guards/verification-process.ts`. Each check
owns a detached POSIX process group, deadline, abort listener, and bounded
combined output capture. Abort, deadline, or a 1 MiB output overflow terminates
the group and waits for pipe closure before returning a failed receipt. Normal
leader exit cleans remaining group members too. The public verification API and
result type re-export remain in `acceptance-contract.ts`; result order and
ordinary `allowFailure` behavior are retained. Cancellation and resource failures
are recorded as failures even when ordinary nonzero exits are allowed; the
caller's overall acceptance policy remains responsible for allowed-failure rules.

Eighty focused guard tests pass. New public-API tests verify UTF-8 success output,
ordinary failure/allowed failure, pre-abort without execution, output overflow,
and real Linux abort/timeout process trees. A watchdog ensures a broken abort
path cannot leave the test's child running indefinitely. Receipts are checked
after leader reaping and descendant termination (zombie/reaped is not executing),
and abort listeners are gone. Process-tree assertions were run on Linux.

Full `bun run ci` passed: 1,845 Bun tests and 71 EoH checks (1,916 total),
plus the documented-source-path gate. `git diff --check` passed.

## Delegated tool accounting without optional-budget gaps

The result audit found that no-budget runs skipped the only wrapper that counted
tool executions, so they always reported zero calls. Counts also used a normal
object as mutable storage, making prototype-like tool names unsafe counters.
Extracted `features/delegation/tool-budget.ts`: a run-owned accounting module
always wraps tools, records implementation entry before awaiting it, and enforces
whole-task/per-tool limits before allowing that entry. Counts use maps and return
snapshot records. Limits are validated as positive safe integers and copied at
construction. One instance spans the existing contract-attempt loop.

Regressions compare reported counts with independent side-effect counters for
successful and throwing tools without any budget, including a tool named
`constructor`. A per-tool-budget case denies the second limited call, still
executes an unrelated fallback, reports exactly two executions, and retains a
failed overall outcome after the violation. Cached results and budget-denied
calls are not reported as new implementation entries. All 51 focused delegation
tests pass. Textual acceptance criteria and independent task grading remain
separate from these execution metrics.

Full `bun run ci` passed: 1,840 Bun tests and 71 EoH checks (1,911 total),
plus the documented-source-path gate. `git diff --check` passed.

## Delegated execution settings and shared session harness

The Auto/settings audit found that delegated construction omitted the parent's
execution profile, guards, parallel-tool cap, inference mode, and retry delay,
while unconditionally forcing continuation on. Its low-level functional-loop
entry also bypassed session-composed built-in hooks, so simply setting a
continuation flag did not provide the interactive harness behavior.

Extracted explicit inheritance into `features/delegation/configuration.ts`.
Child identity, prompt, scoped tools, and event projection remain independent;
execution and permission/hook settings are inherited. Delegated execution now
uses the public `AgentSession` harness, retaining task-level tool budgets,
contract-attempt wiring, deadlines, and iteration accounting. A single session
retains history across contract attempts. This removes a parallel harness
assembly path instead of duplicating its policies.

Behavior tests show an Auto child makes two provider calls after a length stop
when continuation is enabled, while explicit continuation-off and Minimal each
make one. Actual parallel tool calls reach exactly the inherited caps of one
and two. Existing delegated budget, permission, cancellation, process ownership,
and peer tests also pass: 49 focused delegation tests. Session config validation
exposed an invalid zero turn-timeout in the peer-test fixture; it now omits the
timeout to select the supported default instead of bypassing validation.
Truncated Minimal results are not treated as task-quality evidence.

Full `bun run ci` passed: 1,838 Bun tests and 71 EoH checks (1,909 total),
plus the documented-source-path gate. `git diff --check` passed. The local model
endpoint at `127.0.0.1:8080` was rechecked and still refused connections; no new
live-model quality or latency results are claimed. The audit also found that
delegation's textual success criteria do not establish independent grading;
contract verification strength remains a separate follow-up.

## Hub contract and dispatcher separation

Extracted `features/hub/hub-contract.ts` from the 559-line dispatcher. One
capability-aware factory now owns advertised operations, parameter filtering,
prompt text, and runtime capability denial. `hub-tool.ts` is 349 lines and
consumes the resulting definition and denial rule before dispatching to process
or peer adapters. This keeps capability policy alongside its advertised shape
instead of reconstructing it across prompt/schema/execution sections.

The audit also found process-only tools still publishing peer fields and peer
guidance. They now omit peer parameters and guidance, and direct peer requests
produce `isError` results. Peer-only and combined configurations retain their
existing execution controls. All 78 focused hub/delegation tests pass, including
process-only/peer-only schema and direct-execution controls plus actual delegated
launch-denial and process-isolation regressions. No model-quality improvement is
inferred from a smaller dispatcher.

Full `bun run ci` passed: 1,833 Bun tests and 71 EoH checks (1,904 total),
plus the documented-source-path gate. Final capability tests, formatting, and
`git diff --check` passed after the guidance wording adjustment. The updated
architecture guide resolves 39 source references across 27 current pages.

## Recipient-aware peer waits and cancellation

The peer-wait audit found that tool waits ignored `ToolContext.signal` and read
the requested peers' inboxes instead of waiting for replies addressed to the
caller. Timeout/reset paths also left resolvers attached to agent entries.
Replaced per-entry resolver arrays with bus-owned waiters that share one
settlement cleanup path. The tool supplies its recipient ID and signal; sender
handles filter only that recipient's inbox. Other inboxes and unrelated senders
are excluded. Waits observe without draining messages, preserving explicit
`inbox` consumption. The host bus retains its legacy inbox-selection mode when
no recipient is supplied.

Abort rejects with its original reason; tool cancellation becomes an `isError`
result. Success, timeout, abort, reset, unregister, and completion release abort
listeners, timer deadlines, and waiter registration. New tests verify routing,
unrelated-message exclusion, six settlement paths, and later message delivery
after cancellation. A standalone subprocess settles multiple waits with
60-second deadlines and exits naturally, proving those timers do not keep it
alive. All nine new focused tests pass.

Full `bun run ci` passed: 1,832 Bun tests and 71 EoH checks (1,903 total),
plus the documented-source-path gate. `git diff --check` passed.

## Peer coordination without process privilege expansion

The delegated tool audit found that supplying a message bus injected a complete
process-control hub after the read-only/explicit tool filter had run. An explorer
could therefore acquire process launch and stdin/signal operations through peer
coordination even though its inherited process hub was excluded.

Hub construction now accepts a peer bus independently of a process manager.
Peer-only instances advertise just send/wait/jobs/inbox, omit process-target
and launch fields, and enforce the capability distinction when executed directly.
Delegated runs construct a process manager only when the filtered tool set
actually grants a process hub. Shared messaging remains available to explorers
and other children with restricted tool lists, without adding process access.

New controls invoke every process operation/target against the peer-only hub and
verify `isError`, while a peer message still arrives. A delegated explorer test
supplies a parent process hub and shared bus, attempts a launch that would write
a marker before signalling readiness, and then sends a peer message. No marker
is created and the message arrives. These are actual functional-loop and tool
checks; the schema restriction alone is not treated as enforcement.

All 68 focused delegation/hub tests pass. Full `bun run ci` passed: 1,823 Bun
tests and 71 EoH checks (1,894 total), plus the documented-source-path gate.
`git diff --check` passed.

## Delegated-run process ownership

Delegated construction replaced inherited process hubs with the process-global
manager, so sibling agents could replace same-named processes despite runtime
isolation. Each delegated run now owns a process manager with its own log
directory and a `DetachedProcessScope`. Peer coordination continues to use the
shared message bus, independently of named-process ownership. The scope also
owns inherited bash and persistent-terminal execution. Cleanup runs in a nested
`finally` before completion/error events, result storage, and tool return, so
cleanup failures go through the existing delegated failure path. Explicitly
detached hub launches retain their opt-out semantics.

Real-process regressions run two delegated siblings concurrently through the
functional agent loop. Each launches `server`, waits at a barrier until both
starts finish, and reads its own marker. Both PIDs are gone before return.
A second run interrupts after startup and verifies its error result is returned
only after the child PID is gone. The existing 32 delegation tests and both new
process tests pass. This establishes delegated process ownership, not isolation
of all task, plugin, or resource registries.

Full `bun run ci` passed: 1,821 Bun tests and 71 EoH checks (1,892 total),
including both new process regressions, plus the documented-source-path gate.
The final runtime typecheck and `git diff --check` passed. Updated the delegation
guide to name unified `hub` operations and distinguish private process ownership
from a supplied/shared peer bus.

## Runtime-owned named-process registries

Default tools previously captured the process-global `defaultHub`, so two
runtime instances using the same process name could replace or control each
other's processes and write to the same log/state files. Added an optional hub
manager dependency to the default-tool factory. Each default `ToolRouter`
constructs its own manager with an isolated temporary log directory and owns
its shutdown. Custom tool sets do not construct an unused manager. Standalone
factory callers retain the shared default unless they supply a manager.

Manager close is idempotent, closes launch admission before asynchronous cleanup,
drains non-detached processes, and preserves explicitly detached launches. Router
shutdown attempts MCP and hub cleanup independently and reports their errors.
Runtime shutdown also covers tools invoked through its public registry outside
a model turn, where asynchronous process-scope ownership alone does not apply.

The public-runtime regression starts same-named processes in two actual
`AgentRuntime` instances, verifies distinct output, stops one, and obtains a
fresh response from the other before stopping it. Manager coverage verifies
shared close promises, detached-child survival, and late-launch rejection.
All 33 focused hub/runtime tests pass. Delegated-agent construction still uses
its legacy shared manager; this pass establishes ownership for default tools
of separate runtime instances, not every delegation or plugin registry.

Full `bun run ci` passed: 1,819 Bun tests and 71 EoH checks (1,890 total),
plus the documented-source-path gate. `git diff --check` passed.

## Truthful named-process launch contract

The capability audit found advertised PTY allocation, automatic restart
policies, and persistent restoration with no corresponding implementation.
Those requests previously started ordinary pipe-based processes while silently
ignoring the requested behavior. Process names also reached log/state paths
without the advertised name limit or path validation.

Extracted launch types and validation into `features/hub/process-spec.ts`,
retaining the manager's public type re-export. Validation runs before stopping
an existing same-name process or opening log/state files. It checks safe names,
executable/argument/environment/cwd values, readiness regex/port/deadline values,
and boolean options. Unsupported PTY, persistence, and automatic restart requests
are explicit errors; the tool schema now advertises the actual supported values.
Manual restart remains available. A failed startup state also produces an
`isError` result instead of a success-shaped message.

All 31 focused hub tests pass. Nineteen invalid-spec controls prove no files or
process entries are created, an unsupported replacement leaves the original
process running with the same PID, and failed launch results carry `isError`.
This corrects false capability claims; it does not implement PTYs, persistent
restoration, or automatic restarts.

Full `bun run ci` passed: 1,817 Bun tests and 71 EoH checks (1,888 total),
plus the documented-source-path gate. `git diff --check` passed.

## Named-process stop and descendant cleanup

The stop audit found that only the immediate child received TERM/KILL, and stop
returned on its exit before inherited output pipes closed. A TERM-resistant
descendant could survive and continue holding those pipes. Added shared
process-group signalling to the process utilities; named-process signals now
target the POSIX group, with direct-child fallback. Stop sends TERM, keeps its
five-second force deadline until pipe closure, and kills surviving group
members on leader exit. It waits for close before returning, preserving output
emitted during graceful leader cleanup. Explicit manager cleanup also uses
process-tree termination.

All 28 focused hub tests pass. Real Linux process-tree tests launch a separate
shell descendant that ignores TERM and verify it is no longer executing after
stop or explicit cleanup (zombie/reaped processes are not treated as executing).
A separate child handles TERM, emits a cleanup marker, and exits normally;
stop retains that marker and its zero exit code. Process-tree assertions were
run on Linux, not Windows, and apply to the owned process group.

Full `bun run ci` passed: 1,814 Bun tests and 71 EoH checks (1,885 total),
plus the documented-source-path gate. `git diff --check` passed.

## Cancellation through named-process tools

Found that the hub tool discarded `ToolContext.signal`, leaving process
readiness and observation waits active after a tool interruption. The tool now
passes the signal to startup and process waits. Readiness removes its abort
listener alongside its socket, timers, and output listeners. Startup checks
pre-abort before spawn and after any replacement stop, and interruption during
readiness terminates the process group and awaits child closure before rejecting.
Cleanup also checks whether the close event already occurred, covering Bun's
spawn-error ordering. Observation waits report cancellation without terminating
the named process and release their timers/listeners. Startup exceptions and
unsuccessful process waits use `isError` results instead of success-shaped
cancellation strings.

POSIX children get their own process group. Non-detached launches register
with the active runtime process scope and unregister on close; explicitly
detached launches remain outside runtime cleanup. This extends tracked
ownership to named-process launches, not isolation of the global hub registry.

All 25 focused hub tests pass. New real-process regressions prove that a
pre-aborted startup does not spawn, an interrupted readiness wait rejects after
its child is gone, and tool-level cancellation settles an observation wait
without killing the existing named process. Peer-message waits and other
hub capabilities are outside this pass.

Full `bun run ci` passed: 1,811 Bun tests and 71 EoH checks (1,882 total),
plus the documented-source-path gate. `git diff --check` passed.

## Current guidance and source-reference audit

Rechecked primary guidance on 2026-11-09. Anthropic's
[stable-interface design](https://www.anthropic.com/research/managed-agents)
(2026-04-08) separates session history, harness execution, and action environments,
and cautions that model-specific harness workarounds can become obsolete.
Google's [behavioral evaluation guidance](https://developers.googleblog.com/en/the-anatomy-of-harness-engineering-how-to-evaluate-iterate-and-guard-ai-coding-agents/)
(2026-09-09) recommends observable intermediate behavior checks alongside larger
end-to-end evaluations. These support continuing the existing modularity and
behavioral-test work; they do not establish benchmark parity for Logician.

Audited current architecture, guide, and reference pages against source files.
Corrected two source references introduced in the shutdown documentation that
omitted `src/`. Added `bun run docs:check-source-paths` to CI: 36 literal inline
TypeScript references in 27 pages resolve against 778 workspace source files.
Temporary fixture controls verified missing-source rejection, valid-reference
acceptance, and empty-audit rejection. This check accepts path suffixes and
basenames; it does not validate document semantics, Markdown links, external
URLs, or historical design notes. The full documentation audit remains broader
than this gate.

Full `bun run ci` passed, including the new gate, 1,808 Bun tests, and 71 EoH
checks (1,879 total tests/checks). `git diff --check` passed.

## Bounded named-process output and durable cursors

Extracted `features/hub/process-log.ts` after finding that the old 10,000-line
array allowed an arbitrarily large newline-free line and reused array offsets
as cursors after dropping old lines. The recent preview now has both line and
text limits, absolute line positions, incremental per-stream UTF-8 decoding,
explicit truncation metadata, and partial-line semantics. Oversized lines keep
their tail without splitting surrogate pairs. The tool reports truncation and
the disk log path, or a capture error. Disk-write backpressure pauses both child
output streams and resumes them on drain; capture failures resume streams and
remain visible rather than raising an unhandled stream error.

Focused tests cover cursor advancement after eviction, partial updates, every
UTF-8 split in a multibyte sample, independent stdout/stderr decoder state, and
oversized lines with/without trailing newlines. A real child emits 12,050 lines
plus a two-million-character line; the preview remains within the text limit,
retains its final marker, and its disk log contains all 2,060,254 expected bytes.
All 22 focused hub tests pass. This bounds recent text and applies disk
backpressure; it does not establish a universal memory ceiling for the runtime.

Full `bun run ci` passed: 1,808 Bun tests and 71 EoH checks (1,879 total).
`git diff --check` passed.

## Named-process lifecycle and readiness

The tool-settings audit confirmed supplied tools remain in the router, then
found missing lifecycle handling in the named-process manager: natural exits
never updated state, spawn failures had no error handler, successful readiness
kept its timeout/listeners, and process waits leaked polling intervals. Pattern
waits also succeeded immediately for any running process without checking the
requested marker.

Extracted readiness into `features/hub/process-readiness.ts`. It tracks log
markers across chunks using UTF-8 decoders and bounded per-stream tails, retries
TCP connection refusal until the deadline, fails on process close/error, and
cleans its listeners, retry timer, deadline, and socket. The manager records
natural exit codes/signals, closes log streams, handles spawn errors, replaces
already-ready named processes, and cleans wait/stop timers and listeners.
Pattern waits now require the actual marker.

Seventeen focused tests pass, including real child processes for natural exit,
spawn failure, fragmented readiness, delayed TCP listen, and a negative pattern
wait followed by a successful marker observation. This does not establish
automatic restart-policy behavior, process-tree cleanup for all hub modes, or
global hub-registry isolation.

Full `bun run ci` passed: 1,803 Bun tests and 71 EoH checks (1,874 total).
`git diff --check` passed.

## Live RTK settings propagation

The settings audit found that `rtkProxyEnabled` changed the runtime's stored
value and settings display but was omitted from the flags propagated to an
existing core session. It now configures the live session through the same path
as the other execution settings, taking effect in the next turn snapshot.

The regression uses a real `AgentSession`, a temporary RTK rewrite executable,
and a capture-only bash tool. Three submitted turns verify the actual command
arguments before enabling, after enabling, and after disabling the setting:
`git status`, `rtk git status`, `git status`. All four focused runtime
configuration tests pass.

Full `bun run ci` passed (1,797 Bun tests and 71 EoH checks, 1,868 total),
and `git diff --check` passed. A fresh health request to the configured
`127.0.0.1:8080` endpoint still failed to connect, so this pass adds no live-model
quality or latency results.

## Detached process ownership across runtimes

Found that every `AgentRuntime.stop()` called process-wide child cleanup, so
stopping an idle runtime could kill a second runtime's direct command. Persistent
bash calls also reused one global pool by terminal name. Extracted process-tree
killing and child registration into `utilities/process-scope.ts`; runtime work
now establishes an asynchronous owner, and shutdown closes only that owner's
registered children. Late child registrations inherited from a closed scope are
terminated. Persistent bash pools are scoped with a weak map while standalone
tool use retains the default pool. Explicit process-wide host cleanup remains
available through the existing public shell exports.

Regression coverage verifies two actual runtime instances across shutdown,
persistent shell environment separation and survival after the other scope
closes, and a delayed child registration after scope closure. The eight focused
process-command and process-scope tests pass. This covers registered shell
children; it does not establish isolation of every global plugin or task registry.

Validation: full `bun run ci` passed (1,796 Bun tests plus 71 EoH checks,
1,867 total). Public `eval:smoke` matched all nine expected outcomes; report:
`/tmp/logician-harness-smoke-CGFUo4/smoke-report.json`. `git diff --check` passed.

## Shutdown cleanup ownership

The runtime previously supplied one resource-cleanup callback to the lifecycle.
Although the lifecycle continued after callback failures, an exception inside
that callback skipped its remaining resources. Kernel shutdown also returned a
promise that the callback discarded. Cleanup is now an ordered list of
operations owned by `RuntimeLifecycle`; it awaits each operation, continues
after failures, resets turn state, and reports the collected errors through the
shared shutdown promise.

A regression injects synchronous and asynchronous resource failures, holds an
in-flight cleanup open, and verifies ordering, later cleanup, reset, and error
identity. All seven focused lifecycle tests pass.

Full `bun run ci` passed: 1,793 Bun tests and 71 EoH checks (1,864 total).
`git diff --check` also passed.

## Repeatable HTTP soak

Added `bun run bench:harness-soak -- 120 250` to exercise the public runtime
against an isolated scripted HTTP provider. Each turn must execute its tool once,
finish successfully, return to idle, and leave the expected independent journal
entry. The report records resources and request size without imposing noisy
machine-specific performance thresholds.

The 120-turn run completed in 61,343 ms with 240 HTTP requests and all 120 steps
verified. File descriptors stayed at 17 across samples and fell to 14 after
shutdown. Event-loop lag was 0.46 ms at p95 and 20.39 ms maximum. Heap samples
rose from 5.5 to 22.9 MiB; maximum serialized request size was 73,045 characters.
There were zero compaction events. This supplies bounded scripted runtime
evidence, not live-model latency, long-term memory stability, or sustained goal
recovery evidence. The report was written to
`/tmp/logician-harness-soak-hLvXyw/soak-report.json`.

Validation: full `bun run ci` passed (1,792 Bun tests and 71 EoH checks,
1,863 total); `git diff --check` passed.

## Current completion audit

The full modernization goal remains active. The evidence below covers implemented
behavior; it does not establish live-model quality or universal performance.

| Requested outcome | Current evidence | Remaining verification |
| --- | --- | --- |
| Better organization and modularity | Package ownership checks, extracted execution/runtime/terminal modules, single-source prompts; full CI | Remaining large-module and documentation-reference audit |
| Stronger harness | Real CLI scripted tasks and negative controls; provider, lifecycle, cancellation, output, persistence, HTTP goal-recovery regressions, and a 120-turn HTTP soak | Longer-duration/recovery stress and live task outcomes |
| More responsive agent | Measured render/Git/tool-discovery work in this log; asynchronous sandbox and tmux probes | End-to-end latency under representative live workloads |
| Better sandbox option | Session-owned policy, fail-closed isolation, real Bubblewrap filesystem/environment/timeout/capture tests | Continue reviewing policy documentation against actual capability exposure |
| Better Auto option | Runtime profile/status/settings checks and real CLI truncated-response controls | Live continuation calibration and remaining settings-application audit |
| `/goal` support | Immediate work, evaluation, bounded attempts, cancellation, disk checkpoints, storage-failure/recovery tests | Live evaluator calibration and sustained-duration recovery |
| Up-to-date design | Checked-out pi/oh-my-pi comparison and linked primary protocol/harness sources | No claim of state-of-the-art benchmark parity without task-level evidence |

The configured local endpoint was rechecked during the hyperlink pass:
`127.0.0.1:8080`, model `default-model`; the health request could not connect.
This prevents new live-model results, but independent audits and offline runtime
evaluations remain available. It is not a global blocker.


This comparison uses the checked-out sources in `repos/pi` and
`repos/oh-my-pi`, rather than assuming their current upstream behavior.
Reference revisions: pi `ea1cfcc4c`, oh-my-pi `21f1188cf8`.

## Ownership and structure

| Concern | pi | oh-my-pi | Logician |
| --- | --- | --- | --- |
| Execution | `packages/agent/src/agent-loop.ts` runs against a local context | Same entry point, with additional replay, streaming, and tool machinery | `log-core/src/execution/agent-loop.ts` coordinates turn phases |
| Interactive coordination | `packages/agent/src/agent.ts` owns state and queues | `packages/agent/src/agent.ts` adds pause and live steering | `log-core/src/agent/agent-session.ts` owns history, queues, persistence, and branches |
| Provider seam | Injected stream function, transcript normalized at request boundary | Prepared provider calls and request-scoped synchronization | Injected backend, `provider-turn.ts`, and request-scoped `transformContext` |
| Product integration | Coding-agent package above the agent package | Coding-agent package above the agent package | `log-runtime` composes tools and features; `log-tui` presents them |

The existing execution/session/application split is useful. Copying either
reference's directory tree would obscure that split without changing behavior.
The improvements should make ownership and lifecycle contracts enforceable.

## Priorities

1. **Run-local snapshots.** Both reference entry points construct local context
   objects. Logician must own its mutable run context and configuration too.
   Host snapshots must remain reusable; start-hook prompt changes must reach
   the first provider request, including an intentionally empty prompt. Partial
   configuration refreshes must retain omitted prompt and tool fields.
   Implemented in `agent-harness.ts` and `turn-phases.ts`, covered through the
   public loop entry point in `run-snapshots.test.ts`.
2. **Explicit turn preparation.** pi exposes preparation and completion hooks;
   oh-my-pi separates request preparation and context synchronization. Audit
   Logician's refresh, compaction, transform, and steering order together.
   Turn preparation now lives in `turn-preparation.ts`, with tool-registry
   construction in `tool-registry.ts`; policy decisions remain in the phase
   coordinator. A public-loop regression test verifies steering arriving while
   preparation awaits is delivered with the refreshed configuration. Existing
   tests continue to cover request-only injections, compaction recovery, and
   deterministic tool-result ordering.
3. **Enforced package ownership.** Strengthen architecture checks against
   actual production imports and package manifests. Core's existing compaction
   dependency is now declared explicitly and the package documentation reflects
   the standalone foundation package. The core architecture check scans runtime
   imports, including dynamic imports, and allows only declared foundation
   dependencies (`wire`, `log-natives`, and `log-compaction`).
4. **Lifecycle and embedding contract.** Audit cancellation, thrown hooks,
   provider failures, and asynchronous event consumers through the public
   harness/session interfaces. Every exit needs an unambiguous outcome and
   deterministic cleanup, with tests at those interfaces.
   Fixed turn-controller settlement so throwing callbacks release waiters and
   callbacks that start a new turn cannot erase its waiter or abort scope.
   `EventDelivery` (originally provider-specific) now handles asynchronous sink failures immediately,
   retains only outstanding deliveries, and drains on provider success, failure,
   or cancellation. A sink failure rejects the run after outstanding delivery
   settles; it does not trigger inference retries. Hook exceptions also reject
   the caller, and a session test proves a failed start hook leaves the session
   available for another prompt. Following oh-my-pi's cancellation gate, an
   already-cancelled run skips start hooks and leaves steering queued.

## Validation

The verification command is `bun run ci`: workspace typechecking, lint,
warning ratchet, formatting, dependency/cycle analysis, and the full test suite.
Initial harness result: exit code 0, with 1,575 Bun tests and 71 EoH tests passing.
The latest modernization validation is recorded at the end of this document.
A separate tar.gz write/read round trip verifies that the runtime's newly
explicit archive dependency loads and works.

The architecture audit also repaired workspace discovery to follow root
workspace patterns, verified wildcard export targets, removed the
compaction-method metadata/resolver import cycle without changing public
exports, removed unused compaction dependencies, and repaired the GSD bridge's
obsolete extension import. Warning regressions were corrected without raising
the warning baseline.

The snapshot is shallow by design: backend instances, tools, hooks, controllers,
and explicitly supplied durable budget state retain their identity. It protects
top-level replacements, not arbitrary mutation of host-owned nested objects by
extensions.

## Embedding contract

`runAgentLoop` borrows backends, tools, hooks, controllers, and durable budget
state. It owns top-level configuration replacements and its canonical message
array. Hook and event-consumer exceptions reject the returned promise; callers
must observe it. Provider failures and cancellation retain their structured
terminal events when event delivery succeeds. Streaming sink calls are invoked
in callback order, and terminal processing waits for all outstanding calls;
independent asynchronous sinks remain responsible for their own write ordering.
A delivery promise that never settles continues to hold completion open.

The phase sequence remains explicit: budget gate, turn start, request-scoped
context transformation and provider call, assistant processing, tool batch,
policy/context maintenance, turn end, refreshed wiring and canonical-context
preparation, then steering selection. Follow-ups and stop/acceptance policies
remain controlled by the outer loop. No speculative replay or new public
lifecycle hooks were added without a concrete host requirement.

## Responsiveness follow-up

The reorganized TUI still synchronously invoked Git for its initial footer,
startup banner, status command, and tool-completion refreshes. Git status plus
numstat can block the input loop even when frame scheduling is efficient.
The checked-out pi `core/footer-data-provider.ts` uses asynchronous branch reads,
one refresh in flight, a pending refresh flag, and disposal guards. Logician now
uses that ownership pattern for its full footer snapshot: asynchronous subprocesses,
a five-second timeout per command, optional Git locks disabled, burst coalescing,
and cancellation when the bridge subscription is disposed. Startup renders
without waiting for repository diagnostics.

Reproduce the isolated measurement with:
`bun packages/log-tui/src/__tests__/benchmark-git-status.ts [repository]`.
On this working tree with Bun 1.4.4, one warmup and 15 sequential samples,
the previous synchronous path delayed a scheduled heartbeat by 21.22 ms median
and 22.63 ms p95. The asynchronous path measured 1.06 ms median and 1.09 ms p95;
Git work itself still took about 21 ms. This measures event-loop availability
during footer reads, not end-to-end terminal input latency. Repository size,
filesystem caches, and machine load affect the results.

The subsequent sections record the streaming/layout, startup, cancellation, and
resource ownership audits and the changes they produced.

### Streaming invalidation and active-turn selection

The next measured hot paths were oldest-first active-turn lookup and repeated
chunk fingerprints during `TranscriptDisplay.setTurns()`. Active streaming now
checks the newest turn first, retaining the older-turn lookup fallback.
Display invalidation and per-turn render caches use the existing authoritative
`contentRevision` for managed turns. Legacy turns without a revision retain the
previous fingerprint fallback. Revision logic lives in a dedicated rendering
module rather than the display coordinator.

This also fixes stale output for managed equal-length edits whose final 48
characters do not change: the old fingerprint could not distinguish those edits.
Loading session turns now advances the transcript's counter to the largest
restored revision, ensuring subsequent mutations cannot collide with cached
revisions. Regression tests cover both behavior and the legacy fallback.

Reproduce the isolated measurements with:
`bun packages/log-tui/src/__tests__/benchmark-transcript-updates.ts`.
With Bun 1.4.4, 100 warmup calls and 15 batches of 500 calls, the median active-turn
lookup at 10,000 turns measured 15.942 microseconds before and 0.010 after.
At 1,000 chunks, median `setTurns()` cost measured 123.768 microseconds for the
legacy fingerprint path and 0.044 for managed revisions. Small histories show
little benefit and timer/JIT noise dominates very short calls. These are
component measurements, not end-to-end frame or streaming throughput claims.

## Runtime cancellation and command startup

The runtime previously cancelled only an existing core session. A submission
waiting for extension discovery, plugin startup, or its pre-turn reasoner could
still reach `session.prompt()` after the cancellation returned. `TurnOrchestrator`
now owns cancellation scopes for admitted and queued submissions. Shared startup
prerequisites may finish in the background, but cancelled callers cannot advance
to prompt admission. Active pre-turn reasoner calls receive the run signal through
`BaseReasoner`; cancellation drains the owned run before returning. A new message
arriving while an aborted run unwinds queues rather than steering that old run.
Shutdown closes admission before draining work.

This follows the checked-out pi session's `abort()`/`waitForIdle()` barrier and
addresses the same teardown/unwind race documented in oh-my-pi's session dispose
path. Logician now awaits cancellation before reload mutates identity or discards
the session. Shutdown shares one teardown promise and attempts hook shutdown,
resource closure, and turn reset even when an earlier phase fails. Normal failures
still reject their caller; intentional cancellation suppresses reasoner failure
notices and prevents main-prompt execution. Tests exercise pending prerequisites,
queued work, pre-turn reasoning, fresh submissions during cancellation, closed
admission, and teardown failure. Shared extension/plugin initialization itself
remains owned by the runtime; cancelling a submission does not destroy it.

CLI startup now has a small environment bootstrap and lazily selected doctor,
exec, and interactive command modules under `log-tui/src/cli/`. The trust prompt
has its own module. The interactive application loads after trust/configuration
resolution, and color-sensitive dependencies load after environment setup. New
explicit runtime `/diagnostics` and `/shell` exports provide lightweight entry
points without pulling the application/tool barrels into the CLI router.

Seven fresh source-process samples after one warmup, with Bun 1.4.4 on this
machine, measured `doctor --json` startup at 147.59 ms median before and 98.52 ms
after command isolation (p95 151.96 ms and 105.01 ms). A repeat run measured
93.32 ms median; machine load and caches affect these results. This is CLI report
latency, not first interactive frame latency. `bun run bench:latency` now runs a
real command, validates its JSON report, and reports repeated samples instead of
timing an import whose failures were ignored. It accepts `--binary PATH` for a
separate executable measurement. The source doctor dependency graph contains no
interactive TUI or AgentRuntime module. The full standalone executable was also
compiled and its doctor JSON output checked.

### Discovery and shutdown ownership

The follow-up audit found and repaired stale shared startup/resource publication.
`RuntimeStartupCoordinator.reset()` now aborts the superseded owner's signal.
Plugin startup checks that signal before committing hook results or advancing to
later resource stages, and passes it through startup hooks and agent discovery.
The outer lifecycle also invalidates pending initialization/reload on reset or
shutdown, preventing a late initializer from recreating a session.

Skill and prompt discovery now live in `ResourceCatalog`, separate from tool
routing. Concurrent callers join one pending discovery, failed loads can retry,
and reset invalidates stale reads before publication. Full reload clears the
catalog and plugin roots. The registered `read_skill` tool reads the current
catalog rather than retaining the first snapshot; removed skills stop resolving.
Skill diagnostics use notices rather than injecting warning tokens into assistant
content.

MCP discovery now shares its pending load and owns clients that are still
connecting. Closure stops late client/tool publication, closes connecting
clients, and aborts HTTP client requests through the client's lifetime signal.
ToolRouter closure invalidates catalog work and rejects late MCP publications.

Direct `/spawn` operations now expose their activity to the runtime, retain their
abort controllers, and drain through runtime cancellation. Pending direct tasks
are cleared on cancel and shutdown closes admission. History writes target the
session captured at spawn admission, avoiding accidental writes into a later
session. Regression tests cover each of these ordering and stale-result cases.

Validation for the cancellation/CLI changes: `bun run ci` exited 0 with 1,634 Bun
tests and 71 EoH tests; standalone compilation and doctor JSON checks also passed.

### Input/layout measurement

`bun packages/log-tui/src/__tests__/benchmark-keystroke.ts --json` measured 300
simulated keystrokes at each of nine history sizes, from empty to 2,500 turns,
with a 120-column by 40-row viewport and ten warmup keystrokes per size. Across
these local Bun 1.4.4 samples, p95 synchronous input/layout/row-diff time stayed
below 1.4 ms. The benchmark calls InputBar and the real layout engine but uses a
synthetic row diff; it excludes stdin delivery, scheduler delay, terminal writes,
and terminal-emulator painting. Its comments now state those limits explicitly.

## Completion evidence

The modernization objective is satisfied by the implemented architecture,
lifecycle, and responsiveness changes, with the following validation:

| Requirement | Implementation and evidence |
| --- | --- |
| Easier navigation and extension | Dedicated CLI command modules, rendering revision module, and ResourceCatalog; updated architecture documentation and passing core/runtime/TUI dependency checks. Resource discovery tests use loader adapters at its interface. |
| Harness modernization grounded in the reference repos | The local pi and oh-my-pi revisions listed above were verified; run-local execution, lifecycle settlement, cancellation barriers, shared refreshes, and owner-scoped publication are described alongside their implementations and regression tests. |
| Interactive responsiveness | Nonblocking Git diagnostics, constant-cost managed-turn invalidation, tail-first active-turn lookup, lazy CLI command loading; reproducible Git, transcript, CLI startup, and simulated input/layout benchmarks with measured results and limits above. |
| Correctness and preserved public contracts | Final `bun run ci` exited 0: workspace typechecks, lint, unchanged warning ratchet, formatting, dependency/cycle analysis, 1,649 Bun tests and 71 EoH tests. Export/import contracts and real-terminal regressions are included in that command. |
| Runnable application | Final standalone Bun compilation succeeded; its `--doctor --json` output was parsed and checked for the expected installation/workspace report. |

No new public entry points replaced existing explicit package exports. The
additive `/diagnostics` and `/shell` exports support lightweight CLI composition.
Work remains uncommitted for review; this change does not deploy or publish a
release.

The performance figures describe local source-process/component measurements,
not a comparison against current upstream products or a universal latency
promise. Cancellation of arbitrary host tools remains cooperative: the runtime
does not force completion of a tool that ignores its abort signal. Shared
filesystem reads may finish after their caller resets, but their stale results
cannot republish into the current owner. Real network-provider performance and
terminal-emulator paint latency were not measured.

## Further modular tool-execution pass

The next audit identified one oversized tool-batch module combining permission
policy, preparation, scheduling, execution, and events. Its parallel stages used
an unbounded `Promise.all`: a hook rejection could end the batch while siblings
were still active, and a large burst of tool setup could block the event loop.

The checked-out pi loop makes the entire batch sequential if any tool requires
sequential execution. Oh-my-pi instead uses shared/exclusive ordering and awaits
all scheduled work with `Promise.allSettled`. Logician retains its existing
stage barriers and deterministic preflight, adopts failure draining, and adds a
bounded worker pool. This keeps each concern in a focused module while exposing
the same `executeToolBatch()` entry point. `maxParallelTools` is additive across
core, session/runtime composition, config resolution, and config validation.
The default is eight; positive safe integer overrides are supported.

The audit also found that tool `onUpdate` callbacks had no owner for asynchronous
sink promises. Provider delivery tracking now lives in a shared execution event
module and covers both kinds of callbacks. Progress failures cancel the batch,
all outstanding progress deliveries settle before completion, and late updates
cannot escape into later turns. Regression tests exercise the public loop's
limit and result ordering, default limits, free-slot refill, queued cancellation,
active sibling drain, sink failure, and terminal event ordering. Existing tests
continue to cover permissions, hook argument rewriting, tool redirects, truncated
arguments, and mixed sequential/parallel stages.

Reproduce the responsiveness measurement with:
`bun packages/log-core/src/__tests__/execution/benchmark-tool-scheduling.ts`.
With Bun 1.4.4, one warmup and nine measured batches of 64 synthetic cooperative
tools (0.75 ms synchronous setup and 5 ms asynchronous wait each), limiting
concurrency from 64 to 8 reduced median timer-heartbeat delay from 48.18 ms to
6.04 ms (p95 48.32 ms to 6.07 ms). Median total batch duration was 53.23 ms versus
53.28 ms. This compares full-batch admission and bounded admission through the
current implementation, not live providers or end-to-end agent task speed.
I/O-dominated workloads may need a higher limit to maximize throughput; the
measurement does not establish a universal optimum of eight.

Validation for the further tool-execution pass: final `bun run ci` exited 0 with
1,657 Bun tests and 71 EoH tests, including the new scheduling/progress regression
suite and the existing public-loop, permission, hook, architecture, config, and
real-terminal tests. All workspace typechecks, lint/warning ratchet, formatting,
and dependency/cycle checks passed. The current standalone application compiled
successfully and returned a valid doctor JSON report. Existing explicit public
exports and `executeToolBatch` option/result types remain available; concurrency
configuration is additive. Changes remain uncommitted.

Completion audit: the remaining coupling in tool batches was replaced by focused
preparation, permission, scheduling, execution, and shared delivery modules; the
reference loop scheduling/settlement patterns were compared directly; the public
loop and runtime configuration support bounded execution; failure, cancellation,
ordering, and host progress delivery have regression evidence; responsiveness has
a reproducible measured workload with explicit limitations. This completes the
further improvement goal without claiming that every future performance or
architecture improvement has been exhausted.

## Code UI and syntax-highlighting pass

The visual audit found several concrete rendering defects: unknown language
labels could throw; wrapped file previews reused the beginning of a highlighted
line for later segments; prose wrapping discarded code whitespace; multiline
colors were reset at physical rows; and a short backtick fence could close a
longer one. The rendering path now has shared fence parsing, whitespace/grapheme
aware ANSI wrapping, and a shared code-block surface for responses and reasoning.
File gutters have breathing room and blank continuation labels. Diffs preserve
semantic markers and syntax during wrapping. Language headers expose line count
and current streaming state, adapting their metadata when width is limited.

The highlighter adds selected coding/build grammars, safe plain-source fallback,
explicit size limits, a cache bounded by both entries and retained characters,
correct nested color restoration, and dedicated TUI syntax roles. Older palettes
fall back to their existing color definitions. Regression tests verify exact
wrapped text, tabs, repeated spaces, graphemes, multiline styling, aliases,
unknown/large inputs, fences, streaming state, and diff semantics. Syntax-role
contrast is tested across every bundled palette in both color modes.

A reproducible HTML fixture renders the actual response/file/diff/streaming
components in dark and light themes. It was opened in headless Chromium and
visually inspected at 1,180 by 850 pixels. The fixture is a component preview,
not a live-terminal screenshot; real-terminal behavior is covered by the PTY
suite. A pre-existing PTY driver deadline race found during that suite was fixed
by computing a non-negative remaining timeout once before calling `select()`.

The code-UI pass passed `bun run ci` with 1,669 Bun tests and 71 EoH tests,
including real-terminal regressions; workspace typechecks, lint/ratchet,
formatting, dependency/cycle checks, and standalone compilation also passed.

### Runtime goals, Auto controls, and sandbox commands

The follow-up moves goal ownership into runtime services. `/goal` now starts
work, evaluates canonical tool evidence through the configured backend, and
supports status, pause, resume, clear, and explicit turn budgets. Atomic goal
snapshots are scoped to conversation IDs and restore paused. Cancellation reaches
providers and queued continuations. Stale evaluator responses cannot finish a
replacement goal; changing evidence triggers reevaluation. Blocked, failed,
cancelled, and needs-input outcomes pause automatic goal work.

Sandbox profiles are runtime owned instead of shared process state. Slash
commands execute directly and preserve the original shell expression. Profile
changes take effect, and status/completion help advertises only supported modes.
Host execution under `none` is explicit; isolation failures never fall back to
host execution. Unique temporary directories, minimal inherited environment,
positive timeouts, process-group cancellation, and read-only temporary-workspace
mounts are covered by tests. Scope is explicit in the footer and help: this
controls the sandbox command/device, not every agent tool. Read-only host access
is still allowed, so it is not a boundary against reading secret files.

`/auto status|on|off|toggle` exposes bounded execution policy without changing
permission or sandbox policy. The TUI persists profile changes and explains the
iteration limit and next-turn application. “Auto” was interpreted as the existing
Auto/Minimal execution mode; automatic sandbox selection was not introduced.

Validation includes strict evaluator parsing, bounded evidence, atomic persistence,
stale-evaluation races, goal cancellation and budget exhaustion, a public `/goal`
flow with a real core tool turn, and Bubblewrap checks for workspace visibility,
read-only mounts, minimal devices, and environment filtering.

Final validation: full `bun run ci` passed (1,687 Bun tests plus 71 EoH tests,
1,758 total). The compiled bundle passed `--doctor --json` with its theme assets.
A real PTY smoke test of that bundle confirmed `/auto on` persisted the preference,
`/goal status` rendered correctly, and `/sandbox printf sandbox-ui-ok` executed
under the code profile. `git diff --check` passed.

### Research-led harness modernization — 2026-11-09 (active)

Primary sources reviewed on 2026-11-09:

| Source | Implication for Logician |
|---|---|
| [Anthropic: advanced tool use, 2025-11-24](https://www.anthropic.com/research/advanced-tool-use) | Discover relevant capabilities on demand instead of carrying large tool catalogs into every request. |
| [Anthropic: context engineering](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) | Treat context as a budgeted resource; preserve useful information and retrieve details when needed. |
| [OpenAI: harness engineering, 2026-02-11](https://openai.com/index/harness-engineering/) | Make architectural constraints executable and keep repository evidence accessible to the agent. |
| [Anthropic: long-running harnesses, 2026-03-24](https://www.anthropic.com/research/harness-design-long-running-apps) | Separate generation from evaluation and use concrete acceptance evidence and durable handoffs. |
| [Anthropic: managed agents, 2026-04-08](https://www.anthropic.com/research/managed-agents) | Keep session history, execution, and environment lifetimes separate; remove model-specific scaffolding when evidence shows it is unnecessary. |
| [MCP 2026-07-28 versioning](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning) and [HTTP binding](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) | The current standard is stateless with per-request metadata. A version-string bump in the existing handshake client would not provide compatibility. |

Implemented in this pass:

- Complete provider-prefix equality replaces the names-only fast path, which
  missed schema/description/flag changes. Detached frozen snapshots preserve
  equivalent rebuild references and prevent silent mutation of cached state.
- One incremental lexical index serves native deferred discovery and device
  search. Queries are ranked and bounded instead of promoting every substring
  match. Device catalogs page their results, provide relevant schemas within a
  character budget, and retain exact-name execution.
- Runtime execution registration now includes deferred and device targets.
  Previously, filtering the tool list to provider-visible names made some
  advertised devices impossible to execute. Provider visibility is now separate
  from dispatch, and real-runtime tests prove both successful invocation and
  target permission enforcement.
- MCP results retain typed failure state and structured values, including
  structured-only replies. Caller cancellation reaches stdio/HTTP calls; stdio
  sends cancellation notifications. An HTTP SSE response completes when its
  matching result arrives, releases the body, handles fragmented UTF-8 and
  multiline events, and bounds event size.
- Headless interactions deny/dismiss requests that cannot be answered instead
  of hanging. Explicit allow rules and modes continue to work.

The deterministic fixture `bun run bench:tool-discovery` uses 1,200 synthetic
MCP tools and six known-answer queries. On Bun 1.4.4 / Linux x64, all six expected
tools ranked first; each query loaded five tools versus 200 matches from the old
unbounded OR matcher. Indexing took 3.8 ms; lookup p50/p95 was 0.031/0.048 ms.
Serialized definitions measured 1,550,623 characters eagerly, 738 initially
with discovery, and 39,420 after six queries. These are fixture measurements,
not a claim of live-model task success or a production latency guarantee.

Follow-up requirements under the active goal:

1. Modern MCP core transport compatibility: implemented in the transport pass
   below, with explicit limits on optional capabilities and continuations.
2. Expand evaluation beyond lexical retrieval: assess long-running task outcomes,
   verification evidence, recovery, and model-dependent policy overhead with
   reproducible task fixtures. Existing unit coverage does not prove SOTA quality.
3. Audit remaining model/context and responsiveness gaps from current source and
   reference implementations; prioritize measured failures over adding features
   merely because an external harness has them.

Phase-one verification: `bun run ci` passed with 1,707 Bun tests and 71 EoH
tests (1,778 total), including end-to-end deferred-device execution and denial,
stdio cancellation, and HTTP SSE lifecycle cases. Typechecking, lint/ratchet,
formatting, dependency/cycle checks, and `git diff --check` passed. The compiled
bundle with theme assets passed `--doctor --json`. The broader research-led goal
remains active; these checks do not establish modern-protocol conformance or
live-model long-task quality.

### Modern MCP transport pass — 2026-11-09

Both HTTP and stdio now probe read-only discovery once and share an explicit
protocol module. Modern 2026-07-28 calls carry per-request version, identity,
and empty client-capability metadata. HTTP mirrors method/name and annotated
parameters into headers, including Unicode/control/padded/sentinel value
encoding. Header annotations are validated and values come from exact own-property
paths; invalid tools are excluded. Protocol-owned headers cannot be forged by
case variants in user configuration, while authentication headers are preserved.

The compatibility rules were checked against the current
[stdio binding](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio),
[HTTP binding](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http),
and [schema reference](https://modelcontextprotocol.io/specification/2026-07-28/schema).
Recognized modern errors never trigger a legacy handshake. Automatic fallback
is confined to setup; it does not replay failed tool calls. Legacy initialization
retains the negotiated version and HTTP session. Operators may explicitly select
`auto`, `modern`, or `legacy` per server. Stdio probes have a 500 ms maximum;
concurrent initialization is shared, and process/spawn failures settle pending
work and prevent stale requests against a dead process.

Resource-only capabilities remain usable without a tools request. Connection
setup overlaps up to four servers, but tool collisions resolve in configuration
order. Closing during discovery cancels admitted clients and prevents queued
connections and late tool publication.

The former client module is now a stable entry point over separate protocol,
HTTP, stdio, framing, environment, tool-adapter, and type modules. The public
entry point remains compatible. No optional client capabilities are advertised;
input-required responses fail explicitly. Sampling, elicitation, continuation
state, Tasks, Apps, subscriptions, and old HTTP+SSE are not claimed as supported.
Core transport interoperability is distinct from full protocol conformance.

Tests use real loopback HTTP servers and real stdio subprocesses, covering modern
metadata, negotiated legacy sessions, shared startup, header encoding and
validation, typed errors, no replay after ambiguous failures, process failure,
resource-only servers, deterministic parallel discovery, and cancellation.
The broader goal remains active for long-running task evaluation and the
remaining source/performance audit.

Transport-pass validation: full `bun run ci` passed (1,727 Bun tests plus
71 EoH tests, 1,798 total). The standalone compiled bundle with theme assets
passed its doctor check, and `git diff --check` passed. This verifies the tested
core transport behavior and existing regression suite, not optional extension
conformance or live-model coding quality.

The evaluation audit replaced the validation-only smoke command with executable
real CLI scenarios against a local scripted provider. Three repair/implementation
scenarios verify edits and real test execution, including recovery after a failed
test. Four controls reject false completion, forbidden files, test tampering,
and turn-limit exhaustion. All seven expected outcomes match. This measures
harness reliability, not model coding capability.

Trials now use fresh pinned fixture workspaces, complete separate stdout/stderr
artifacts, and host-owned before/after snapshots. Scope grading includes ignored,
untracked, deleted, and committed changes; graders cannot attribute their own
files to the agent. Replay retains provenance, and file graders reject escaping
symlinks. The CLI entry path follows the package reorganization. Terminal receipts
read the actual core outcome, including failures without a summary: the real CLI
turn-limit control caught and verifies this state-projection fix.

The distinction between transcript claims and independently observed outcomes
follows [Anthropic's agent evaluation guidance](https://www.anthropic.com/research/demystifying-evals-for-ai-agents).
The configured local model endpoint was unavailable during this pass, so no new
live-model score is claimed. `eval:live` remains available for configured-provider
runs. Remaining work includes live and long-running evaluations and the source,
prompt-size, and responsiveness audit. The full user goal remains active.

Evaluation-pass validation: `bun run ci` passed (1,738 Bun tests plus 71 EoH
checks, 1,809 total). Public `bun run eval:smoke` matched all seven expected
outcomes; its complete report is `/tmp/logician-harness-smoke-i9LVMP/smoke-report.json`.
The standalone compiled executable with theme assets passed `doctor`;
`git diff --check` passed. These checks do not replace future live-model runs.

### Capability-aware prompt policy

The prompt audit found unconditional requirements to call unavailable `task` and
`lsp` tools, conflicting instructions about reviewing edits, and a claim that XML
tags establish system authority. The default and modular policies now share clear
workflow guidance, respect runtime limits, and explicitly treat retrieved content
as data. Specialized editing/search/code-intelligence guidance is emitted only
for matching tools in the session. Custom prompt overrides remain supported.
The cache comment now describes deterministic inputs without promising provider
cache hits.

This applies the high-signal-context principle in
[Anthropic's context engineering guidance](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents).
A new parity check ensures the embedded default and modular prompt paths cannot
silently ship different policy. Capability tests cover sessions with and without
code intelligence. The seven scripted CLI scenarios retain their expected
outcomes. Serialized provider inputs decreased by 3,309 characters per scenario
(7–8% for these fixtures; report `/tmp/logician-harness-smoke-LaXOpj/smoke-report.json`).
This is context-size evidence, not a measured latency or live-model quality gain.
Further audit should address conditional resource/device documentation and
single-source prompt generation, then exercise long-running context recovery.

Prompt-pass validation: full `bun run ci` passed (1,740 Bun tests plus 71 EoH
checks, 1,811 total), including the real CLI smoke suite. The final standalone
compiled executable with theme assets passed `doctor`; `git diff --check` passed.
The modernization goal remains active for the remaining audits and live evidence.

### Single-source bundled prompt modules

The Markdown modules in `packages/log-runtime/src/context/system-prompts/` are
now authoritative for both default and configurable composition. Static imports
use Bun's explicit `type: "text"` loader, which preserves Markdown as text and
inlines it in bundles ([Bun loader documentation](https://bun.com/docs/bundler/loaders)).
The duplicated combined Markdown, generated TypeScript template, package-local
embedding script, and Makefile generation step were removed. The generic root
embedding utility remains available for unrelated uses.

Previously, selecting modular prompts read a source directory at runtime, making
standalone composition depend on external files. The registry now has no runtime
filesystem reads. A regression test compiles the composer into an executable,
removes its temporary entrypoint, and runs it from an isolated directory without
Markdown assets, comparing its output with source composition. The resources
guide now documents editing the modules directly.

Single-source-pass validation: full `bun run ci` passed (1,741 Bun tests plus
71 EoH checks, 1,812 total), including all seven scripted CLI scenarios and the
new standalone composer regression. The compiled CLI with theme assets passed
`doctor`; `git diff --check` passed. Remaining work includes capability-aware
resource documentation and long-running/live-model evaluation; the goal stays active.

### Background process ownership and cancellation

The shell lifecycle audit found that background handoff left the foreground
stdout/stderr handlers attached while registering new handlers over the same
output accumulator. Post-handoff chunks were captured twice and could still
trigger foreground UI updates. The handoff now removes the foreground data
handlers before the task registry takes ownership. Terminal background events
also clear the original timeout and abort listener, avoiding retained run state
and stale timeout callbacks after process exit.

Already-cancelled foreground commands return an aborted result before launching
a process, with a second check after the asynchronous working-directory lookup.
New real-process regressions cover cancellation without command side effects,
one-copy background output, abort-listener cleanup, and interruption of a shell
waiting on a descendant process. These changes concern ordinary shell commands;
persistent terminals and user-requested process commands remain separate audit
areas. The modernization goal remains active.

Process-pass validation: full `bun run ci` passed, including the scripted real CLI
suite and real-process cancellation/handoff tests. The standalone compiled CLI
with theme assets passed `doctor`; `git diff --check` passed.

### Persistent-terminal cancellation and recovery

Persistent shell cancellation formerly wrote a Ctrl+C byte to piped stdin and
immediately marked the terminal idle. That does not provide terminal interrupt
handling, so a later command could enter a shell still executing cancelled work.
Abort and timeout now retire the shell through process-group termination, remove
it from the pool, and let the next call create a clean shell. Environment and
working-directory state from the retired shell are intentionally lost. The
process-group approach uses the existing detached-shell lifecycle, consistent
with [Node's child process documentation](https://nodejs.org/api/child_process.html#optionsdetached).

Pre-aborted calls do not create or disturb a session. Old process exit/error
handlers only remove their own session, so late events cannot remove a replacement
with the same ID. Startup and stdin-write errors settle the active execution;
late EPIPE events are observed. The bash adapter reports persistent cancellation
and timeout as tool errors rather than treating them as successful execution.

Real-process regressions cover pre-abort, cancellation, timeout followed by a new
command, old-close/replacement ordering, startup failure/retry, and tool error
classification. Existing tests still verify environment and directory persistence
for uninterrupted sessions. Further audit remains for persistent output framing,
stderr retention, and bounded capture; the full improvement goal stays active.

Persistent-lifecycle validation: full `bun run ci` passed (1,749 Bun tests plus
71 EoH checks, 1,820 total), including all seven scripted CLI scenarios. The
standalone compiled CLI with theme assets passed `doctor`; `git diff --check` passed.

### Bounded persistent-terminal output

Persistent command completion previously built its result from a separate,
unbounded stdout string, discarding stderr already captured by the accumulator.
Commands now merge their stdout and stderr into the same pipe, preserving command
diagnostics before the completion frame. A dedicated streaming decoder removes
that frame and retains only a bounded possible marker suffix between chunks.
Raw bytes pass to the existing streaming UTF-8 accumulator; there is no second
full-output string or repeated scan over the entire command history.

Persistent results use the normal bounded tail and expose truncation metadata
plus a full-output file when needed. The file is closed and flushed before the
result resolves. The bash adapter forwards those details. Generated capture
filenames use the execution ID rather than caller-controlled terminal IDs.

Regressions cover a marker split at every byte boundary, Unicode preservation,
ordinary marker-like text, stderr with a failing command, and a real 60 KB command
whose bounded response points to a complete marker-free artifact. Cancellation
and persistent shell state regressions remain in the suite. Commands that leave
asynchronous writers behind can still produce output after their own completion;
use managed background tasks for that lifecycle. Live-model and longer-running
harness evaluations remain outstanding, and the modernization goal stays active.

Persistent-output validation: full `bun run ci` passed (1,753 Bun tests plus
71 EoH checks, 1,824 total), including all seven scripted real CLI scenarios.
The standalone compiled CLI with theme assets passed `doctor`;
`git diff --check` passed. No live-model quality or latency gain is claimed.

### Runtime-owned direct shell commands

The direct `!command`/`!!command` path previously accumulated unlimited output
and did not participate in runtime activity, interruption, or shutdown. It now
uses a runtime-owned command manager: admitted commands have abort controllers,
shutdown closes admission, and cancellation waits for active commands to settle.
Activity and conversation-switch guards include direct commands. Explicit user
commands keep their existing execution authority; model tool permission rules
are not introduced into this path.

Direct commands run in tracked process groups with the project shell environment.
Cancellation terminates the group and returns exit 130 with an aborted notice.
Pre-aborted requests skip process creation. Output uses the shared bounded UTF-8
accumulator, with a flushed full-output capture and retrieval hint for verbose
commands. The public output/exitCode result shape remains compatible.

Real-process tests cover running group cancellation, pre-abort, bounded output
with complete capture, and runtime shutdown during a command followed by rejected
admission. The existing small-command output contract remains verified. Remaining
work includes longer-running harness recovery and live-model evidence; the full
modernization goal remains active.

Direct-command validation: full `bun run ci` passed, including all seven real CLI
scripted scenarios and the new runtime shutdown/process tests. The standalone
compiled CLI with theme assets passed `doctor`; `git diff --check` passed.

### Durable goal evaluation checkpoints

The goal recovery audit found that pause/restore messages overwrite `lastReason`,
removing the last evaluator finding from resumed context. Goal state now retains
a separate bounded evaluation reason and evaluated-turn number. Those primitive
fields survive pause, blocking, disk persistence, and restored sessions without
transcript history. Resume includes them as historical data that must be
revalidated, while preserving the original objective and consumed turn budget.
Old snapshots without checkpoints remain readable; malformed or future-turn
checkpoints are rejected.

Each admitted goal turn now waits for its queued attempt-count save to settle
before execution, checking cancellation and goal replacement again afterward.
Existing persistence failures still produce an explicit diagnostic; this does
not claim crash durability when the filesystem cannot save. A gated-store test
proves the turn cannot start while its normal save is pending. A real GoalStore
round trip proves evaluator feedback survives a blocked run and disk restore even
when the new controller has no transcript history. This follows the durable
progress principle discussed in [Anthropic's long-running harness guidance](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents),
without treating saved model findings as authoritative completion evidence.
The full improvement goal remains active for live and long-running evaluation.

Goal-recovery validation: full `bun run ci` passed (1,760 Bun tests plus 71 EoH
checks, 1,831 total), including all seven scripted CLI scenarios. The standalone
compiled CLI with theme assets passed `doctor`; `git diff --check` passed.

### Goal persistence failures stop unattended continuation

The persistence follow-up found that waiting for a save did not stop execution
when that save failed: the queue logged a warning and resolved. A failed current
snapshot now invalidates active goal work and pauses it with a storage-recovery
diagnostic. Initial-save failure admits no turn; attempt-count failure prevents
external work; progress-checkpoint failure stops before another attempt is
charged. Evaluations now wait for their checkpoint save before reporting the
next continuation. Successful later saves restore diagnostic readiness, but
work resumes only through an explicit `/goal resume`.

A failed save is scoped to its captured session and goal ID, so obsolete writes
cannot pause a replacement goal. Pausing may itself fail to persist; the in-memory
controller still stops, while restoration retains the existing manual-resume
requirement. This does not claim filesystem durability under storage failure.
Regressions cover all three failure stages, explicit recovery, and replacement
ordering. The broader improvement goal remains active.

Goal-save validation: full `bun run ci` passed (1,764 Bun tests plus 71 EoH checks,
1,835 total), including all seven scripted real CLI scenarios. The standalone
compiled CLI with theme assets passed `doctor`; `git diff --check` passed.

### Sandbox process collection and complete output

Sandbox process collection now lives in `tools/sandbox/process.ts`, leaving the
public tool entry point focused on policy, environment construction, arguments,
and isolated/host launch. The collector owns tracking, abort/timeout cleanup,
bounded output, and persistence completion for both execution paths.

The audit fixed three observable defects: the explicit host (`none`) profile
dropped truncation/capture metadata; line-based truncation below 50 KB was not
reported; and full-output files could still be flushing when results resolved.
Both paths now expose their capture metadata, use the accumulator's actual
truncation flag, and await the full capture flush. Capture errors produce an
error result rather than a false successful receipt. Missing command arguments
also return a structured tool error.

Real-process tests cover host line truncation with a complete 15 KB file,
Bubblewrap byte truncation with a complete 100 KB file, host process-group abort,
and an isolated command timeout. Existing isolation policy and environment tests
still run. These changes preserve the configured visibility and isolation model;
[Bubblewrap's documentation](https://github.com/containers/bubblewrap#sandbox-security)
identifies the caller's command arguments as the policy definition. This pass
verifies these specific lifecycle/output behaviors rather than claiming universal
sandbox containment. The broader goal remains active.

Sandbox-capture validation: full `bun run ci` passed (1,768 Bun tests plus 71 EoH
checks, 1,839 total), including all seven scripted real CLI scenarios and the
real Bubblewrap capture/timeout tests. The standalone compiled CLI with theme
assets passed `doctor`; `git diff --check` passed.

### Asynchronous sandbox capability probing

The responsiveness audit found a synchronous Bubblewrap version probe on the
sandbox execution/status path. A delayed executable reproduction measured a
10 ms event-loop timer firing at 202 ms while a 200 ms probe ran. Detection now
uses asynchronous filesystem checks and a tracked, bounded child process. The
same reproduction fires the timer at 10 ms while detection completes at 204 ms.
This measures event-loop availability during probing, not faster Bubblewrap
startup or model response latency.

Detection lives in `tools/sandbox/detection.ts` and remains exported through the
existing sandbox entry point as an asynchronous function. Callers await it.
Concurrent callers share the current PATH/cwd-keyed probe; a cancelled waiter
rejects independently without cancelling another caller's detection. PATH
changes invalidate the cached result. Status notifications are suppressed if
the runtime closes while detection is pending. Version rejection and unavailable
isolation remain fail-closed.

Controlled executable tests verify event-loop progress, one actual probe for
concurrent callers, independent cancellation, PATH changes, and the minimum
supported version. Real sandbox execution tests continue to run. The broader
modernization goal remains active.

Probe-pass validation: `bun run ci` passed (1,770 Bun tests plus 71 EoH checks,
1,841 total), including all seven scripted real CLI scenarios. After the final
closed-runtime status guard, all six detection/direct-command targeted tests
passed again. The final standalone compiled CLI with theme assets passed
`doctor`; `git diff --check` passed.

### Nonblocking tmux hyperlink discovery

The remaining terminal subprocess probe used synchronous execution during
hyperlink rendering, with a 250 ms timeout. It now uses asynchronous `execFile`
with bounded output and conservative fallback text while detection is pending.
TUI startup subscribes without waiting, requests a redraw on confirmed support,
and unsubscribes during shutdown. Hyperlink capability participates in transcript
style revisions so already-cached turns rebuild when support becomes available.
The capability check continues using tmux's negotiated `hyperlinks` feature
([tmux feature definitions](https://github.com/tmux/tmux/blob/master/tty-features.c)).

A controlled tmux executable waits for a timer in the rendering process before
answering. The regression proves rendering and that timer proceed while discovery
is pending, cached turns later gain OSC 8 links, and removed subscribers receive
no notification. CI still exercises real TUI interaction through the PTY tests.
The local-model health recheck remains unavailable, so live results are pending.

Hyperlink-pass validation: full `bun run ci` passed (1,771 Bun tests plus 71 EoH
checks, 1,842 total), including all seven scripted CLI scenarios and PTY interaction
tests. The standalone compiled CLI with theme assets passed `doctor`;
`git diff --check` passed. The completion audit at the top records outstanding work.

### Auto policy defaults and provider truncation recovery

The end-to-end Auto audit found two defects hidden by parser-only coverage.
The runtime settings defaulted to Minimal while the policy resolver defaulted to
Auto, allowing implicit profile selection to disagree across layers. The policy
resolver now defaults to Minimal too, with a regression proving omitted profiles
do not install autonomous follow-up hooks even if continuation is configured.

More significantly, follow-up dispatch always reported `stopReason: "stop"`,
discarding the provider's actual length-stop reason. Dispatch now forwards the
completed turn's reason. Two new real CLI/provider scenarios verify the difference:
Auto with configured continuation sends one length-recovery nudge and makes a
second request; Minimal makes one request. The check verifies the recovery cause
and excludes provider retries. Both unchanged fixtures fail independent graders,
so continuation is not confused with task success.

The scripted smoke suite now has nine expected outcomes (three positive tasks
and six negative controls). Its guide and assertions reflect that scope. The
full modernization goal remains active; this verifies runtime behavior with a
scripted provider rather than live-model autonomous task quality.

Auto-pass validation: final `bun run ci` passed (1,772 Bun tests plus 71 EoH
checks, 1,843 total). Public `eval:smoke` matched all nine expected outcomes;
report `/tmp/logician-harness-smoke-mPwrZx/smoke-report.json`. The compiled CLI
with theme assets passed `doctor`; `git diff --check` passed.

### Auto changes at submitted-turn boundaries

The settings-boundary audit confirms that changing execution profile during a
pending provider response preserves the current run's starting policy. Its next
provider iteration does not unexpectedly acquire or lose autonomous follow-ups.
The next submitted turn uses the newly selected profile. New public AgentSession
regressions gate inference, change configuration while it waits, then verify the
number of truncation-recovery calls across two submitted turns in both directions.
No runtime policy change was required for this invariant. Auto status text and
the terminal guide now say “next submitted turn” to remove ambiguity with inner
provider iterations. The broader goal remains active.

Auto-boundary validation: full `bun run ci` passed (1,774 Bun tests plus 71 EoH
checks, 1,845 total), including all nine real CLI scripted scenarios. The
standalone compiled CLI with theme assets passed `doctor`;
`git diff --check` passed.

### Conversation-owned workspace checkpoints

The documentation/path audit exposed a process-wide file checkpoint stack even
though conversation checkpoints were already session-owned. Interleaved sessions
could rewind the other session's most recent files or clear its entire stack.
`FileCheckpoints` is now an owned instance on `ConversationState`; session hook
composition passes that exact owner into before/after tool capture. Standalone
hook users can provide an owner explicitly. The global stack and free-function
entry points were removed, and existing checkpoint tests use an explicit owner.

A public AgentSession regression executes real file-writing tools in two
interleaved sessions, rewinds each independently, then clears one and verifies
the other's remaining file checkpoint still restores correctly. Existing Git,
creation/deletion, and checkpoint-limit tests still run. File restore semantics
are otherwise unchanged: only recorded paths are restored, and later external
edits to a recorded path can be overwritten. Frames remain in memory.

The README now names the actual package layout; recovery documentation references
current execution/contracts/persistence/compaction files and describes ownership
and restore limits accurately. Synchronous Git capture remains a responsiveness
audit item. The full modernization goal stays active.

Checkpoint-ownership validation: full `bun run ci` passed (1,775 Bun tests plus
71 EoH checks, 1,846 total), including all nine scripted CLI scenarios. The
standalone compiled CLI with theme assets passed `doctor`;
`git diff --check` passed.

### Bounded byte-exact file checkpoint capture

The next checkpoint audit found that all read errors were recorded as “missing,”
which could create an incorrect deletion entry. Capture now distinguishes an
observed ENOENT from other failures, skips non-regular paths, checks size before
reading, and reads through a nonblocking/no-follow descriptor with a strict
size-based cap. Concurrent growth causes the capture to be skipped rather than
reading unbounded data. Snapshot values are Buffers, preserving non-UTF8 bytes;
Git blob reads preserve bytes too and exclude symlink/gitlink entries.

Regular-file restoration skips a replacement symlink or special file, preventing
that path from redirecting a write into another file. Tests cover binary restore
through direct and Git capture, broken links, replacement-link target preservation,
and a real named pipe tested in a bounded subprocess. Existing creation/deletion,
size, and session-ownership regressions remain in the suite. This is best-effort
checkpointing rather than transactional workspace rollback; synchronous Git work
and full provider recovery evaluation remain audit items. The goal stays active.

Checkpoint-byte validation: full `bun run ci` passed (1,779 Bun tests plus 71 EoH
checks, 1,850 total), including all nine scripted CLI scenarios. The standalone
compiled CLI with theme assets passed `doctor`; `git diff --check` passed.

### Asynchronous Git checkpoint capture

Git snapshot, diff, and blob subprocesses now live in the focused
`persistence/checkpoints/git.ts` module. They execute asynchronously with output
limits, a 15-second per-command timeout, and cancellation propagated from tool
hooks. POSIX cancellation kills the process group. Before/after hooks await the
capture, preserving the checkpoint ordering while allowing terminal timers and
input to run. Each snapshot uses a private temporary directory for its index;
cleanup removes the index and any remaining lock file.

Asynchrony required an additional ownership invariant: snapshot tokens are bound
to their originating owner/frame. A capture that finishes after frame replacement
is discarded, and stale or foreign tokens cannot populate a new frame. After
asynchronous blob reads, capture rechecks the current frame and the first-write
rule. The direct byte capture and rewind interfaces retain their bounded behavior.

A controlled Git process waits for an event-loop timer before completing; its
regression verifies timer progress and cancellation. Real Git regressions continue
to cover changed paths and binary restoration. Additional tests reject tokens
from a cleared frame and another owner. This proves the subprocess path does not
block the event loop; it does not claim faster Git work or live-agent latency.
The broader improvement goal remains active.

Async-checkpoint validation: full `bun run ci` passed (1,781 Bun tests plus 71 EoH
checks, 1,852 total), including all nine scripted real CLI scenarios. The
standalone compiled CLI with theme assets passed `doctor`;
`git diff --check` passed.

### Full HTTP-provider goal recovery sequence

A new isolated integration regression exercises public runtime interfaces and
the configured HTTP provider adapter without replacing backend/session internals.
A scripted endpoint returns a real tool call that writes the first fixture,
then an unmet evaluator finding. The next provider request blocks; runtime
cancellation disconnects that request and pauses the goal after two attempts.
A fresh runtime restores the same session's disk checkpoint paused, resumes the
original objective, reads the first artifact, and writes the second one.

The endpoint verifies that resumed instructions contain the historical checkpoint
and that final evaluation receives the exact canonical tool-result records,
including IDs and contents. Parent-process checks independently read both fixture
files and the saved goal: achieved, original objective intact, three attempts.
The child receives an isolated HOME and environment without user API credentials;
all inference goes to the loopback server. Existing nine CLI smoke scenarios
remain unchanged. This closes the scripted full-provider recovery gap, while
live evaluator calibration and sustained-duration reliability remain unproven.
The overall modernization goal stays active.

HTTP-recovery validation: `bun run ci` passed (1,782 Bun tests plus 71 EoH checks,
1,853 total). After strengthening the disconnect and on-disk-state assertions,
the integration test and runtime typecheck passed again. `git diff --check` passed.
No production runtime code changed in this pass.

### Request-preserving context checkpoints

The context-reset audit found two sources of objective drift: only the first
2,000 request characters were retained, and later resets could select a generated
checkpoint message as their objective. Proactive hooks now anchor the latest
substantive submitted request before compaction can discard it. Ordinary
compaction retains that full request when omitted; a structured reset keeps the
request, including images, separate from its generated handoff. Generated
handoffs and bare continuation nudges are excluded from objective selection.

The generated summary limits task counts/fields, prioritizes unfinished tasks,
reports omissions, and preserves recent tool names/IDs, exit/status/error metadata,
and head/tail evidence excerpts. It labels historical data as requiring workspace
revalidation. Retaining the complete request sets a minimum context footprint;
this does not promise a fixed total size for arbitrarily large user requests or
lossless preservation of every earlier conversation detail.

Pure regressions cover repeated reset, requests beyond 2,000 characters, images,
bounded task summaries, failure metadata, and tail diagnostics. A real hook test
forces a compactor to omit the request, then triggers repeated-compaction recovery,
proving that both paths retain it. These are deterministic harness checks rather
than a live-model quality score. The broader goal remains active.

Context-checkpoint validation: full `bun run ci` passed (1,786 Bun tests plus
71 EoH checks, 1,857 total), including all nine CLI smoke scenarios and HTTP goal
recovery. The standalone compiled CLI with theme assets passed `doctor`;
`git diff --check` passed.

### Queued user constraints survive run-context recovery

The follow-up audit found that structured resets could retain the starting
request while dropping later queue-delivered constraints. Session steering and
follow-up injection now marks each delivered input with a stable provenance ID.
Proactive compaction collects only inputs after this run's anchored request and
preserves them across ordinary compaction and structured reset. Generated history
precedes these verbatim inputs, keeping later corrections in delivery order.
Different deliveries with identical text remain distinct, so A/B/A corrections
retain their final precedence; repeated recovery does not duplicate deliveries.

Regressions cover ordered repeated corrections, repeated reset, ordinary retention,
and real proactive-hook recovery. A prior request's queued constraint is excluded
from a new run's pinned inputs. This concerns current-run compaction recovery;
it does not add crash-durable storage of arbitrary queued-input provenance or
claim lossless retention of all older conversation details. The broader goal
remains active.

Queued-input validation: full `bun run ci` passed (1,787 Bun tests plus 71 EoH
checks, 1,858 total), including all nine CLI smoke scenarios and HTTP goal
recovery. The standalone compiled CLI with theme assets passed `doctor`;
`git diff --check` passed.

### Extracted todo hook policy with preserved host behavior

Todo hook assembly moved from the runtime facade into
`application/services/todo-hooks.ts`. The tracker is initialized before the hook
layer is assembled; previously callbacks captured an unassigned tracker. The
adapter now composes existing startup messages/system-prompt overrides,
post-tool diagnostics/results, tool-choice directives, and explicit stop decisions
instead of replacing those hooks.

Todo completion reminders enter steering and continue in the same run. Read-only
results no longer advance mutation nudges. Eager planning uses the current request
from the hook context rather than stale conversation history. The default tool
factory now passes through `todoEnabled`, so an explicitly disabled tool cannot
become an impossible eager requirement.

Regressions cover preserved host context/diagnostics/stop decisions, read-only
activity, in-run reminder recovery, current-question handling, and disabled tool
registration. Public CLI smoke still matches all nine outcomes. These changes
reduce facade policy code while repairing concrete composition and configuration
behavior; the broader modernization goal remains active.

Todo-policy validation: final `bun run ci` passed (1,792 Bun tests plus 71 EoH
checks, 1,863 total), including the HTTP recovery sequence. Public `eval:smoke`
matched 9/9 outcomes; report `/tmp/logician-harness-smoke-f0OdZb/smoke-report.json`.
The standalone compiled CLI with theme assets passed `doctor`;
`git diff --check` passed.
