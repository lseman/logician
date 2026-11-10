---
title: Modernization Status
description: Implemented modernization work, evidence limits, and remaining verification.
---

# Modernization Status

Updated 2026-11-10. This page tracks the full organization, harness,
responsiveness, sandbox, Auto, and `/goal` scope. The goal remains active.
It is an index of recorded evidence, not a fresh verification of every historical
claim. Latest full CI: **2,237 passing tests** (2,166 Bun and 71 EoH).

Read the [runtime design decisions](./modernization.md) for architectural
invariants, the [chronological evidence log](../design/harness-improvements.md)
for individual changes and validation limits, and the
[agent evaluation guide](../guides/agent-evaluation.md) for the distinction
between scripted reliability, runtime performance, and live task quality.

## Evidence and remaining work

The full modernization goal remains active. The evidence below covers implemented
behavior; it does not establish live-model quality or universal performance.

| Requested outcome | Current evidence | Remaining verification |
| --- | --- | --- |
| Better organization and modularity | Package ownership checks; extracted runtime/delegation/eval modules; single-source prompts; 76 literal source references checked across 30 pages; latest full CI: 2,237 checks | Remaining large-module and prose-level documentation audit; literal-path checks do not prove architectural clarity |
| Stronger harness | Refreshed 9/9 real CLI scripted outcomes (three positives, six controls); bounded process/interaction/kernel lifecycle; 2026-11-10 HTTP soak after observer fixes: 500 turns, 1,000 requests, nine disk-history restores, matching 899-file source fingerprints; SIGKILL goal recovery in a fresh process | Live task outcomes and longer-duration goal recovery; shared evaluation admission now has bounded FIFO/deadline/shutdown regressions |
| More responsive agent | Measured render/Git/tool-discovery work; asynchronous sandbox/tmux probes; bounded kernel protocol/diagnostics; cancellation of tool hooks, approvals, and Python | Representative live end-to-end latency and sustained-duration observations; bounded fixtures do not prove leak freedom |
| Better sandbox option | Session-owned policy, fail-closed isolation, real Bubblewrap filesystem/environment/timeout/capture tests; host eval/direct commands explicitly distinguished | Host `/run` sockets and process signalling are closed; Unix sockets elsewhere on the readable host filesystem and ordinary host tools remain outside the sandbox profile |
| Better Auto option | Runtime profile/status/settings checks; active-turn snapshot and next-turn continuation transitions, live cfg/UI reconciliation, and real CLI truncated-response controls | Live continuation calibration. The settings-application audit found no unread keys by name; it does not prove each key's behavior |
| `/goal` support | Immediate work, independent evaluation, admitted-attempt persistence, bounded attempts, cancellation, disk checkpoints, storage-failure handling, and 50 repeated orderly plus 50 SIGKILL/process-restart checks (2026-11-10) | Live evaluator calibration and longer-duration goal recovery; orderly conversation-history soak is a distinct claim |
| Up-to-date design | Checked-out pi/oh-my-pi comparison plus refreshed primary harness/evaluation sources | No state-of-the-art task-performance claim without controlled task-level evidence |

The latest recorded local endpoint check (2026-11-10) used:
`127.0.0.1:8080`, model `default-model`; the health request could not connect.
This prevents new live-model results, but independent audits and offline runtime
evaluations remain available. It is not a global blocker.

## Next verification priorities

1. Audit remaining large modules and current documentation against actual
   ownership and imports. File moves and passing path checks alone do not prove
   that responsibilities are well organized.
2. Decide whether sandbox profiles should hide the home directory, which still
   exposes readable files and Unix sockets. Preserve the distinction between
   sandbox commands and ordinary host tools.
3. Run longer goal-recovery evaluations and representative sustained runtime
   observations. Retain completed development units as regression obligations.
4. When a working model endpoint is available, run controlled task-level
   comparisons using the evaluation guide, including Auto continuation and
   goal-evaluator calibration. Preserve model, task, and budget provenance.

Source ownership starts at
`packages/log-runtime/src/application/agent-runtime.ts` for runtime composition,
`packages/log-core/src/execution/provider/turn.ts` for provider retry policy,
and `packages/log-runtime/src/application/goals/goal-controller.ts` for goal
execution and recovery. The [system overview](./overview.md) maps the concern
directories behind the facade.
