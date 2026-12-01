# Logician modernization handoff

Updated 2026-11-10 at the user's request to write a handoff and commit progress.
The modernization goal remains **active and unfinished**.

## Follow-up runtime limits

The subsequent runtime-limit work adds bounded output capture/backpressure,
streamed artifact retention and selection, process capture budgets, workspace
artifact quotas across restored sessions, bounded background-task history,
runtime-scoped task inspection, pending-launch/finalization admission, shell
caps, stdin queue bounds, and an 8 MiB limit on ordinary file reads.
Current contracts and defaults are in Modernization Status and the first two
resource-limit entries of the evidence log. These supersede the earlier open aggregate
task/artifact-output limits below. Conversation archives, all caches, historical
temp files from earlier processes, concurrent external writers, and total RSS
remain outside those bounded owners. Neither ecosystem submodule was changed.

## Sustained follow-up observations

The 600-turn mixed workload passed in 316.309 seconds with 1,200 scripted HTTP
requests, 200 background jobs, 195 MiB of verified retained output, 15 process
cancellations, and two disk-history restores. Task history stayed at 64 records;
descriptors stayed between 17 and 21 and fell to 14 after shutdown. Cancellation
p95 was 2.63 ms. Late JS heap medians were near 30 MiB, but RSS block medians rose
160.6 → 169.0 → 175.7 MiB: profile RSS retention next rather than claim leak
freedom. Workspace disk use of 198.8 MiB mostly reflects intentional output
retention. Separate goal recovery: 200/200 checks (100 orderly, 100 SIGKILL).
Real-PTY input-to-render-write p95 at 2,500 synthetic turns: 1.42 ms.

Summary and chart: `/home/seman/.cache/logician-validation/sustained-resource-summary.json`
and `sustained-resource-observations.png`. Main report:
`logician-harness-soak-vdfX3J/soak-report.json` under the same validation directory.
The main run's scoped source hashes match. Subsequent source changes only fix
the keystroke benchmark's package command and shebang to use Bun, since Node/tsx
cannot load the current native binding. Current full CI remains 2,193 Bun + 71
EoH = 2,264 passing tests; log `sustained-resource-validation-ci.log`. Documentation
source-path check now covers 76 references / 30 pages / 886 source files.

## Scope and starting points

Improve the harness, organization, modularity, responsiveness, sandbox, Auto,
and `/goal`, informed by local pi/oh-my-pi references and primary research.
Preserve the full scope; green CI does not prove completion.

Start with [Modernization Status](docs/architecture/modernization-status.md),
[runtime design decisions](docs/architecture/modernization.md), and the
[chronological evidence log](docs/design/harness-improvements.md). Historical
entries verify the source at their recorded time, not every later change.

## Implemented checkpoint

- Reorganized runtime composition into commands, configuration, conversation,
  delegation, events, goals, lifecycle, resources, rules, and tasks. Extracted
  concrete provider, tool, evaluation, and TUI owners while preserving imports.
- Hardened provider cancellation, stream framing, bounded response diagnostics,
  streamed tool calls, retry classification, sink failures, and late callbacks.
- Improved tool caching, mutation serialization/receipts, read outcomes,
  native edit/write adapters, syntax checks, and task-store lifecycle.
- Improved sandbox policy, asynchronous detection, host behavior, process
  cancellation, output capture, exit/signal diagnostics, and direct-command
  status lifecycle. Isolation, execution, detection, and collection have owners.
- Audited Auto settings propagation and active-turn snapshots. Core settings
  share one update path; preferences remain distinct from effective policies.
- Improved goal attempt persistence, independent evaluation, evidence bounds,
  pause/save acknowledgment, cancellation, session isolation, and recovery.
  Restored goals remain paused and require explicit resume.
- Added evaluation admission and kernel cancellation/protocol handling,
  completion/wait validation, live endpoint/model lookup, consumption, and
  JSON parse-status reporting (not schema validation).
- Hardened SDK deadline validation, stalled-generation recovery, idempotent
  disposal, and two-second SIGKILL escalation. Made the real SDK transport
  test offline with an explicit tokenizer fixture.
- Extracted bash output preparation; fixed asynchronous artifact-copy fallback
  and preparation rejection that could leave a command unresolved.
- Shared passive-observer isolation across events, goals, tasks, and transcript.
  Improved TUI settings, completion freshness, Git refreshes, and cancellation.

See individual evidence-log entries for exact contracts and limitations.

## Latest verified evidence

- Follow-up aggregate resource limits: full `bun run ci` passes **2,193 Bun +
  71 EoH = 2,264 tests**, with zero failures, including static, dependency/cycle,
  and documentation gates. Source-path check: 76 references / 30 pages / 885
  source files. Log:
  `/home/seman/.cache/logician-validation/aggregate-resource-limits-final-ci.log`.
  This is the latest runtime source validation; earlier smoke/recovery/soak
  evidence below predates the runtime-limit changes.
- Full `bun run ci`: **2,166 Bun + 71 EoH = 2,237 tests**, zero failures,
  including static, dependency/cycle, and documentation gates.
  Log: `/home/seman/.cache/logician-validation/settings-audit-ci.log`.
  It covers the sandbox, Memoriam, and settings fixes. The smoke, recovery, and
  soak runs below predate those fixes.
- Source-path check: **76 references / 30 pages / 878 source files**.
  The rendered docs build was last run before the settings audit.
  Build log: `/home/seman/.cache/logician-validation/handoff-docs-build.log`.
- Current-source real-CLI smoke: **9/9 expected outcomes**, three positives,
  six controls, 29 scripted requests, no fixture request-contract errors.
  Auto continued its truncated response; Minimal stopped.
  Report: `/home/seman/.cache/logician-validation/smoke-current-d2x7Gm/smoke-report.json`.
- Goal HTTP recovery: **100/100 checks in 19.27 seconds**, 50 orderly restores
  and 50 SIGKILL/fresh-process restores.
  Log: `/home/seman/.cache/logician-validation/goal-recovery-repeat-current.log`.
- Earlier HTTP soak: 500 verified steps, 1,000 requests, nine history restores,
  matching scoped source hashes.
  Report: `/home/seman/.cache/logician-validation/soak-current-zRLxNf/logician-harness-soak-uThBw0/soak-report.json`.
  It predates subsequent sandbox/SDK/bash/transcript changes. Its scripted
  Minimal workload omits optional policies.
- The latest bounded check of `http://127.0.0.1:8080/v1/models` still refused
  connection. No new live Auto or goal-evaluator calibration was possible.

Artifacts above are local, outside Git, and may not exist on another machine.
Scripted reliability and short repeated recovery are not live quality scores,
controlled speedups, leak proofs, or long-duration goal evidence.

## Remaining work

1. Audit the full original requirements against current authoritative evidence.
   Use the status page to choose concrete work; do not shrink success to CI.
2. The settings and sandbox-capability audits are done, with fixes uncommitted
   as of 2026-11-10 (see the evidence log). Host `/run` sockets, process
   signalling, live `retain` exposure, subagent setting inheritance, integer
   limits, and live `cfg://` Legroom/Memoriam modes are fixed. Whether to hide
   the home directory, which still exposes readable files and Unix sockets, is
   an open policy decision. Ordinary host tools remain outside sandbox
   profiles. SDK close is synchronous and targets the worker child, not
   arbitrary descendants or awaited shutdown.
3. Continue organizing large modules at cohesive responsibilities. The last
   turn inspected `features/commands/slash-commands.ts` only: **no command-catalog
   edits or extraction were started**. Most of that file is metadata; avoid
   splitting it arbitrarily just to reduce line count.
4. Run representative latency and longer-duration goal recovery workloads.
5. When a model endpoint works, perform matched task-level Auto comparisons
   and evaluator calibration with independent graders and model/task/budget
   provenance, following the agent evaluation guide.
6. Preserve limits: completion JSON hints report parsing; full-output retention
   is not universally memory bounded; recovery does not prove power-loss safety
   or exactly-once external effects.

Local references: pi `ea1cfcc4c`, oh-my-pi `21f1188cf8`. Primary source links
are in the evaluation guide and evidence log. These revisions do not establish
latest upstream state or state-of-the-art task performance.

## Git and execution precautions

- Checkpoint parent: `5e23cca6` on `main`. The user authorized committing
  progress, not pushing. Root docs/package changes are included.
- **Excluded and preserved:** `ecosystem/graphician` at `65b97db` and
  `ecosystem/legroom` at `72af7ac`. Both contain extensive independent dirty
  and untracked work. Do not reset/stash/stage their pointers or commit their
  contents incidentally. Root validation used those current worktrees; clean
  clone reproducibility of their external changes is not established here.
- `.codegraph/` was absent. Recheck on resume; use CodeGraph first if present,
  otherwise `rg`. No subagents were spawned.
- No validation process remains running. Never edit source during validation
  or restart a live process solely because an observation timed out.
- `/tmp` has intermittently produced EDQUOT. Create private scratch under
  `/home/seman/.cache/logician-validation`, set `TMPDIR` for CI, and keep
  logs outside scratch. Remove only exact task-created scratch after terminal
  completion; preserve reports and user files.
- Earlier empty PID fixture failures did not establish quota as their precise
  cause: a later small write succeeded. Logs remain. Verification fixtures now
  honor `tmpdir()`; the SDK transport fixture forbids tokenizer downloads.
- Prefer `apply_patch`; shell heredocs have also hit the temporary-file quota.
  Do not clean unrelated work or historical evidence.

Session/thread: `01a1bfa2-dc25-7bd0-b1d2-a35e0abf812c`.
