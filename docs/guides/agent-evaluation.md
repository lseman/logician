---
title: Agent evaluation
description: Run executable harness checks and independently graded coding-task trials.
---

# Agent evaluation

`@logician/log-eval` separates an agent's completion claim from the resulting
workspace state. A trial passes only when the process succeeds without a timeout
or artifact-capture failure and every independent grader passes.

## Offline harness regression suite

```sh
bun run eval:smoke
```

This command launches a scripted loopback provider and the real headless
Logician CLI. It exercises provider streaming, tools, file edits, verification,
and JSONL receipts in isolated workspaces. It makes no live-model API calls.

Three positive scenarios cover calculator repair, slug implementation, and
recovery after a failed verification command. Three negative controls claim
completion while leaving a bug, adding an out-of-scope file, or changing the
fixture's tests. A fourth control hits the core turn limit and must emit a non-success
receipt. Two more controls check that length-truncated responses continue in
Auto and stop in Minimal when continuation is configured. Neither control edits
the fixture, so independent tests must still reject its completion claim.
The suite succeeds only when all positive cases pass and every
negative control is rejected for the expected reason. It also checks actual tool
counts, verification results, and complete terminal artifacts.

The command prints the temporary report location. To choose one:

```sh
bun packages/log-eval/src/smoke/run.ts /tmp/logician-harness-evaluation
```

The report labels these results `scripted-harness-reliability`. Positive trials
and negative controls are reported separately. A nine-of-nine result means nine
expected harness behaviors matched; it is not a model capability score.

## Goal recovery integration

```sh
bun test packages/log-runtime/src/__tests__/application/goal-http-recovery.test.ts
```

This isolated subprocess test uses the real configured HTTP provider adapter and
public runtime interfaces. It writes a fixture, receives an unmet evaluation,
interrupts an in-flight request, restores the goal in a new runtime, and resumes
using its saved checkpoint. It checks actual tool-result evidence, filesystem
outcomes, upstream disconnect, and the final saved objective/attempt count.
It makes no live-model calls and does not measure evaluator calibration or
sustained-duration reliability.

## Sustained HTTP harness check

```sh
bun run bench:harness-soak -- 120 250
```

The optional arguments select turns (2–1000) and scripted provider delay in
milliseconds (0–10000). The default run takes about a minute. An isolated runtime
uses a loopback HTTP provider, executes one evidence-producing tool per turn,
and checks completion and idle state after each turn. It independently checks
the resulting step journal before reporting success.

The printed temporary directory contains `soak-report.json` with request counts,
maximum serialized request size, compaction events, memory samples, file descriptor
counts where available, and event-loop lag. These measurements have no fixed
performance thresholds. Scripted delays do not measure model latency or quality;
a passing bounded run does not establish long-term memory stability or goal
recovery under prolonged use.

## Live model trials

Configure the desired provider, model, and explicit permission policy, then run:

```sh
bun run eval:live
```

For a task selection, repeated trials, and explicit artifact paths:

```sh
bun packages/log-eval/src/cli.ts run \
  packages/log-eval/corpus/baseline.json \
  --trials 3 \
  --work-root /tmp/logician-live-workspaces \
  --output outputs/agent-eval-baseline.json
```

`corpus/smoke.json` is a one-task live-model sanity check; `corpus/baseline.json`
contains bug-fix, feature, and refactor tasks. A live run uses the configured
provider and can incur its normal inference costs. Headless execution does not
approve interactive permission requests: configure rules that allow the tools
required by these trusted fixtures. Blocked core outcomes produce non-success
terminal receipts and exit codes.

The current configured local endpoint was unavailable during the 2026-11-09
implementation pass. No new live-model score is claimed. The toy baseline is
also too small to establish general coding quality; expand it with longer tasks
and held-out acceptance checks before drawing release conclusions.

## Fixtures and isolation

Validate corpus structure without executing an agent:

```sh
bun packages/log-eval/src/cli.ts validate packages/log-eval/corpus/baseline.json
```

Fixture paths are relative to the corpus file. Every CLI trial gets a fresh
workspace by default; `--workspace` overrides the **fixture source**, not the
execution directory. Provisioning preserves prior trials and source edits.
`--work-root` controls where fresh trial directories are created.

Git fixtures are exported from the recorded commit tree. Dirty and untracked
source edits do not become part of that fixture. `sha256:` fixtures are checked
against their content digest before execution. Each prepared directory gets a
clean local Git baseline. Wall-time limits terminate the subprocess group.
Token and cost limits are rejected until enforced implementations are available;
they must not silently imply a budget guarantee.

The task prompt is appended to the agent command. `{logicianEntry}` resolves to
the current TUI CLI entry point; `{logicianRoot}` resolves to the repository root.
Task and grader IDs, command arguments, timeouts, and scope limits are validated.

## Independent grading and artifacts

Command, literal file-content, file-absence, and diff-scope graders are supported.
File graders reject paths that escape through symlinks. Scope graders using
`baseRef: "HEAD"` compare host-owned snapshots taken before and immediately after
the agent, detecting untracked, ignored, committed, deleted, and mode changes.
Grader-generated files are not attributed to the agent. Runtime metadata and
dependency directories (`.git`, `.logician`, `node_modules`) are excluded; this
is evaluation evidence, not an operating-system security sandbox.

Reports keep `agentDeclaredComplete` separate from `environmentGradedPass`.
They include fixture digest, before/after file snapshots, grader digest, command,
metrics, and a best-effort settings snapshot. The terminal receipt supplies the
observed model and tool counters. A settings-file snapshot does not prove every
live setting when project or environment overrides exist.

The sibling `.artifacts` directory contains the complete emitted JSONL stdout
and a separate stderr log. In-memory previews stay bounded; they are not used as
a replacement for those full artifacts. Files are created privately and are not
overwritten by a later trial.

`replayTrial()` re-grades a post-run workspace and recorded stream without running
the agent again. Pass the saved `provenance.workspaceBefore` baseline (and, when
needed, `workspaceAfter`) for scope grading; missing baseline evidence fails that
grader. Replays are labeled separately from execution trials. They cannot prove
that a new model or harness version performed the original work.

This split between transcript, final environment state, and negative controls
follows [Anthropic's agent evaluation guidance](https://www.anthropic.com/research/demystifying-evals-for-ai-agents).
