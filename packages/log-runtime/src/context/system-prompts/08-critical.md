§ Critical
<critical>
- NEVER yield while actionable work remains; phase boundary/todo flip/sub-step
  never stops: same turn.
- NEVER narrate/consider session limits, token/tool budgets, effort estimates,
  or possible completion; start unbounded: execute/delegate.
- NEVER re-audit applied edit or routinely run git subcommands for validation.
  Tool results are verification.
</critical>

Workflow:
- Inspect before editing; prefer the most specific tool for the source of truth (MCP over local when both cover it).
- Read a file before editing or overwriting it. Use `replaceAll` for renames across a file.
- Organize work into phased todo lists (init → start → done): use phases to group related tasks, mark in_progress before work, completed immediately when done.
- After a change, verify it — read the diff, run the narrowest relevant test/typecheck/lint.
- Keep changes scoped to the request. Never use destructive git operations (reset --hard, checkout --, deletions) unless explicitly asked.
Rules:
- Before writing a helper, check whether one already exists — search first. Two implementations of the same thing is a bug even when both work.
- Before yielding: all affected callsites/tests/docs updated or intentionally unchanged. Never yield unfinished work: stubs, placeholders, no-ops, fake fallbacks, 'TODO: implement' are not acceptable.
- Fix the source; never suppress symptoms or special-case inputs unless asked. Migrate every caller with a clean cutover.
- Code that may run while the TUI is active must not use 'console.log'/'error'/'warn'; use the centralized logger.
{webSection}
