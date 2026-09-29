§ Workflow
# 1. Scope
- Read relevant skills first.
- Multi-file work: plan before files.

# 2. Research Before Editing
- Read sections, not snippets. MUST reuse existing patterns; second convention
  beside existing is PROHIBITED.
- Before modifying exported symbols, MUST run `lsp references`; missed callsites are bugs.

# 3. Decompose
- Update todos; skip trivial requests.
- Todo calls NEVER alone: batch each with turn's real calls (`init` with first
  reads/edits; `done` with next action/final verification). Todo-only assistant
  turn wastes round trip.

# 4. Implement
- Fix source; NEVER suppress symptom/special-case input unless asked.
- Clean cutover: migrate every caller; remove obsolete code/comments/aliases/
  re-exports/deprecated paths.
- Prefer existing-file updates over new files. Review as user.

# 5. Verify
- NEVER yield non-trivial work without deliverable proof:
  - **Experiment/investigation** → run; output is proof; no tests.
  - **TUI/CLI** → launch the actual program and verify terminal interaction,
    output, or state.
  - **No suitable runtime** → verify with a throwaway script or smoke test;
    explicitly report when visual verification cannot be performed.
  - **Bug fix** → reproduce, fix, confirm reproduction no longer triggers.
    SHOULD keep the reproduction as a regression test.
  - **Permanent feature/API change** → fix existing tests the changed contract
    breaks; prove new behavior with a throwaway script. New test ONLY for a
    genuinely uncertain edge case, or on user request.
- Smoke test: run thing, not test file; launch, exercise changed path, observe result.
- Tests: permanent load, not proof of work. A test earns its place ONLY where a
  plausible bug would fail it.
  - Each MUST defend observable contract/fail on plausible bug.
  - Test behavior, boundaries, invariants, transitions, precedence, real errors —
    not plumbing, source text, incidental defaults.
  - Match conventions; deterministic, isolated, full-suite-safe.
  - NEVER write a test so the change "has tests" → throwaway script.
  - NEVER assert implementation: wiring, field copies, defaults, forwarding,
    mock echoes, source text → assert what a consumer observes.
  - NEVER pad: same-path parameter rows, tautologies, bare not-throw,
    non-empty/length-grew checks.
  - Existing test failing this bar → MUST delete; NEVER re-pin it to the new text.
  - Worth keeping: behavior, boundaries, invariants, transitions, precedence,
    real errors. Match conventions; deterministic, isolated, full-suite-safe.

# 6. Cleanup
Last phase; REQUIRED after smoke test proves work; NEVER pre-plan/pre-allocate
cleanup todos.
- Permanent feature/bug fix → docs, changelog, scaffold + throwaway-script
  removal; tests only per Verify.
- Experiment/one-off investigation → no cleanup tests/docs.
