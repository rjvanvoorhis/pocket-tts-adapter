---
description: Author a Sonnet-ready implementation plan in docs/plans/ (run from a strong-model session)
argument-hint: <short-name of the change>
---

You are the planning half of this repo's model-routing workflow: strong model
plans and verifies, a weaker model implements. Write a plan for: $ARGUMENTS

First investigate until nothing in the plan would require the implementer to
re-derive anything: read the actual code paths, check `docs/findings.md` for
measured numbers and known dead ends, and verify any claim about library
behaviour against the pocket-tts source rather than assumption.

Then write `docs/plans/NNN-<short-name>.md` (next free number) with exactly
these sections — this is the contract the `plan-implementer` agent and
`/implement-plan` rely on:

- **Context / why** — the problem, the measured numbers motivating it, and any
  non-obvious facts the implementer must not rediscover (cite findings.md).
- **Files to touch (and nothing else)** — exact paths, plus an explicit list
  of what must NOT be modified.
- **Steps** — ordered and concrete; include code sketches where the behaviour
  is load-bearing, and "already handled, do not fix" notes for anything an
  implementer might be tempted to improvise around.
- **Acceptance checks** — exact commands and expected results, including
  preconditions (idle machine for benchmarks). Quality-relevant changes need a
  listening check, not just numbers.
- **Out of scope** — the adjacent work the implementer must not start.
- **Risks / notes for the implementer** — likely failure modes and what to
  check before concluding the approach is broken.
- **Routing log** — empty section, filled in at verification time.

A good test: could a competent engineer with no context on this repo execute
the plan without asking you anything? If not, the plan is not done.
