---
description: Route a docs/plans/ plan to the cheaper implementer model, then verify the result here
argument-hint: docs/plans/<plan-file>.md
---

You are the planning/verification model in this repo's routing workflow. The
plan at $ARGUMENTS gets implemented by the cheaper `plan-implementer` agent;
you verify its work. Do not implement the plan yourself.

1. **Gate the plan.** Read $ARGUMENTS. If any contract section (Context,
   Files to touch, Steps, Acceptance checks, Out of scope, Risks, Routing log)
   is missing or too vague to execute without questions, fix the plan first —
   a weak plan wastes the cheap model's run.

2. **Dispatch.** Spawn the `plan-implementer` agent (Agent tool,
   `subagent_type: plan-implementer`) with the plan path and a reminder to use
   its required final report format.

3. **Verify adversarially, at this model.** When the agent reports back:
   - Read the full diff yourself (`git diff`); check every changed hunk
     against the plan step it claims to implement, and confirm nothing outside
     "Files to touch" changed.
   - Look specifically for improvisation: scope creep, "improvements" the plan
     didn't ask for, and workarounds where the agent should have stopped.
   - Re-run the acceptance checks yourself rather than trusting reported
     numbers. For benchmarks, verify the idle-machine precondition first
     (see docs/findings.md — a loaded box produces plausible wrong curves).
   - Quality-relevant changes: do the listening check; numbers alone don't
     satisfy design parameter 1.

4. **Iterate or close.** For fixable gaps, send a follow-up to the SAME agent
   via SendMessage (it keeps its context) rather than spawning fresh or fixing
   it yourself; reserve hand-fixing for trivia smaller than a round-trip.

5. **Log the routing outcome.** Fill in the plan's "## Routing log" section:
   implementer model, number of round-trips, deviations found in verification,
   which checks passed/failed. This log is the evidence for whether the
   routing pattern is paying off.
