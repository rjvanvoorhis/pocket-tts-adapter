# Efficiency roadmap

Planned 2026-11-12 against the measurements in [findings.md](findings.md).
Every number below comes from that document; nothing here is a guess.

## Constraints, restated

1. Audio quality first. Speed only counts while it costs nothing audible.
2. Overnight renders are acceptable — a 20-hour audiobook is the sizing case.
3. Configuration changes first, then adapter-only changes, then (last resort)
   changes to pocket-tts itself, because that forces a fork.
4. The measurement box is 16 cores / 31.5 GiB; ratios travel, absolutes don't.

## Where we already are

- Free-threaded CPython 3.14t, `torch.set_num_threads(1)` (set upstream),
  `--workers 8`, shared-weight replicas. Aggregate ceiling: **~11.5x real-time
  on the 100M model, ~29x on the 18M**, flat beyond 8 workers.
- Adapter-side chunking makes the 18M model safe on arbitrary prose.
- Known dead ends (measured, do not revisit): more workers, raising torch
  intra-op threads.

**The caller already saturates the pool.** The audiobook pipeline is
`rust-book-converter`, which owns the job mechanism: it segments the book
(~500-char segments), reads the pool size from `/health`, and keeps that many
`/synthesize` requests in flight (`buffer_unordered` in its
`generate_audiobook` use case, clips persisted per segment, finalized to m4b
on its side). A book job therefore already runs at the ~11.5x aggregate
ceiling, and crash-resume/partial progress is the caller's concern, not the
adapter's.gvb
matches what `generate_audio` itself does, but the streaming treatment may
sound better across thousands of audiobook joins. Also: `_hard_split` can
leave short orphan tails that render clipped; rebalancing split points toward
sentence boundaries is a possible prosody win. Both are hypotheses — A/B
listen first, implement only what's audible.

**P2 — fan a request's chunks across the pool, optional latency polish**
(→ [plans/001-chunk-fanout.md](plans/001-chunk-fanout.md)).
A `/synthesize` request renders its chunks sequentially on one replica. This
does NOT matter for book jobs — the converter already keeps the pool full —
but it leaves 3x latency on the table whenever in-flight requests number
fewer than the workers: the demo page, voice previews, and the converter's
planned regenerate-segments flow (currently a stub), where re-rendering one
segment is an interactive wait. Chunks are independent and each
`generate_audio` call deep-copies the voice state, so concurrent dispatch +
in-order concat is behaviourally the same audio pipeline as today. Zero
quality mechanism involved; small, bounded, verifiable — which also makes it
a fine routing pilot even though the win is UX latency, not throughput.

**Dropped — long-form job endpoint.** Not needed: the caller owns jobs,
chunking, persistence, and finalization; requests stay segment-sized, so the
whole-book-in-one-response memory problem never arises in practice.

## Tier 3 — pocket-tts library changes: defer, and prefer a PR to a fork

**Flow-LM batching** (~3.4x at batch 8 over the ceiling, ~40x real-time) is
the only remaining throughput lever of any kind, since the caller already
drives the pool at its ceiling — and still not worth taking now. It requires rewriting the
batch-1 generation loop (per-sequence EOS, padding, attention masking), which
is exactly the kind of change that can alter the audio, against parameter 1,
to compress a job that already fits overnight. Revisit only if demand exceeds
~4 books/night.

**The chunking bug belongs upstream as a PR, not a fork.** Over-budget chunks
only warn; proposing an error-or-split upstream fixes it for everyone and
costs us no fork. Our adapter-side fix keeps us safe meanwhile.

## Routing pilot

Plan 001 is deliberately the first Sonnet-routed implementation: concrete,
bounded, verifiable. The workflow lives in `.claude/` (`/write-plan`,
`/implement-plan`, the `plan-implementer` agent). Success = the implementer
completes the plan with acceptance checks passing and at most minor
deviations, logged in the plan's Routing log section.
