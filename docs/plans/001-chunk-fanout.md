# Plan 001 — fan one request's chunks across the model pool

Status: ready for implementation — optional latency polish, not a throughput fix
Planned by: strong-model session, 2026-11-12. Measurements cited are from
[../findings.md](../findings.md).

## Context / why

`/synthesize` currently renders all of a request's chunks sequentially on a
single pool replica ([app.py:154-159](../../src/pocket_tts_adapter/app.py#L154-L159)):
the `render` closure loops `generate_audio` over the chunks inside one
`pool.run` call. A lone request therefore gets one replica's ~3.5x real-time
(100M model) while the 8-replica pool is capable of ~11.5x aggregate.

Scope of the win, honestly: the audiobook pipeline (`rust-book-converter`)
already keeps `workers.total` segment requests in flight (it reads `/health`
and uses `buffer_unordered`), so book jobs gain nothing here — the pool is
already saturated. What this buys is latency whenever fewer requests than
workers are in flight: the demo page, voice previews, and the converter's
planned regenerate-segments flow, where one segment's render drops from ~N
chunks sequential to ~N chunks parallel. It must also not disturb the
saturated case, which acceptance check 4 guards.

Chunks are independent: `generate_audio` deep-copies the voice `ModelState`
per call, so every chunk starts from the same pristine state regardless of
which replica renders it (findings §1, "Splitting externally is behaviourally
identical"). Dispatching chunks concurrently and concatenating results in
input order is therefore the same audio pipeline as today, just parallel.

Note on determinism: generation samples noise from the **global torch RNG**
(`flow_lm.py` `torch.nn.init.normal_`, temperature 0.3), so byte-identical
output across runs is already not guaranteed whenever anything else draws from
the RNG. Acceptance below is duration parity + absence of warnings + a listen,
NOT bit-exactness.

## Files to touch (and nothing else)

- `src/pocket_tts_adapter/config.py`
- `src/pocket_tts_adapter/app.py`
- `README.md` (one short paragraph documenting the new env var)

Do NOT modify anything under `c:\Users\rvanvoorhis\projects\misc\pocket-tts`
(the library), `pool.py`, or `text.py`.

## Steps

### 1. `config.py` — add the fan-out knob

Add to `Settings`, following the existing field/env-var style:

```python
# How many of a single request's chunks may render concurrently.
# 0 (the default) means "up to the whole pool". Lower it on a shared
# deployment so one long request cannot monopolise every replica.
request_parallelism: int = 0
```

Wire it in `from_env()` via `_int_env("POCKET_TTS_REQUEST_PARALLELISM", ...)`
like the other int fields.

### 2. `app.py` — dispatch chunks concurrently

Replace the `render` closure and the `pool.run(render)` call in `/synthesize`
with:

1. Chunk first, on a pooled replica (chunking needs the model's tokenizer and
   is fast — borrowing a replica briefly is fine):

   ```python
   chunks = await pool.run(lambda model: chunk_for_model(model, body.text))
   ```

2. Dispatch each chunk as its own `pool.run`, bounded by a per-request
   semaphore, and concatenate in order:

   ```python
   limit = settings.request_parallelism or pool.total
   semaphore = asyncio.Semaphore(limit)

   async def render_chunk(chunk: str) -> torch.Tensor:
       async with semaphore:
           return await pool.run(lambda model: model.generate_audio(state, chunk))

   try:
       pieces = await asyncio.gather(*(render_chunk(c) for c in chunks))
   except RuntimeError as exc:
       raise HTTPException(502, f"generation failed: {exc}") from exc
   audio = torch.cat(pieces, dim=0)
   ```

   Keep the existing comment about why chunking happens in the adapter; add a
   brief one explaining the fan-out (single request was limited to one
   replica's ~3.5x; chunks are independent, so use the pool).

   `import asyncio` will be needed in `app.py`.

Notes that are already handled — do not "fix" them:
- On the first chunk failure, `gather` propagates and pending awaits cancel;
  chunks already running on worker threads finish anyway and
  `ModelPool._run_sync` always returns the replica to the queue in `finally`,
  so no replica leaks.
- Concurrent `generate_audio` calls receive the same `state` object; each call
  deep-copies it internally before mutating anything, and concurrent reads are
  safe.

### 3. `README.md`

One short paragraph in the configuration/benchmarking area: what
`POCKET_TTS_REQUEST_PARALLELISM` does, default 0 = whole pool, set it lower
(e.g. 2) on a shared deployment.

## Acceptance checks

Precondition for any timing number (findings §3): idle machine — no leftover
pocket-tts/uvicorn processes, free RAM checked. `scripts/profile_pool.py`
prints both if in doubt.

1. **Single-request throughput.** Start the service and run the bench at
   concurrency 1:

   ```sh
   uv run pocket-tts-adapter --language english --workers 8
   uv run python scripts/bench.py --voice simon-large --levels 1 --csv fanout-bench.csv
   ```

   Expected: aggregate real-time factor ≥ 9x (baseline was ~3.5x). The 1002-char
   bench text splits into enough chunks to occupy most of the pool.

2. **The knob works.** Restart with `POCKET_TTS_REQUEST_PARALLELISM=1`, rerun
   the same bench: aggregate back to ~3.5x (sequential behaviour preserved).

3. **Output parity.** Restart the service with the default 18M model (no
   `--language` flag) and synthesize `sample-data/text.txt` once in each mode
   (`POCKET_TTS_REQUEST_PARALLELISM=1` vs `0`), same voice. Durations
   (`X-Duration-Ms`) within 5% of each other, and ~39.5s ±5% per findings §1.
   No "generation may skip words" or "without EOS" warnings in the service log
   in either mode.

4. **Aggregate unchanged under load.** `--levels 8` before/after should both
   sit near ~11.5x (fan-out redistributes work; it cannot exceed the pool
   ceiling, and must not reduce it).

5. **Listen.** Play the two `text.txt` renders from check 3; they should be
   indistinguishable in quality (word-for-word identical text, same voice;
   exact waveforms may differ per the RNG note).

## Out of scope

- Flow-LM batching, anything in the pocket-tts library.
- The long-form/job endpoint (plan 002).
- Changing chunking behaviour in `text.py`.
- Fairness scheduling beyond the semaphore.

## Risks / notes for the implementer

- If `bench.py` level-1 shows no improvement, first suspect the bench text is
  short enough to produce few chunks — check how many chunks the request
  produced (service logs or a quick print) before concluding the fan-out is
  broken.
- Do not benchmark with other heavy processes running; a loaded box produced a
  plausible-but-wrong curve once already (findings §3).

## Routing log

(Filled in by the verifying session: implementer model used, round-trips
needed, deviations, checks passed/failed.)
