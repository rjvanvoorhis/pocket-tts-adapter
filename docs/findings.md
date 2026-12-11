# Findings: model choice, chunking, and throughput

Investigation notes from 2026-11-12. Covers why the distilled 18M English
model sounded worse than the 100M one, what was done about it, and how far
the adapter can be pushed on the 100M model.

Measurement box: 16 cores, 31.5 GiB RAM, Windows, free-threaded CPython
3.14t, torch 2.15.0+cpu, pocket-tts 4.0.1. The shape of the conclusions
should travel; the absolute figures will not.

---

## 1. The 18M model garbles long sentences — it's a chunking bug

### Symptom

`sample-data/text.txt` rendered with `english_18m_2026-10` turned the clause
ending "dress up for sea voyages" into repeated, degrading babble
("sea voyaaagg - expected to dress up for sea vulllyage seaseasssssssseaea").
The 100M model rendered the same text cleanly with the same voice clip.

### Root cause

pocket-tts splits text into chunks of at most `MAX_TOKEN_PER_CHUNK = 50`
tokens (`pocket_tts/default_parameters.py`), sub-splitting oversized
sentences on `,;:` only (`pocket_tts/models/text_chunking.py`). The sample
text uses ASCII hyphens as dashes — "her waist- the woolen material" — which
is not a split boundary, so one sentence came through as a **73-token
chunk**, 46% over budget. pocket-tts only logs a warning and generates it
anyway:

```
Chunk has 73 tokens (max 50), generation may skip words: 'she tore her right glove off...'
```

Both models get identical chunking (their tokenizers differ — `tokenizers`
JSON for 100M, sentencepiece for 18M — but produce the same splits here:
`[29, 47, 73, 14, 51, 16]` tokens). The difference is what each does with an
over-budget chunk:

| that 73-token chunk | audio produced | EOS |
|---|---|---|
| 100M (`english`) | 11.60s | fires cleanly |
| 18M (`english_18m_2026-10`) | **26.40s** | **never fires** |
| 18M, chunk split on the dash | 12.08s | fires cleanly |
| 18M at `eos_threshold=-4.0`, chunk unsplit | 17.28s | fires, still ~5s long |

The 18M model loses alignment mid-chunk, loops the tail, and never crosses
its EOS threshold, so generation runs to `_estimate_max_gen_len`
(`tokens / 3 + 2` seconds × 12.5 frames/s = 329 frames = 26.3s for 73
tokens) emitting garbage.

Two aggravating factors in `config/english_18m_2026-10.yaml`:

- `default_eos_threshold: -1.0`, where every 100M config uses `-4.0`. Forcing
  `-4.0` made EOS fire on the bad chunk (17.28s rather than 26.40s), so the
  strict threshold is what turns "degraded" into "runaway" — but it is not
  the trigger, and it was left alone since Kyutai tuned it.
- `replace_characters` maps en dash and em dash to commas but not the ASCII
  hyphen, so prose typed with `-` falls through that net.

Whole-file comparison, `sample-data/text.txt`:

| | audio | warnings |
|---|---|---|
| 100M baseline | 39.60s | 2 over-length chunks, no EOS failure |
| 18M baseline | **54.40s** | 2 over-length, 1 no-EOS |
| 18M after the fix | 39.52s | none |

54.40s matches the originally reported `simon-small.wav` (~53.9s).

### Fix

`src/pocket_tts_adapter/text.py`, wired into `/synthesize`. Chunk in the
adapter and never hand the model something over budget:

1. A hyphen run flanked by whitespace becomes a comma — a boundary the
   sub-splitter recognises, and what the 18M config already does for en/em
   dashes. Compound words (`well-known`) keep theirs.
2. Anything still over budget is cut on word boundaries, so arbitrary input
   (one long unpunctuated clause) can't get through either.

Splitting externally is behaviourally identical to pocket-tts's internal
loop: `generate_audio` re-runs the same splitter per chunk (a no-op once the
chunk fits) and deep-copies the voice state per chunk either way, so each
chunk starts from the same pristine state.

Result on the 18M model: 39.52s, zero warnings, EOS on every chunk, and 1.9x
faster (3.6s vs 6.8s wall) because it is no longer generating garbage.

### Takeaway

Kyutai's claim that the distilled model matches the 100M one is not false,
but it does not cover this. On in-distribution single sentences the 18M model
holds up; on over-budget chunks it collapses where the 100M model absorbs
them. The library treats that case as a warning, not an error.

---

## 2. Quality still favours the 100M model

Even with chunking fixed, the 100M model places prosodic pauses the 18M one
does not — e.g. a pause between "itchy" and "and" that breaks up an otherwise
run-on sentence. `sample-data/small-fixed.wav` and `large-fixed.wav` are the
A/B pair; `*-baseline.wav` are the same text before the chunking fix.

So the model choice is a real tradeoff, not a strict upgrade:

- **On-the-fly / weak machines** → 18M (`english_18m_2026-10`, the default).
- **Offline bulk jobs where wall-clock barely matters** → 100M (`english`).
  A 20-hour audiobook at the 100M model's ~11.5x aggregate renders in about
  1h45m, which is an overnight job either way.

---

## 3. Throughput on the 100M model

### Methodology

Two harnesses, because they answer different questions:

- **In-process sweep** — N threads, one replica each, rendering
  `sample-data/text.txt`. Isolates replica strategy and thread counts without
  HTTP overhead. See `scripts/profile_pool.py`.
- **HTTP sweep** — `scripts/bench.py` against a running service. Confirms the
  in-process result end to end.

An initial sweep was discarded: a leftover pocket-tts server was competing
for CPU, and deep-copied replicas at 24–32 workers thrashed RAM. **Check for
competing processes and free RAM before benchmarking** — at 418 MiB of
weights per deep-copied replica this box runs out of memory before it runs
out of cores.

### Replica count — scaling is flat from 8 workers

HTTP, 1002-char requests, aggregate real-time factor (seconds of audio per
wall-clock second):

| concurrency | 18M | 100M | 100M mean latency |
|---|---|---|---|
| 1 | 7.2x | 3.5x | 15.0s |
| 4 | 20.7x | 8.4x | 25.2s |
| 8 | 27.3x | **11.5x** | 36.7s |
| 12 | 29.3x | 11.7x | 50.4s |
| 16 | 29.1x | 11.0x | 70.5s |

The in-process sweep agrees and extends further: 3.6x / 6.7x / 9.8x / 11.8x /
12.4x / 11.9x / 12.3x / 12.5x at W = 1/2/4/8/12/16/24/32.

The ceiling is ~12x and it is reached at 8. Per-worker efficiency falls from
3.5x to 0.7x across the sweep. `--workers 8` stays the default for both
models: at 12 the 100M model buys 2% more throughput for 37% more latency.
Past the plateau, more replicas only add queueing.

### Shared weights — 4x less memory, no throughput cost

Generation writes only to the `ModelState` handed to it (`StatefulModule`
externalises all streaming state; `_decode_audio_worker` builds its mimi
state as a local). The module tree is read-only, so replicas can share weight
tensors instead of deep-copying them. Implemented as `_clone_sharing_weights`
in `pool.py`: seed `copy.deepcopy`'s memo with every parameter and buffer
mapped to itself.

Verified bit-identical (`torch.equal` → True, max abs diff 0.00e+00) and that
the tensors genuinely alias.

| 100M model, 8 workers | RSS | aggregate |
|---|---|---|
| deep-copied | 4.73 GiB | 11.4x |
| shared | 1.15 GiB | 11.8x |

A live 16-replica service measured **1.72 GiB** resident; sixteen deep copies
would need ~7.5 GiB, which did not fit alongside a browser and VS Code in
11.6 GiB free. The win is headroom, not speed.

### torch intra-op threads — already handled upstream, and load-bearing

pocket-tts calls `torch.set_num_threads(1)` at import
(`pocket_tts/models/tts_model.py:56`). A bare `import torch` reports 16 on
this box, which is misleading: by the time the adapter runs it is 1.

This is not incidental. The workload is one small matmul per 80ms audio
frame — far too little work to split across cores — so replicas contending
over per-replica thread pools halve throughput:

| 100M, 8 workers | aggregate |
|---|---|
| 1 thread | 11.8x |
| 2 threads | 5.0x |
| 4 threads | 5.6x |

`ModelPool.load` now warns if anything has raised it.

---

## 4. The remaining headroom is batching, not concurrency

Each replica runs the flow LM at batch 1, where it is memory-bandwidth bound
(GEMV rather than GEMM). One decode step through the 100M model's
transformer, `d_model=1024`, 6 layers:

| batch | ms/step | ms/step/sequence | vs batch 1 |
|---|---|---|---|
| 1 | 14.58 | 14.58 | 1.00x |
| 2 | 27.64 | 13.82 | 1.05x |
| 4 | 32.12 | 8.03 | 1.82x |
| 8 | 34.44 | 4.30 | **3.39x** |
| 16 | 54.49 | 3.41 | **4.28x** |
| 32 | 97.87 | 3.06 | 4.77x |

Eight sequences cost 2.4x one sequence, not 8x. Feeding queued chunks through
one forward pass as a batch is worth ~3.4x at batch 8 and ~4.3x at batch 16
over the current ~12x ceiling — roughly 40x real-time, putting that 20-hour
audiobook at ~30 minutes.

Not implemented. It needs a scheduler plus a rewrite of pocket-tts's
generation loop: `_autoregressive_generation` assumes batch 1
(`is_eos.item()`), and batching means per-sequence EOS, padding, ragged chunk
lengths, and attention masking over the padding — which carries real risk of
changing the audio. Batch 8–16 is the sweet spot; 32 adds latency for little
gain.

A cheaper, unexplored variant: a single `/synthesize` request currently
renders its chunks sequentially on one replica. Fanning one request's chunks
across the pool would cut per-request latency by up to the worker count
without touching pocket-tts internals, since chunks are independent and all
start from the same voice state. It raises a fairness question (one request
monopolising the pool), which is fine for an overnight batch job and not for
a shared service.

---

## Reproducing

```sh
# replica strategy, worker count, thread count, and batching headroom
uv run python scripts/profile_pool.py --language english --voice simon-large

# end-to-end HTTP sweep (needs a running service)
uv run pocket-tts-adapter --language english --workers 16
uv run python scripts/bench.py --voice simon-large --levels 1,4,8,12,16 --csv bench.csv
```

Check for competing processes and free RAM first; results are worthless on a
loaded box.
