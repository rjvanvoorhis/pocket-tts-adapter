# pocket-tts-adapter

A lightweight REST wrapper around [pocket-tts](https://github.com/kyutai-labs/pocket-tts)
exposing a voice catalog and text-to-speech synthesis, scaled across a pool
of model replicas so more than one request can render at a time.

One running instance loads two models by default -- a "fast" tier (the
distilled 18M model) and a "quality" tier (the 100M model) -- and
`POST /synthesize` picks between them per request with a `model` field. Pass
`--language` to force single-model mode instead (see Configuration below).

`docs/findings.md` has the investigation behind the choices here: why the
distilled 18M model garbles long sentences, how the two models compare on
quality and throughput, and where the remaining performance headroom is.

## Run

```sh
uv run pocket-tts-adapter
```

Defaults to `--fast-language english_18m_2026-10 --quality-language english
--workers 8` (see Configuration below to override) -- that's two 8-replica
pools loaded at startup, one per tier. The project is pinned to free-threaded
Python
(`.python-version` = `3.14t`): with the GIL, replica threads serialize on
Python dispatch between the small model's tiny torch ops and aggregate
throughput *falls* as workers are added (measured: 5.7x real-time at 1 worker
dropping to 3.9x at 4). Free-threaded, the same pool keeps scaling through 12
workers (~29x aggregate, see Benchmarking below) but per-request latency
grows faster than throughput past 8 (mean latency 13.1s at 8 workers vs.
18.5s at 12, for ~8% more aggregate throughput) — 8 is the chosen default as
the better throughput/latency tradeoff, not the raw aggregate-throughput peak.
`uv sync`/`uv run` builds `safetensors` from source on 3.14t (it only ships
abi3 wheels, which free-threaded builds can't load), so a Rust toolchain is
needed once; every other dependency has free-threaded wheels.

Do not install `pocket-tts[quantize]` (torchao) on Windows: without triton,
torchao's int8 kernels are the slow path (~7x slower than fp32 here), and
pocket-tts prefers torchao over the `torch.ao` FBGEMM fallback whenever it's
importable. Plain `--quantize` (FBGEMM) measures roughly at parity with fp32
on free-threaded Python — benchmark before adopting it.

Then open `http://localhost:8000/demo` to clone a voice from an audio clip
and generate speech with it, or use the API directly.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{"status": "ok", "language": "...", "workers": {"total": N, "busy": k}, "models": {"fast": {"language": ..., "model_key": ..., "workers": {...}}, "quality": {...}}, "cluster": {...}}`. Top-level `language`/`workers` describe the fast tier, kept for backward compatibility. `busy` counts that tier's segments being rendered, by this machine or a member; with clustering on, `total` is the advertised capacity rather than a replica count (see [Cluster](#cluster)). |
| `GET /voices` | `{"voices": [{"id": "alba", "source": "builtin"}, ...]}` |
| `POST /voices` | multipart: `audio` file (<30s, truncated if longer) + optional `id` + optional `model` form field (`fast` \| `quality` \| `all`, default `all`) choosing which model(s) the voice is cloned for. `201` `{"id": "...", "source": "cloned", "models": ["english_18m_2026-10", "english"]}`; a voice cloned for one model is only usable on that tier until re-uploaded. |
| `DELETE /voices/{id}` | Removes a cloned voice (every model's bucket file, plus the saved source audio). Built-in voices can't be deleted. |
| `POST /synthesize` | `{"text": "...", "voice": "...", "model": "fast"}` → WAV body, `X-Duration-Ms` header. `model` is `"fast"` (default) or `"quality"`. |
| `GET /demo` | A single-page UI for cloning voices and generating audio. |

## Configuration

Environment variables (CLI flags of the same name override them):

| Variable | Default | Meaning |
|---|---|---|
| `POCKET_TTS_HOST` | `0.0.0.0` | Bind host |
| `POCKET_TTS_PORT` | `8000` | Bind port |
| `POCKET_TTS_LANGUAGE` | unset | Forces single-model mode: loads only this language and both tiers alias to it, instead of loading `POCKET_TTS_FAST_LANGUAGE` and `POCKET_TTS_QUALITY_LANGUAGE` separately. This is the pre-tiering behavior, and what the bench commands below use. |
| `POCKET_TTS_FAST_LANGUAGE` | `english_18m_2026-10` | Model language for the `"fast"` tier (ignored in single-model mode) |
| `POCKET_TTS_QUALITY_LANGUAGE` | `english` | Model language for the `"quality"` tier (ignored in single-model mode) |
| `POCKET_TTS_CONFIG` | unset | Path to a custom model config YAML, instead of `--language`. Also forces single-model mode. |
| `POCKET_TTS_QUANTIZE` | `0` | Set to `1` for int8 quantization |
| `POCKET_TTS_WORKERS` | `8` | How many model replicas to run concurrently, per tier (two tiers means two pools of this size by default) |
| `POCKET_TTS_VOICES_DIR` | `./data/voices` | Where cloned voice `.safetensors` files are persisted, bucketed per model: `voices_dir/<model_key>/<id>.safetensors`, plus the uploaded source audio at `voices_dir/_sources/<id><suffix>` |
| `POCKET_TTS_VOICE_CACHE_SIZE` | `8` | How many decoded voice states to keep warm in memory |

A cloned voice's state is shaped by the model that derived it, so it can't be
reused across models with different tokenizers/dimensions -- that's why
voices are stored per model key (the loaded language, or the config file's
stem for a custom `--config`) rather than one flat file per voice.
`POST /voices` derives and saves a state for every selected model (every
currently-loaded model by default, or just one tier via the `model` form
field), so a new voice works on every tier it was cloned for right away.

**Legacy migration.** Older versions stored cloned voices as a flat
`voices_dir/<id>.safetensors` with no record of which model made them. On
startup any such file is moved into the fast tier's bucket (the old default
model was the 18M one) with a warning logged naming the file. If a voice was
actually cloned under a different model (e.g. a service previously run with
`--language english`), move its file into that model's bucket by hand after
the warning tells you where it landed.

## Cluster

Other machines can join a running service to add throughput, and leave again at
any time. The caller keeps talking to one adapter.

The **coordinator** is the normal service with `POCKET_TTS_CLUSTER_PORT` set.
Every `/synthesize` goes into one queue, which its own replicas and the members
both take from, first free first. Members are reached on that second port,
with a shared token; the API stays on its own port, which can remain loopback
only.

A **member** (`POCKET_TTS_JOIN` set) starts no HTTP server. Each of its
replicas long-polls the coordinator for a segment, renders it and posts the WAV
back, so the member only needs to be able to reach the coordinator, not the
other way round. Cloned voices are downloaded from the coordinator and matched
by hash; a member never uses its own `voices_dir`.

A member that crashes, sleeps or fails a render doesn't fail the request: the
segment is queued again, and after a render error (or three losses) only the
coordinator's own replicas will take it. Restarting the coordinator still fails
whatever it was rendering; members rejoin by themselves.

**Every machine must run the same commit**, with the same model languages and
quantize setting. A member that differs is refused at join.

| Variable | Default | Set on | Meaning |
|---|---|---|---|
| `POCKET_TTS_CLUSTER_PORT` | unset | coordinator | Accept members on this port. Unset: clustering off |
| `POCKET_TTS_CLUSTER_HOST` | `0.0.0.0` | coordinator | Bind host of the member API |
| `POCKET_TTS_CLUSTER_CAPACITY` | `32` | coordinator | `workers.total` advertised per tier while clustering is on. Callers may read it once per job, so it is fixed and leaves room for members that join later; the excess waits in the queue |
| `POCKET_TTS_JOIN` | unset | member | The coordinator's member URL |
| `POCKET_TTS_MEMBER_NAME` | hostname | member | Name shown in `/health` |
| `POCKET_TTS_MEMBER_CACHE_DIR` | `./data/member-voices` | member | Where downloaded voice files are kept |
| `POCKET_TTS_CLUSTER_TOKEN` | unset | both | Shared secret, at least 16 characters. Environment only; there is no flag |

Each has a flag of the same name (`--cluster-port`, `--join`, and so on) except
the token. `--cluster-port` and `--join` can't be combined, and neither works
with `--config`.

The token crosses the LAN in plain HTTP, so **never expose the member port to
the internet**.

### Starting a member

```sh
# cluster.env (git-ignored):
#   POCKET_TTS_JOIN=http://192.168.0.200:8001
#   POCKET_TTS_CLUSTER_TOKEN=...
#   POCKET_TTS_WORKERS=4
uv run --env-file cluster.env pocket-tts-adapter
```

### How many workers

Too many workers make a machine slower, and the best number differs between
machines, so measure it on each one before it joins:

```sh
uv run python scripts/tune_workers.py
```

It takes roughly 5 to 10 minutes, needs no server or token, and prints the
`POCKET_TTS_WORKERS` line to put in `cluster.env`. Run it with nothing else
heavy running. It tunes for the quality model; pass `--model fast` for the
other one. Measured best on the quality model: 5 on a 6-core Ryzen 5 3600
(5.8x, against 4.6x with the default 8), 4 on an 8-core i7-10870H laptop.

### Leaving

Press Ctrl-C once (or send SIGTERM): the member takes no more work, finishes
the segments it has, and exits. Press it again to leave now; its segments go
back into the queue at once. A member that just disappears is dropped after 20
seconds. A member also leaves by itself, with exit code 1, after 5 renders in a
row fail.

### Reading `/health`

```json
"cluster": {"enabled": true, "local_slots": 4, "queued": {"fast": 0, "quality": 28},
  "members": [{"name": "workstation", "slots": 4, "busy": 4, "completed": 120,
               "last_seen_s": 1.2, "draining": false}]}
```

`local_slots` and `slots` are replicas per tier. `queued` is segments waiting
for a free replica. For each member, `busy` is the segments it holds,
`completed` the ones it has delivered, `last_seen_s` the time since its last
heartbeat, and `draining` means it is leaving.

`scripts/cluster_check.py` checks all of this end to end with real processes on
`127.0.0.1`; the queue itself is covered by
`uv run python -m unittest discover -s tests -v`.

## Benchmarking

`scripts/bench.py` measures throughput against a *running* service: it sweeps
concurrency levels, firing that many `/synthesize` requests at once per
level, and reports aggregate real-time factor (seconds of audio per
wall-clock second) so the scaling knee is visible in one run. Start the
service with `--workers` at least as high as the largest level — a level of
`c` keeps exactly `c` replicas busy, so one server run covers the whole
worker sweep:

```sh
uv run pocket-tts-adapter --language english_18m_2026-10 --workers 16
uv run python scripts/bench.py --csv bench.csv
```

Comparing configurations that change the loaded model (`--quantize`, a
different `--language`) needs a server restart per configuration; `--csv`
appends so runs can be collected across restarts.

`scripts/profile_pool.py` measures the same pool in-process instead, which
covers what the service can't be configured into -- deep-copied against
shared replicas, raised torch thread counts, flow-LM batch sizes -- without a
restart per data point.

### Choosing a model

The 18M model is the default because it is ~2.5x the throughput, but it is
meaningfully worse at prosody — it runs clauses together where the 100M model
places a pause (and see `text.py` for how much less it forgives an oversized
chunk). For an offline job where wall-clock hardly matters — rendering an
audiobook overnight — prefer `--language english`.

Measured on this 16-core box, 1002-char requests, aggregate real-time factor:

| concurrency | 18M | 100M |
|---|---|---|
| 1 | 7.2x | 3.5x |
| 4 | 20.7x | 8.4x |
| 8 | 27.3x | 11.5x |
| 12 | 29.3x | 11.7x |
| 16 | 29.1x | 11.0x |

Both plateau at 8–12 workers and neither gains past 12, so `--workers 8`
remains the default for either: at 12 the 100M model buys 2% more throughput
for 37% more latency (50.4s mean vs 36.7s). Past the plateau more replicas
only add queueing. At 11.5x, 20 hours of audiobook renders in about 1h45m.

Two things that look like tuning knobs but aren't:

- **torch intra-op threads.** pocket-tts sets `torch.set_num_threads(1)` when
  imported, and that is load-bearing, not incidental: this workload is one
  small matmul per 80ms audio frame, far too little to split across cores,
  so replicas contending over per-replica thread pools halve throughput
  (100M model, 8 workers: 11.8x at one thread, 5.0x at two, 5.6x at four).
  `ModelPool.load` warns if anything has raised it.
- **More replicas.** Scaling is already flat at 8; the ceiling is ~12x and
  per-worker efficiency falls from 3.5x to 0.7x across the sweep.

The remaining headroom is *batching*, not concurrency. A replica runs the
flow LM at batch 1, where it is memory-bandwidth bound: one decode step costs
14.6ms at batch 1 but only 34.4ms at batch 8 (4.3ms per sequence) and 54.5ms
at batch 16 (3.4ms per sequence). Feeding queued chunks through one forward
pass as a batch is worth ~3.4x at batch 8 and ~4.3x at batch 16 over the
current ceiling. It needs a real scheduler and a rewrite of pocket-tts's
generation loop (per-sequence EOS, padding, ragged chunk lengths), so it is
not done here.

## Design notes

- A `TTSModel` instance isn't thread-safe, so throughput beyond one request
  at a time comes from running several independent replicas (`ModelPool`),
  not from a lock around a single model. Replicas *share* their weight
  tensors (`_clone_sharing_weights`): generation writes only to the
  `ModelState` handed to it, so the module tree is read-only and one set of
  weights serves the whole pool. A 16-replica 100M-model pool holds 1.72 GiB
  resident instead of the ~7.5 GiB sixteen deep copies would need, for
  bit-identical output and no throughput cost.
- Voice states (the expensive-to-compute per-voice conditioning) are cached
  once and shared across every replica, since they're just tensors derived
  from the (identical, shared) model weights — not tied to a particular
  replica.
- Cloned voices are indexed purely from `<model_key>/<id>.safetensors` files
  under `POCKET_TTS_VOICES_DIR`; there's no database, so the service is
  restart-safe by rescanning that directory on startup.
- `/synthesize` is buffered (not streamed): it waits for the full utterance,
  then returns the WAV plus an exact `X-Duration-Ms` header computed from the
  sample count — simpler for callers than parsing a WAV header or re-probing
  the file afterward.
- Text is chunked by the adapter (`text.py`) before it reaches
  `generate_audio`. pocket-tts only *warns* when a chunk exceeds its 50-token
  budget and generates it anyway; the 18M model loses alignment on one, never
  emits EOS and runs to the generation cap, so the request comes back with
  seconds of garble appended (54.4s of audio for `sample-data/text.txt`
  against the 100M model's 39.6s, which absorbs the same oversized chunk).
  Hyphens used as dashes become commas — a boundary pocket-tts's sub-splitter
  recognises, and what the 18M config already does for en/em dashes — and
  anything still over budget is cut on word boundaries. Chunked, the 18M
  model renders the same text in 39.5s with no warnings and ~1.9x faster.
