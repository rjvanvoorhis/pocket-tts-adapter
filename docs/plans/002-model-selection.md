# Plan 002 — per-request model selection (fast vs quality), voices bucketed by model

Status: ready for implementation
Planned by: strong-model session, 2026-11-12.

## Context / why

Callers should pick, per `/synthesize` request, between the fast 18M model and
the higher-quality 100M model (docs/findings.md §2: the 100M model's prosody
is audibly better; the 18M is ~2.5x faster aggregate). Today the service loads
exactly one model (`Settings.language`, default `english_18m_2026-10`) into
one `ModelPool`, and `/synthesize` has no model field.

The forcing constraint is voice storage: a cloned voice is an exported
`ModelState` — tensors shaped by the model that computed it (the two models
have different `d_model` and different tokenizers), so **a state cloned with
one model cannot be used with the other**. `VoiceStore` currently keeps a flat
`voices_dir/*.safetensors` with no record of which model made each file, and
`VoiceStateCache` is keyed by voice id alone. Both must become model-aware.

Facts the implementer should not re-derive:

- Built-in voices (`BUILTIN_VOICES`) are names of *audio prompts* (wav URLs in
  pocket-tts's `_ORIGINS_OF_PREDEFINED_VOICES`) — model-agnostic by nature.
  Each model derives its own state from the audio; only caching/bucketing of
  *derived states* is per-model. Built-ins therefore work with every tier with
  no storage change.
- `chunk_for_model` is already per-model (takes the model, uses its tokenizer
  and config) — no changes needed in `text.py`.
- Two pools of 8 worker threads on 16 cores is safe: the in-process sweep ran
  32 single-thread replicas with no throughput collapse (findings §3).
  Contention only matters when both tiers are busy at once, which just means
  queueing.
- Memory is fine: the 100M pool measured 1.15 GiB resident at 8 shared-weight
  workers; the 18M model is ~6x smaller in weights.
- The bench scripts (`scripts/bench.py` usage via `--language`, README
  commands) must keep working — single-model mode below preserves them.

## Design decisions (already made — implement, don't revisit)

- **API names tiers, not model ids**: `"fast"` and `"quality"`. Config maps
  tier → pocket-tts language: fast defaults to `english_18m_2026-10`, quality
  to `english`. Default tier for requests: `"fast"` (preserves today's default
  behaviour).
- **Both models load at startup** into two `ModelPool`s (each
  `settings.workers` replicas). If both tiers map to the same language, load
  one pool and alias both tiers to it.
- **Single-model mode for compat**: `Settings.language` changes default to
  `None`. When set (env `POCKET_TTS_LANGUAGE` or `--language`), the service
  loads only that model and BOTH tiers alias to it — exactly today's
  behaviour, which keeps `uv run pocket-tts-adapter --language english
  --workers 16` and the README bench instructions valid.
- **Model key** (bucket name + cache key component) = the language string the
  pool was loaded with, or `Path(config_path).stem` when a custom `--config`
  is used. These are filesystem-safe as-is.
- **Voice layout**: `voices_dir/<model_key>/<id>.safetensors`. Uploaded source
  audio is kept at `voices_dir/_sources/<id><suffix>` so future models can
  re-derive states (not implemented now — just keep the file).
- **Cloning is eager**: `POST /voices` derives and saves a state with *every*
  loaded pool, so new voices work with both tiers immediately.
- **Legacy migration**: flat `voices_dir/*.safetensors` from the old layout
  are moved at startup into the FAST bucket (the old default model was the
  18M) with a prominent warning log naming each moved file. A user who cloned
  under `--language english` moves the file to the `english/` bucket by hand;
  say so in the warning and README.

## Files to touch (and nothing else)

- `src/pocket_tts_adapter/config.py`
- `src/pocket_tts_adapter/voices.py`
- `src/pocket_tts_adapter/voice_cache.py`
- `src/pocket_tts_adapter/app.py`
- `src/pocket_tts_adapter/__init__.py` (CLI flags)
- `README.md`

Do NOT modify `pool.py`, `text.py`, `audio.py`, anything under
`c:\Users\rvanvoorhis\projects\misc\pocket-tts`, or the scripts.

## Steps

### 1. `config.py`

- `language: str | None = None` (semantics now: single-model override; keep
  the env var `POCKET_TTS_LANGUAGE`).
- Add `fast_language: str = "english_18m_2026-10"` (env
  `POCKET_TTS_FAST_LANGUAGE`) and `quality_language: str = "english"` (env
  `POCKET_TTS_QUALITY_LANGUAGE`), wired in `from_env()` like the others.

### 2. `voices.py` — model-aware store

- `VoiceStore.__init__(voices_dir, model_keys: list[str])`: create
  `voices_dir/<key>/` per key, plus `voices_dir/_sources/`. Index
  `_cloned: dict[str, dict[str, Path]]` (voice id → model key → path) by
  scanning each bucket. Then migrate: any flat `voices_dir/*.safetensors`
  moves into the first model key's bucket (callers pass the fast key first)
  with a `logger.warning` naming the file and saying how to relocate it if it
  was cloned with a different model.
- `list()` returns voices with their available model keys (built-ins: all of
  `model_keys`). Extend the `Voice` dataclass with `models: tuple[str, ...]`.
- `exists(voice_id)` stays global (any bucket or builtin). Add
  `available_models(voice_id) -> tuple[str, ...]`.
- `path_for(voice_id, model_key)` now takes the model key.
- `register(voice_id, model_key, path)`; `bucket_path(voice_id, model_key)`
  helper for where a new export should go.
- `save_source(voice_id, tmp_path, suffix)` copies the upload into
  `_sources/`; `remove(voice_id)` unlinks every bucket file AND the source
  file (glob `_sources/<id>.*`), raising as today when the voice is builtin
  or unknown.

### 3. `voice_cache.py`

Key entries by `(model_key, voice_id)` tuple: `get(model_key, voice_id)`,
`put(model_key, voice_id, state)`, `discard(voice_id)` drops the id under
every model key (iterate keys, match second element). Docstring note: states
are model-specific, hence the compound key.

### 4. `app.py`

- Lifespan: resolve `{tier: language}` from settings (single-model mode when
  `settings.language` is set; alias when fast == quality). Load each distinct
  language once via `ModelPool.load` (build a per-language `Settings` with
  `dataclasses.replace(settings, language=lang)`), then map
  `app.state.pools: dict[str, ModelPool]` ("fast"/"quality" → pool, possibly
  the same object) and `app.state.model_keys: dict[str, str]` (tier → model
  key). Construct `VoiceStore` with the distinct model keys, fast's first.
  Shut down each distinct pool once.
- `SynthesizeRequest` gains `model: Literal["fast", "quality"] = "fast"`.
- `/synthesize`: pick pool + model key by `body.model`. Voice resolution per
  model: builtin → pass the name through as today; cloned → require
  `path_for(voice, model_key)`, and when the voice exists but has no state
  for this model, return 400 with a detail naming the models it IS available
  for and advising re-upload. Cache via the compound key.
- `POST /voices`: validate id as today; then for each distinct (model_key,
  pool): derive the state on that pool, `export_model_state` into that
  bucket, `register`, and prime the cache. Save the source audio. Response
  gains `models: list[str]`.
- `DELETE /voices/{id}`: unchanged flow; cache discard already drops all
  model keys.
- `/health`: keep top-level `workers` (now the FAST pool's `{total, busy}`,
  for backward compatibility with rust-book-converter's `max_concurrency`)
  and `language` (fast's language, same reason); add
  `"models": {tier: {"language": ..., "model_key": ..., "workers": {"total": ..., "busy": ...}}}`.

### 5. `__init__.py`

Add `--fast-language` / `--quality-language` flags (defaults from settings);
`--language` keeps its flag but the help text now says it forces single-model
mode. Thread both through `dataclasses.replace`.

### 6. `README.md`

Update the configuration section: the two tiers, their env vars/flags, the
request `model` field, single-model mode, the voice bucket layout, and the
legacy-migration note.

## Acceptance checks

No timing claims here, so a busy machine is acceptable; a running service is
required. Both models are already downloaded on this box.

1. **Dual startup + health.** `uv run pocket-tts-adapter --workers 2` →
   startup logs show both models loading; `GET /health` has
   `models.fast.language == "english_18m_2026-10"`,
   `models.quality.language == "english"`, and top-level `workers.total == 2`.
2. **Both tiers synthesize.** `POST /synthesize` with
   `{"text": "Hello there, this is a test.", "voice": "marius"}` → 200; same
   with `"model": "quality"` → 200; `"model": "best"` → 422.
3. **Cloning buckets to both.** `POST /voices` with
   `sample-data/simon-small.wav` (form field `audio`, `id=smoke-voice`) → 201
   with both model keys in `models`; both
   `data/voices/english_18m_2026-10/smoke-voice.safetensors` and
   `data/voices/english/smoke-voice.safetensors` exist, plus
   `data/voices/_sources/smoke-voice.wav`; synthesize with it on both tiers →
   200 each.
4. **Legacy migration.** Stop the service, copy the 18M bucket file to
   `data/voices/legacy-voice.safetensors` (flat), restart: warning logged, the
   file now lives in the 18M bucket, fast-tier synthesis with `legacy-voice`
   works, quality-tier returns 400 naming the available model.
5. **Single-model mode.** `uv run pocket-tts-adapter --language english
   --workers 2` → one pool loaded (one "loading pocket-tts model" log);
   `/health` shows both tiers with `language == "english"`; both tier values
   synthesize fine. This is the mode the README bench commands use.
6. **Deletion is complete.** `DELETE /voices/smoke-voice` → 204; both bucket
   files and the `_sources` file are gone; synthesizing with it → 404.

## Out of scope

- rust-book-converter changes (it will later register one engine per tier and
  read per-tier worker counts from `models.*`; nothing here may break its
  current reads of top-level `workers.total` and `/voices` ids).
- Lazy re-derivation of a missing bucket from `_sources` audio.
- A model dropdown in `static/demo.html`.
- Anything in the pocket-tts library.

## Risks / notes for the implementer

- Load order in lifespan: load each distinct language ONCE even when tiers
  alias (`fast_language == quality_language` or single-model mode); loading
  the same language twice doubles startup time and memory for nothing.
- `ModelPool.load` logs a torch-threads warning per pool; two warnings on a
  misconfigured box is fine, don't deduplicate.
- The `Voice` dataclass is frozen; `models` must be a tuple, not a list.
- `uuid`-minted ids: `validate_new_id` is unchanged — ids stay global across
  buckets, one logical voice per id.
- Startup now loads two models by default — slower first boot than before.
  That's intended; single-model mode exists for the old behaviour.

## Routing log

- **Implementer:** Sonnet, via a `general-purpose` agent with the
  plan-implementer contract inlined — the `.claude/agents/plan-implementer.md`
  definition was created mid-session and the agent registry only loads at
  session start, so the named agent type wasn't available yet. Future
  sessions can use `subagent_type: plan-implementer` directly.
- **Round-trips:** 1 follow-up after the initial run (sent to the same agent,
  context intact).
- **Initial run:** all 6 acceptance checks passed against a live service.
  Two deviations, both verified correct: (1) extended single-model mode to
  `--config`-only startup — necessary, since `TTSModel.load_model` raises
  when given both `language` and `config` (confirmed in pocket-tts source);
  (2) left `GET /voices` unchanged because the plan's step 4 didn't list it —
  correct plan-following; the omission was the planner's.
- **Follow-up round:** upload rollback (either a voice exists for every
  distinct model key or not at all; failed uploads no longer squat the id),
  `models` added to `GET /voices`, migration warning rewording. Re-verified
  functionally including a new rollback check (malformed uploads leave zero
  residue, retry not blocked by 409).
- **Known non-issue:** malformed audio uploads return 500, not 400 —
  pre-existing deliberate behavior (`wave.Error` is outside
  `get_state_for_audio_prompt`'s documented failure modes, and
  `_VOICE_INPUT_ERRORS` intentionally lets undocumented exceptions surface
  as 500). Rollback holds either way.
- **Verdict:** routing worked. The implementer stayed in scope, reported
  deviations instead of improvising, and surfaced a real design gap
  (partial-failure cleanup) as an open question rather than silently
  picking an answer. Both planner omissions were cheap to fix in one
  round-trip. Verification caveat: the repo had no commits, so review was
  by re-reading files rather than `git diff`.
