# Plan 004 — choose which model(s) a voice is cloned for

Status: ready for implementation
Planned by: strong-model session, 2026-11-13. Builds on plans 002 and 003
(both shipped).

## Context / why

`POST /voices` clones eagerly to every loaded model (plan 002), with no way to
restrict it; the demo's clone card accordingly has no model control (plan 003
explicitly said not to gate cloning, because the server couldn't). The user
wants the clone flow to carry the same model toggle as generation: clone a
voice for one tier only, or for both.

Facts the implementer should not re-derive:

- `create_voice` in `app.py` already iterates `distinct_pools` — a
  `{model_key: pool}` dict built from BOTH tiers — deriving, exporting,
  registering, and caching per model key, with rollback on partial failure
  via the `created` list. Restricting which tiers feed `distinct_pools` is
  the entire server change; the loop, rollback, and `_sources` handling need
  no modification.
- In single-model mode (or when both tiers alias the same language), the two
  tiers share one model key; `distinct_pools` already deduplicates, so
  "fast", "quality", and "all" are indistinguishable there — no special
  casing needed beyond what exists.
- The endpoint takes multipart form fields (`audio`, `id`), not JSON, so the
  new field is a `Form(...)` parameter validated by hand (FastAPI's `Literal`
  on a Form field does give a 422 automatically — use that).
- rust-book-converter does not call `POST /voices` today (its `TtsEngine`
  port has no clone method), but keep the default behavior "all" anyway: it's
  the established semantics and the safest default for any existing caller.
- The demo page (plan 003) already keeps `modelInfo` (tiers → model_key),
  `isSingleModelMode()`, and re-renders voice availability per tier — the
  clone toggle reuses all of it. Voice-list rendering already shows each
  cloned voice's buckets, so a fast-only clone is immediately visible as such,
  and the generate select already disables it on the other tier.

## Files to touch (and nothing else)

- `src/pocket_tts_adapter/app.py` (the `create_voice` endpoint only)
- `src/pocket_tts_adapter/static/demo.html`
- `README.md` (the `POST /voices` row / voice-cloning paragraph)

Do NOT modify `voices.py`, `voice_cache.py`, `config.py`, `pool.py`,
`text.py`, or anything under the pocket-tts library.

## Steps

### 1. `app.py` — optional `model` form field on `POST /voices`

- Add a parameter `model: Literal["fast", "quality", "all"] = Form("all")`
  to `create_voice`.
- Build `distinct_pools` from the selected tiers instead of always both:
  `("fast", "quality")` when `model == "all"`, else `(model,)`. The
  deduplication, derive/export/register/cache loop, rollback, and
  `save_source` call are untouched — `_sources` is still saved regardless of
  which tiers were cloned (it's the source of truth for later re-derivation
  either way).
- Update the endpoint's eager-cloning comment: eager to every *selected*
  model.
- The response's `models` list already reflects `distinct_pools`, so a
  fast-only clone returns just that key. No response-shape change.

### 2. `demo.html` — model toggle in the clone card

- Add a `<select id="clone-model-select">` to the clone card (above the
  clone button, same styling as the other selects) with options, labeled with
  real model names like the generate selector:
  - `both models` (value `all`, default)
  - `fast — <model_key>` (value `fast`)
  - `quality — <model_key>` (value `quality`)
  Populate it in `renderModelSelect()` (which already runs once `modelInfo`
  is known), and hide it in single-model mode exactly like `model-select`.
- In the clone handler, append `form.append('model', ...)` with the selected
  value — omit the field entirely in single-model mode (server default "all"
  is correct there).
- After a successful clone, the existing `refreshVoices()` already re-renders
  list and availability; nothing else to do.

### 3. `README.md`

Update the `POST /voices` description: optional `model` form field
(`fast` | `quality` | `all`, default `all`) choosing which model(s) the voice
is cloned for; a voice cloned for one model is only usable on that tier until
re-uploaded.

## Acceptance checks

Service: `uv run pocket-tts-adapter --workers 2` (dual-model mode). Clean up
any voices created during checks; restore `data/voices` to its prior state.

1. **Default unchanged.** `POST /voices` with `sample-data/simon-small.wav`,
   `id=all-check`, no `model` field → 201, `models` lists both keys, both
   bucket files + `_sources` exist. (Regression on plan 002's check 3.)
2. **Fast-only clone.** Same upload with `model=fast`, `id=fast-check` → 201,
   `models == ["english_18m_2026-10"]`; only the 18M bucket file exists;
   `_sources/fast-check.wav` exists; `GET /voices` shows the single bucket;
   synthesize with it on fast → 200, on quality → 400 naming the available
   model.
3. **Quality-only clone.** `model=quality`, `id=quality-check` → 201 with
   only `english`; synthesize quality → 200, fast → 400.
4. **Invalid value.** `model=best` → 422.
5. **Demo serves the toggle.** `curl /demo` → 200 containing
   `clone-model-select`; the populate/hide logic reviewed against
   `renderModelSelect()`'s existing pattern. Browser items (toggle visible
   with model names, hidden under `--language english`, fast-only clone shows
   disabled on quality in the generate select) are manual — report "manual,
   not run" if no browser is available.
6. **Single-model mode regression.** `--language english --workers 2`:
   `POST /voices` with `model=fast` and with no field both → 201 with the one
   key (the `Literal` still accepts the value; `distinct_pools` dedupes).

## Out of scope

- Lazy re-derivation of missing buckets from `_sources` (still future work).
- Any change to `DELETE /voices` semantics (it removes all buckets; a
  per-model delete is not asked for).
- rust-book-converter.

## Risks / notes for the implementer

- Keep the rollback semantics intact: either every *selected* model gets a
  bucket or none do. The existing `created`-list mechanism gives this for
  free — just don't restructure it.
- `validate_new_id` still rejects an id that exists in ANY bucket, so
  "clone for fast, then clone the same id for quality" is a 409, not a merge.
  That's intended for now (re-upload under a new id, or delete first); the
  README sentence in step 3 covers it. Do not add merge behavior.
- In `renderModelSelect()`, the clone select must also be re-populated —
  don't populate it once outside that function or single-model hiding will
  miss it.

## Routing log

- **Implementer:** Sonnet, `plan-implementer` agent type.
- **Round-trips:** 0 — accepted on the first pass.
- **Checks:** all six run and passed, including both single-model-mode
  regressions and the 422 on an invalid value; browser items reported
  "manual, not run" as instructed and covered by code review (both by the
  agent and independently by the verifying session). Voice data backed up
  and verified identical after cleanup.
- **Deviations:** two, both correct — an adjoining README sentence updated
  because it made the same now-false "every model" claim the plan targeted,
  and checks run on ports 8010/8011 because 8000 was occupied by a
  pre-existing unrelated instance the agent was told to leave alone.
- **Verification note:** a Grep rendering artifact made demo.html's slashes
  look corrupted during review; a direct file read confirmed the file is
  intact. Worth remembering: confirm suspected corruption with Read before
  acting on it.
- **Verdict:** routing worked, zero round-trips for the second plan running.
