# Plan 003 — demo page: model tier selection and per-model voice gating

Status: ready for implementation
Planned by: strong-model session, 2026-11-13. Builds on plan 002 (shipped).

## Context / why

Plan 002 added per-request model tiers (`model: "fast" | "quality"` on
`/synthesize`) and bucketed cloned voices per model, but explicitly left
`static/demo.html` out of scope. The demo currently sends `{text, voice}`
with no model field (always fast) and lets the user pick any cloned voice —
including one whose state exists only for the *other* model, which the server
correctly rejects with a 400. The demo must let the user pick a tier and must
make invalid voice/tier combinations unselectable rather than surfacing the
400.

Facts the implementer should not re-derive (all verified against the running
code):

- `GET /health` returns
  `{"status", "language", "workers", "models": {"fast": {"language", "model_key", "workers"}, "quality": {...}}}`.
  In single-model mode both tiers report the SAME `model_key`.
- `GET /voices` returns
  `{"voices": [{"id", "source": "builtin"|"cloned", "models": [model_key, ...]}]}`.
  Built-in voices always list every loaded model key (they are model-agnostic
  audio prompts); a cloned voice lists only the buckets it actually has — a
  legacy-migrated voice typically has one.
- `POST /voices` clones eagerly to every loaded model, so NEW clones are
  available for both tiers; only legacy voices can be single-model.
- `POST /synthesize` accepts optional `"model": "fast"|"quality"`, default
  `"fast"`.
- The page is plain vanilla JS in one file, Tailwind via CDN, no build step.

## Files to touch (and nothing else)

- `src/pocket_tts_adapter/static/demo.html`
- `README.md` only if it describes the demo's features (check; likely a
  one-line mention at most)

Do NOT modify any Python file — the server API is complete for this.

## Steps

### 1. Fetch model info at load

On page init, `fetch('/health')` and keep
`modelInfo = {fast: {...}, quality: {...}}` from its `models` field. Run this
before the first `refreshVoices()` render (e.g. an async `init()` that awaits
both).

### 2. Tier selector in the Generate card

Add a selector above the voice `<select>` (a `<select id="model-select">` or
a two-button radio group, whichever reads cleanest in the existing Tailwind
style) with one entry per tier, labeled with the tier and its model, e.g.
`fast — english_18m_2026-10` and `quality — english`. Default: fast.

Single-model mode: when `modelInfo.fast.model_key === modelInfo.quality.model_key`,
hide the selector entirely (both tiers are the same model; the request can
just omit `model`).

### 3. Gate voices by the selected tier

- Keep the latest `/voices` payload in a variable; re-render the voice
  `<select>` whenever the tier changes (no refetch needed).
- A voice is available for the current tier iff
  `voice.models.includes(modelInfo[tier].model_key)`.
- Render unavailable voices as `<option disabled>` with a suffix like
  `— not cloned for this model` rather than omitting them, so the user can
  see why a voice is missing.
- If the currently selected voice becomes unavailable on a tier switch,
  select the first available option.
- In the voice *list* (top card), show each cloned voice's model keys in the
  existing gray small-text style, e.g. `simon-large (cloned · english_18m_2026-10)`.
  Built-ins stay as `(builtin)` — listing every key on every builtin is noise.

### 4. Send the tier with synthesize

Include `model: <tier>` in the `/synthesize` body (omit when the selector is
hidden in single-model mode). Add the tier to the download filename
(`${voice}-${tier}.wav`) so A/B comparisons of the same voice don't overwrite
each other.

### 5. README

Only if the README enumerates demo capabilities, add a clause about tier
selection; otherwise leave it alone.

## Acceptance checks

Browser automation isn't assumed; check what curl + code reading can, and
list the manual steps for the rest.

1. **Page serves with the new controls.** Start
   `uv run pocket-tts-adapter --workers 2`; `curl /demo` → 200, response
   contains `model-select` (or the radio group's id) and the gating code.
2. **API contract sanity** (guards against typos in field names): `curl
   /health` shows `models.fast.model_key`; `curl /voices` shows a `models`
   array per voice — the exact fields the new JS reads.
3. **Manual browser checklist** (perform if a browser is available; otherwise
   list as "manual, not run" — the verifying session will do it):
   a. Tier selector shows both tiers with model names; default fast.
   b. Generate with a builtin voice on each tier → audio plays on both; the
      quality tier is audibly slower to generate.
   c. Clone a voice from `sample-data/simon-small.wav` → it is selectable on
      both tiers.
   d. Create a legacy single-model voice (stop service, copy its 18M bucket
      file to a new name inside the 18M bucket only, restart): on the fast
      tier it is selectable; on quality it shows disabled with the
      explanatory suffix, and switching tiers while it is selected moves
      selection to an available voice.
   e. Single-model mode (`--language english`): selector hidden, generate
      works.
4. **No Python changes**: `git status` (or file inspection) confirms only
   `demo.html` (and possibly README) changed.

## Out of scope

- Any server/API change.
- Streaming playback, request history, or other demo features.
- rust-book-converter.

## Risks / notes for the implementer

- `refreshVoices()` currently rebuilds the select and restores the previous
  selection; preserve that behaviour, now tier-aware (restore only if still
  available for the current tier).
- Don't gate the *clone* flow by tier — cloning is tier-independent (eager to
  all models server-side).
- The `/health` fetch adds a startup dependency to the page; if it fails, show
  the existing status-bar error rather than leaving a blank page (wrap init in
  try/catch using `showStatus`).

## Routing log

- **Implementer:** Sonnet, via the registered `plan-implementer` agent type
  (first use of the agent proper — plan 002 had to inline the contract).
- **Round-trips:** 0 — accepted on the first pass.
- **Checks:** curl checks 1, 2, and 4 run and passed; check 3's browser
  checklist not run (no browser automation available to the agent or the
  verifying session) — items (a)–(e) remain for a human: load `/demo`, A/B
  both tiers, clone a voice, craft a legacy single-model voice and confirm it
  renders disabled on the other tier, and try single-model mode. The agent
  substituted direct `POST /synthesize` curls for both tiers (both 200 with
  valid WAVs) plus line-by-line logic review; the verifying session
  independently re-reviewed every path and found them faithful to the plan.
- **Deviations:** two, both fine — README untouched (the plan's own
  condition wasn't met) and the `-fast`/`-quality` download suffix applied
  unconditionally (harmless in single-model mode).
- **Known cosmetic edge:** if the initial `/health` fetch fails, the page
  shows the error but a subsequent Generate click can leave the button
  disabled. Not fixed: the page is already broken-and-saying-so in that
  state; a round-trip wasn't warranted.
- **Verdict:** routing worked again, faster — a smaller, single-file task
  with zero round-trips.
