"""The FastAPI app: a voice catalog (built-in + cloned) and a `/synthesize`
endpoint, both backed by one `ModelPool` per quality tier. See `pool.py`,
`voices.py`, and `voice_cache.py` for how the pieces fit together.
"""

from __future__ import annotations

import dataclasses
import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from pocket_tts import TTSModel
from pocket_tts.models.model_state import export_model_state

from pocket_tts_adapter.audio import duration_ms, encode_wav
from pocket_tts_adapter.config import Settings
from pocket_tts_adapter.pool import ModelPool
from pocket_tts_adapter.text import chunk_for_model
from pocket_tts_adapter.voice_cache import VoiceStateCache
from pocket_tts_adapter.voices import (
    BuiltinVoice,
    InvalidVoiceId,
    VoiceAlreadyExists,
    VoiceNotFound,
    VoiceStore,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

# get_state_for_audio_prompt's own documented failure modes (bad/missing
# audio, unsupported voice cloning, malformed input) -- anything else is an
# unexpected bug and should surface as a 500, not be swallowed into a 400.
_VOICE_INPUT_ERRORS = (ValueError, FileNotFoundError, RuntimeError)

_TIERS = ("fast", "quality")


class SynthesizeRequest(BaseModel):
    text: str
    voice: str
    model: Literal["fast", "quality"] = "fast"


class VoiceResponse(BaseModel):
    id: str
    source: str
    models: list[str]


def _tier_languages(settings: Settings) -> dict[str, str | None]:
    """Which pocket-tts language each tier should load.

    `settings.language` (or a custom `--config`) forces single-model mode --
    both tiers alias to the one model the service has always loaded, which
    keeps `--language ...` and the README bench commands working exactly as
    before tiering existed. Otherwise each tier gets its own configured
    language, independently overridable via `--fast-language`/
    `--quality-language`.
    """
    if settings.language is not None or settings.config_path is not None:
        return {"fast": settings.language, "quality": settings.language}
    return {"fast": settings.fast_language, "quality": settings.quality_language}


def _model_key(settings: Settings, language: str | None) -> str:
    """The bucket name / cache key component for a loaded model: the
    language it was loaded with, or the custom config's filename stem when
    `--config` was used instead of `--language`."""
    if settings.config_path is not None:
        return Path(settings.config_path).stem
    assert language is not None
    return language


def create_app(settings: Settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        tier_languages = _tier_languages(settings)

        # Load each distinct language ONCE even when tiers alias (same
        # language configured for both, or single-model mode) -- loading it
        # twice would double startup time and memory for nothing.
        pools_by_language: dict[str | None, ModelPool] = {}
        model_key_by_language: dict[str | None, str] = {}
        for language in dict.fromkeys(tier_languages.values()):
            per_model_settings = dataclasses.replace(settings, language=language)
            pools_by_language[language] = ModelPool.load(per_model_settings)
            model_key_by_language[language] = _model_key(settings, language)

        app.state.languages = tier_languages
        app.state.pools = {tier: pools_by_language[lang] for tier, lang in tier_languages.items()}
        app.state.model_keys = {
            tier: model_key_by_language[lang] for tier, lang in tier_languages.items()
        }

        # Distinct model keys, fast's first -- that's the bucket legacy flat
        # voice files migrate into (see VoiceStore._migrate_legacy_layout).
        model_keys = list(dict.fromkeys(app.state.model_keys[tier] for tier in _TIERS))
        app.state.voices = VoiceStore(settings.voices_dir, model_keys)
        app.state.voice_cache = VoiceStateCache(settings.voice_cache_size)
        yield
        for pool in pools_by_language.values():
            pool.shutdown()

    app = FastAPI(title="pocket-tts-adapter", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict:
        pools: dict[str, ModelPool] = app.state.pools
        model_keys: dict[str, str] = app.state.model_keys
        languages: dict[str, str | None] = app.state.languages
        # Top-level "workers" and "language" describe the FAST tier and stay
        # at their pre-tiering keys for backward compatibility -- notably
        # rust-book-converter reads top-level workers.total for its
        # max_concurrency.
        fast_pool = pools["fast"]
        return {
            "status": "ok",
            "language": languages["fast"],
            "workers": {"total": fast_pool.total, "busy": fast_pool.busy},
            "models": {
                tier: {
                    "language": languages[tier],
                    "model_key": model_keys[tier],
                    "workers": {"total": pools[tier].total, "busy": pools[tier].busy},
                }
                for tier in _TIERS
            },
        }

    @app.get("/voices")
    async def list_voices() -> dict:
        voices: VoiceStore = app.state.voices
        return {
            "voices": [
                {"id": v.id, "source": v.source, "models": list(v.models)}
                for v in voices.list()
            ]
        }

    @app.post("/voices", status_code=201)
    async def create_voice(
        audio: UploadFile = File(...),
        id: str | None = Form(None),
        model: Literal["fast", "quality", "all"] = Form("all"),
    ) -> VoiceResponse:
        voices: VoiceStore = app.state.voices
        pools: dict[str, ModelPool] = app.state.pools
        model_keys: dict[str, str] = app.state.model_keys
        cache: VoiceStateCache = app.state.voice_cache

        try:
            voice_id = voices.validate_new_id(id)
        except InvalidVoiceId as exc:
            raise HTTPException(400, f"invalid voice id: {exc}") from exc
        except VoiceAlreadyExists as exc:
            raise HTTPException(409, f"voice already exists: {exc}") from exc

        suffix = Path(audio.filename).suffix if audio.filename else ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await audio.read())
            tmp_path = Path(tmp.name)

        # Cloning is eager: derive and save a state with every distinct
        # selected pool so the new voice works on every selected tier
        # immediately. Aliased tiers share a pool and a model key, so
        # there's nothing to derive twice.
        selected_tiers = _TIERS if model == "all" else (model,)
        distinct_pools: dict[str, ModelPool] = {}
        for tier in selected_tiers:
            distinct_pools.setdefault(model_keys[tier], pools[tier])

        # Bucket files/registrations/cache entries this request has actually
        # created so far -- tracked so a failure partway through can be
        # rolled back. Either the voice ends up registered for every
        # distinct model key, or it doesn't exist at all: a half-created
        # voice would squat the id (validate_new_id would see it as
        # existing) while being unusable on the models it's missing.
        created: list[tuple[str, Path]] = []
        try:
            try:
                for model_key, pool in distinct_pools.items():
                    # Audio longer than 30s is truncated, not rejected -- the
                    # same behavior TTSModel.get_state_for_audio_prompt(
                    # truncate=True) already gives pocket-tts's own CLI/server.
                    state = await pool.run(
                        lambda model: model.get_state_for_audio_prompt(tmp_path, truncate=True)
                    )
                    dest = voices.bucket_path(voice_id, model_key)
                    export_model_state(state, dest)
                    voices.register(voice_id, model_key, dest)
                    cache.put(model_key, voice_id, state)
                    created.append((model_key, dest))
                voices.save_source(voice_id, tmp_path, suffix)
            except _VOICE_INPUT_ERRORS as exc:
                raise HTTPException(400, str(exc)) from exc
        except BaseException:
            for model_key, dest in created:
                dest.unlink(missing_ok=True)
                voices.unregister(voice_id, model_key)
            cache.discard(voice_id)
            raise
        finally:
            tmp_path.unlink(missing_ok=True)

        return VoiceResponse(id=voice_id, source="cloned", models=list(distinct_pools))

    @app.delete("/voices/{voice_id}", status_code=204)
    async def delete_voice(voice_id: str) -> Response:
        voices: VoiceStore = app.state.voices
        try:
            voices.remove(voice_id)
        except BuiltinVoice as exc:
            raise HTTPException(400, f"cannot delete built-in voice: {exc}") from exc
        except VoiceNotFound as exc:
            raise HTTPException(404, f"unknown voice: {exc}") from exc
        app.state.voice_cache.discard(voice_id)
        return Response(status_code=204)

    @app.post("/synthesize")
    async def synthesize(body: SynthesizeRequest) -> Response:
        if not body.text.strip():
            raise HTTPException(400, "text must not be empty")

        voices: VoiceStore = app.state.voices
        if not voices.exists(body.voice):
            raise HTTPException(404, f"unknown voice: {body.voice}")

        pool: ModelPool = app.state.pools[body.model]
        model_key: str = app.state.model_keys[body.model]
        cache: VoiceStateCache = app.state.voice_cache
        state = cache.get(model_key, body.voice)
        if state is None:
            if voices.is_builtin(body.voice):
                # Built-ins resolve through pocket-tts's own name lookup in
                # get_state_for_audio_prompt -- model-agnostic audio prompts,
                # not a per-model derived state.
                source = body.voice
            else:
                source = voices.path_for(body.voice, model_key)
                if source is None:
                    available = voices.available_models(body.voice)
                    raise HTTPException(
                        400,
                        f"voice {body.voice!r} has no state for the {body.model!r} tier "
                        f"(model {model_key!r}); available for: {', '.join(available) or 'none'}. "
                        "Re-upload the voice to add this model.",
                    )
            try:
                state = await pool.run(
                    lambda model: model.get_state_for_audio_prompt(source, truncate=True)
                )
            except _VOICE_INPUT_ERRORS as exc:
                raise HTTPException(400, str(exc)) from exc
            cache.put(model_key, body.voice, state)

        # Chunked here rather than inside generate_audio: pocket-tts only warns
        # about a chunk that exceeds the budget and generates it anyway, which
        # the 18M model turns into garble (see `text.py`).
        def render(model: TTSModel) -> torch.Tensor:
            chunks = chunk_for_model(model, body.text)
            return torch.cat([model.generate_audio(state, chunk) for chunk in chunks], dim=0)

        try:
            audio = await pool.run(render)
        except RuntimeError as exc:
            raise HTTPException(502, f"generation failed: {exc}") from exc

        return Response(
            content=encode_wav(audio, pool.sample_rate),
            media_type="audio/wav",
            headers={"X-Duration-Ms": str(duration_ms(audio, pool.sample_rate))},
        )

    @app.get("/demo", response_class=HTMLResponse)
    async def demo() -> str:
        return (STATIC_DIR / "demo.html").read_text(encoding="utf-8")

    return app
