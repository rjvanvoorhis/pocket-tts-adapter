"""The FastAPI app: a voice catalog (built-in + cloned) and a `/synthesize`
endpoint, both backed by one `ModelPool` per quality tier. See `pool.py`,
`voices.py`, and `voice_cache.py` for how the pieces fit together.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import hashlib
import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from pocket_tts import TTSModel
from pocket_tts.models.model_state import export_model_state

from pocket_tts_adapter.audio import duration_ms, encode_wav
from pocket_tts_adapter.cluster import LOCAL, Clip, Hub, Task, VoiceRef, create_member_app
from pocket_tts_adapter.config import Settings
from pocket_tts_adapter.pool import ModelPool
from pocket_tts_adapter.render import fingerprint, render_utterance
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

_REAP_INTERVAL_S = 2.0


class VoiceInputError(Exception):
    """The voice's state couldn't be loaded (a 400)."""


class GenerationError(Exception):
    """pocket-tts failed while generating (a 502)."""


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


def _render_task(
    model: TTSModel, task: Task, voices: VoiceStore, cache: VoiceStateCache, sample_rate: int
) -> Clip:
    voice = task.voice
    try:
        state = cache.get(voice.model_key, voice.id)
        if state is None:
            # Built-ins resolve through pocket-tts's own name lookup in
            # get_state_for_audio_prompt -- model-agnostic audio prompts,
            # not a per-model derived state.
            source = (
                voice.id
                if voices.is_builtin(voice.id)
                else voices.path_for(voice.id, voice.model_key)
            )
            if source is None:
                raise FileNotFoundError(f"voice {voice.id!r} was deleted")
            state = model.get_state_for_audio_prompt(source, truncate=True)
            cache.put(voice.model_key, voice.id, state)
    except _VOICE_INPUT_ERRORS as exc:
        raise VoiceInputError(str(exc)) from exc

    try:
        audio = render_utterance(model, state, task.text)
    except RuntimeError as exc:
        raise GenerationError(str(exc)) from exc
    return Clip(encode_wav(audio, sample_rate), duration_ms(audio, sample_rate))


async def _consume(
    hub: Hub, pool: ModelPool, tiers: set[str], voices: VoiceStore, cache: VoiceStateCache
) -> None:
    """One local replica's share of the queue. Must never die: a dead one is a
    silently lost replica.
    """
    while True:
        task = await hub.take(tiers, LOCAL)
        render = functools.partial(
            _render_task, task=task, voices=voices, cache=cache, sample_rate=pool.sample_rate
        )
        try:
            clip = await pool.run(render)
        except asyncio.CancelledError:
            hub.fail_local(task, RuntimeError("shutting down"))
            raise
        except BaseException as exc:
            hub.fail_local(task, exc)
        else:
            hub.complete(task.id, LOCAL, clip)


async def _reap(hub: Hub) -> None:
    while True:
        await asyncio.sleep(_REAP_INTERVAL_S)
        try:
            hub.reap()
        except Exception:
            logger.exception("reaping lost segments failed")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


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

        hub = app.state.hub = Hub()
        # (path, mtime_ns, size) -> sha256, and (model_key, sha256) -> path for
        # members to download.
        app.state.voice_hashes = {}
        app.state.voice_files = {}
        background = [asyncio.create_task(_reap(hub))]
        # One consumer per replica of each distinct pool, taking every tier
        # that pool serves.
        for language, pool in pools_by_language.items():
            tiers = {tier for tier, lang in tier_languages.items() if lang == language}
            background += [
                asyncio.create_task(
                    _consume(hub, pool, tiers, app.state.voices, app.state.voice_cache)
                )
                for _ in range(pool.total)
            ]
        if settings.cluster_port is not None:
            assert settings.cluster_token is not None
            app.state.member_app = create_member_app(
                hub,
                token=settings.cluster_token,
                fingerprint=fingerprint(settings),
                model_keys=app.state.model_keys,
                voice_file=app.state.voice_files.get,
                sample_rate={tier: pool.sample_rate for tier, pool in app.state.pools.items()},
            )
        yield
        for job in background:
            job.cancel()
        await asyncio.gather(*background, return_exceptions=True)
        for pool in pools_by_language.values():
            pool.shutdown()

    app = FastAPI(title="pocket-tts-adapter", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict:
        pools: dict[str, ModelPool] = app.state.pools
        model_keys: dict[str, str] = app.state.model_keys
        languages: dict[str, str | None] = app.state.languages
        hub: Hub = app.state.hub
        clustered = settings.cluster_port is not None
        members = hub.members()
        member_slots = sum(m["slots"] for m in members if not m["draining"])

        def workers(tier: str) -> dict:
            total = pools[tier].total
            if clustered:
                # Fixed spare capacity rather than the live replica count:
                # callers read this once per job, and a member that joins
                # later still needs segments to take. The excess waits in the
                # queue.
                total = max(settings.cluster_capacity, total + member_slots)
            return {"total": total, "busy": hub.running(tier)}

        # Top-level "workers" and "language" describe the FAST tier and stay
        # at their pre-tiering keys for backward compatibility -- notably
        # rust-book-converter reads top-level workers.total for its
        # max_concurrency.
        return {
            "status": "ok",
            "language": languages["fast"],
            "workers": workers("fast"),
            "models": {
                tier: {
                    "language": languages[tier],
                    "model_key": model_keys[tier],
                    "workers": workers(tier),
                }
                for tier in _TIERS
            },
            "cluster": {
                "enabled": clustered,
                "local_slots": pools["fast"].total,
                "queued": {tier: hub.queued(tier) for tier in _TIERS},
                "members": members,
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
    async def synthesize(body: SynthesizeRequest, request: Request) -> Response:
        if not body.text.strip():
            raise HTTPException(400, "text must not be empty")

        voices: VoiceStore = app.state.voices
        if not voices.exists(body.voice):
            raise HTTPException(404, f"unknown voice: {body.voice}")

        model_key: str = app.state.model_keys[body.model]
        sha256: str | None = None  # built-in
        if not voices.is_builtin(body.voice):
            path = voices.path_for(body.voice, model_key)
            if path is None:
                available = voices.available_models(body.voice)
                raise HTTPException(
                    400,
                    f"voice {body.voice!r} has no state for the {body.model!r} tier "
                    f"(model {model_key!r}); available for: {', '.join(available) or 'none'}. "
                    "Re-upload the voice to add this model.",
                )
            # Members fetch the coordinator's file by hash: the same voice
            # name is not the same voice file on every machine.
            try:
                stat = path.stat()
                key = (path, stat.st_mtime_ns, stat.st_size)
                sha256 = app.state.voice_hashes.get(key)
                if sha256 is None:
                    sha256 = await asyncio.to_thread(_sha256_file, path)
                    app.state.voice_hashes[key] = sha256
            except FileNotFoundError as exc:
                raise HTTPException(400, str(exc)) from exc
            app.state.voice_files[(model_key, sha256)] = path

        hub: Hub = app.state.hub
        task = hub.submit(body.model, body.text, VoiceRef(body.voice, model_key, sha256))
        try:
            while not task.future.done():
                await asyncio.wait({task.future}, timeout=1.0)
                if not task.future.done() and await request.is_disconnected():
                    return Response(status_code=499)
            clip = task.future.result()
        except VoiceInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        except GenerationError as exc:
            raise HTTPException(502, f"generation failed: {exc}") from exc
        finally:
            hub.cancel(task)  # a no-op once finished

        return Response(
            content=clip.wav,
            media_type="audio/wav",
            headers={"X-Duration-Ms": str(clip.duration_ms)},
        )

    @app.get("/demo", response_class=HTMLResponse)
    async def demo() -> str:
        return (STATIC_DIR / "demo.html").read_text(encoding="utf-8")

    return app
