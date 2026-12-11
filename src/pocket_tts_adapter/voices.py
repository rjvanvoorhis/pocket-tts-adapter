"""Tracks which voices this instance can synthesize with: pocket-tts's
built-in named catalog, plus whatever has been cloned onto local disk.

Cloned voices are indexed purely from the filesystem, rebuilt on startup --
no database, since the files themselves are already the durable state. A
cloned voice's state is a `ModelState`: tensors shaped by the model that
computed it (different `d_model`, different tokenizer per model), so a state
exported by one model can't be loaded by another. The store therefore buckets
cloned voices per model: `voices_dir/<model_key>/<id>.safetensors`, one file
per (voice, model) pair that's actually been derived. The uploaded source
audio is kept separately at `voices_dir/_sources/<id><suffix>` so a future
model could re-derive a bucket that's missing (not implemented here -- the
file is just kept).

Built-in voices are named *audio prompts* (see `BUILTIN_VOICES`), not derived
states, so they're model-agnostic and considered available under every model
key with no on-disk bucket of their own.
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES

BUILTIN_VOICES = frozenset(_ORIGINS_OF_PREDEFINED_VOICES.keys())

_VALID_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

logger = logging.getLogger(__name__)


class InvalidVoiceId(Exception):
    """A requested voice id failed `_VALID_ID`."""


class VoiceAlreadyExists(Exception):
    """A requested voice id collides with a built-in or existing voice."""


class VoiceNotFound(Exception):
    """No cloned voice is registered under this id."""


class BuiltinVoice(Exception):
    """An operation that only applies to cloned voices (e.g. deletion)
    targeted a built-in one instead."""


@dataclass(frozen=True)
class Voice:
    id: str
    source: str  # "builtin" | "cloned"
    models: tuple[str, ...]  # model keys this voice has a derived state for


class VoiceStore:
    def __init__(self, voices_dir: Path, model_keys: list[str]) -> None:
        self._dir = voices_dir
        self._model_keys = list(model_keys)
        self._dir.mkdir(parents=True, exist_ok=True)
        (self._dir / "_sources").mkdir(parents=True, exist_ok=True)
        for key in self._model_keys:
            (self._dir / key).mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._cloned: dict[str, dict[str, Path]] = {}
        for key in self._model_keys:
            for path in (self._dir / key).glob("*.safetensors"):
                self._cloned.setdefault(path.stem, {})[key] = path

        self._migrate_legacy_layout()

    def _migrate_legacy_layout(self) -> None:
        """Moves voices cloned before model-bucketing existed -- a flat
        `voices_dir/*.safetensors` -- into the first model key's bucket (the
        fast tier's, or the service's only model in single-model mode). If a
        file was actually cloned under a different model, the warning says
        how to fix it: move it into that model's bucket by hand.
        """
        target_key = self._model_keys[0]
        for path in self._dir.glob("*.safetensors"):
            dest = self._dir / target_key / path.name
            logger.warning(
                "migrating legacy voice file %s (pre-dates per-model voice "
                "buckets) into the %r bucket (the service's primary model); "
                "if it was actually cloned with a different model, move it "
                "into that model's bucket under %s by hand instead",
                path,
                target_key,
                self._dir,
            )
            path.rename(dest)
            self._cloned.setdefault(dest.stem, {})[target_key] = dest

    def list(self) -> list[Voice]:
        with self._lock:
            cloned = {voice_id: tuple(sorted(keys)) for voice_id, keys in self._cloned.items()}
        all_models = tuple(self._model_keys)
        return [
            Voice(id=v, source="builtin", models=all_models) for v in sorted(BUILTIN_VOICES)
        ] + [Voice(id=v, source="cloned", models=cloned[v]) for v in sorted(cloned)]

    def is_builtin(self, voice_id: str) -> bool:
        return voice_id in BUILTIN_VOICES

    def exists(self, voice_id: str) -> bool:
        if self.is_builtin(voice_id):
            return True
        with self._lock:
            return voice_id in self._cloned

    def available_models(self, voice_id: str) -> tuple[str, ...]:
        """Which model keys have a derived state for this voice -- every
        model key for a built-in, whichever buckets exist for a cloned one."""
        if self.is_builtin(voice_id):
            return tuple(self._model_keys)
        with self._lock:
            return tuple(sorted(self._cloned.get(voice_id, {})))

    def path_for(self, voice_id: str, model_key: str) -> Path | None:
        """The on-disk `.safetensors` path for a cloned voice under this
        model, or `None` when there's no state for that (voice, model) pair
        -- including a built-in voice, which resolves through pocket-tts's
        own name lookup in `TTSModel.get_state_for_audio_prompt` instead."""
        with self._lock:
            return self._cloned.get(voice_id, {}).get(model_key)

    def bucket_path(self, voice_id: str, model_key: str) -> Path:
        """Where a newly derived state for this (voice, model) pair should
        be exported to."""
        return self._dir / model_key / f"{voice_id}.safetensors"

    def validate_new_id(self, voice_id: str | None) -> str:
        """Checks a caller-supplied id, or mints one, before any model work
        happens.

        Note: this check-then-`register` isn't atomic, so two concurrent
        `POST /voices` for the same explicit id can both pass validation and
        the second `register` wins. Acceptable for a low-traffic admin
        endpoint; worth revisiting if that stops being true.
        """
        if voice_id is None:
            return uuid.uuid4().hex
        if not _VALID_ID.match(voice_id):
            raise InvalidVoiceId(voice_id)
        if self.exists(voice_id):
            raise VoiceAlreadyExists(voice_id)
        return voice_id

    def register(self, voice_id: str, model_key: str, path: Path) -> None:
        with self._lock:
            self._cloned.setdefault(voice_id, {})[model_key] = path

    def unregister(self, voice_id: str, model_key: str) -> None:
        """Drops one (voice, model) registration without touching
        `_sources` or any other bucket. Used to roll back a `POST /voices`
        that derived a state for some but not all distinct models before
        failing: the id must come back `exists() is False` afterward so a
        retry isn't blocked by a half-created voice (see `create_voice`)."""
        with self._lock:
            buckets = self._cloned.get(voice_id)
            if buckets is None:
                return
            buckets.pop(model_key, None)
            if not buckets:
                del self._cloned[voice_id]

    def save_source(self, voice_id: str, tmp_path: Path, suffix: str) -> None:
        """Keeps the uploaded source audio under `_sources/`, so a model
        added later could re-derive a bucket for it (not implemented now --
        the file is just kept)."""
        dest = self._dir / "_sources" / f"{voice_id}{suffix}"
        shutil.copy(tmp_path, dest)

    def remove(self, voice_id: str) -> None:
        if self.is_builtin(voice_id):
            raise BuiltinVoice(voice_id)
        with self._lock:
            paths = self._cloned.pop(voice_id, None)
        if paths is None:
            raise VoiceNotFound(voice_id)
        for path in paths.values():
            path.unlink(missing_ok=True)
        for source in (self._dir / "_sources").glob(f"{voice_id}.*"):
            source.unlink(missing_ok=True)
