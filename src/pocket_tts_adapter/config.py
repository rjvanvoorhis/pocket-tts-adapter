"""Runtime configuration for the pocket-tts-adapter service.

Read once from the environment at startup; CLI flags (see `__init__.py`) can
override individual fields on top of that.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    host: str = "0.0.0.0"
    port: int = 8000
    # None means "load both tiers" (see app.py's lifespan); set (env
    # POCKET_TTS_LANGUAGE or --language) to force single-model mode, where
    # one model loads and both tiers alias to it -- today's pre-tiering
    # behaviour, kept for the README bench commands and existing deployments.
    language: str | None = None
    fast_language: str = "english_18m_2026-10"
    quality_language: str = "english"
    config_path: str | None = None
    quantize: bool = False
    workers: int = 8
    voices_dir: Path = Path("./data/voices")
    voice_cache_size: int = 8

    @classmethod
    def from_env(cls) -> Settings:
        defaults = cls()
        return cls(
            host=os.environ.get("POCKET_TTS_HOST", defaults.host),
            port=_int_env("POCKET_TTS_PORT", defaults.port),
            language=os.environ.get("POCKET_TTS_LANGUAGE") or defaults.language,
            fast_language=os.environ.get("POCKET_TTS_FAST_LANGUAGE") or defaults.fast_language,
            quality_language=os.environ.get("POCKET_TTS_QUALITY_LANGUAGE")
            or defaults.quality_language,
            config_path=os.environ.get("POCKET_TTS_CONFIG") or defaults.config_path,
            quantize=os.environ.get("POCKET_TTS_QUANTIZE", "0") == "1",
            workers=_int_env("POCKET_TTS_WORKERS", defaults.workers),
            voices_dir=Path(os.environ.get("POCKET_TTS_VOICES_DIR", str(defaults.voices_dir))),
            voice_cache_size=_int_env("POCKET_TTS_VOICE_CACHE_SIZE", defaults.voice_cache_size),
        )
