"""Runtime configuration for the pocket-tts-adapter service.

Read once from the environment at startup; CLI flags (see `__init__.py`) can
override individual fields on top of that.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from pathlib import Path


def _int_env(name: str, default: int | None) -> int | None:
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
    # Clustering (see cluster.py and member.py). Setting cluster_port makes
    # this process a coordinator that accepts members; setting join_url makes
    # it a member of one.
    cluster_host: str = "0.0.0.0"
    cluster_port: int | None = None
    # `workers.total` advertised per tier while clustering is on.
    cluster_capacity: int = 32
    # Shared secret, needed on both sides. Kept out of the repr so it can't
    # reach a log.
    cluster_token: str | None = field(default=None, repr=False)
    join_url: str | None = None
    member_name: str = field(default_factory=socket.gethostname)
    member_cache_dir: Path = Path("./data/member-voices")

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
            cluster_host=os.environ.get("POCKET_TTS_CLUSTER_HOST") or defaults.cluster_host,
            cluster_port=_int_env("POCKET_TTS_CLUSTER_PORT", defaults.cluster_port),
            cluster_capacity=_int_env("POCKET_TTS_CLUSTER_CAPACITY", defaults.cluster_capacity),
            cluster_token=os.environ.get("POCKET_TTS_CLUSTER_TOKEN") or defaults.cluster_token,
            join_url=os.environ.get("POCKET_TTS_JOIN") or defaults.join_url,
            member_name=os.environ.get("POCKET_TTS_MEMBER_NAME") or defaults.member_name,
            member_cache_dir=Path(
                os.environ.get("POCKET_TTS_MEMBER_CACHE_DIR", str(defaults.member_cache_dir))
            ),
        )
