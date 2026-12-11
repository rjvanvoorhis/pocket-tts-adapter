"""`pocket-tts-adapter`: a lightweight REST wrapper around pocket-tts that
exposes a voice catalog (built-in + cloned) and text-to-speech synthesis,
scaled across a pool of model replicas. See `app.py` for the routes.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path

import uvicorn

from pocket_tts_adapter.app import create_app
from pocket_tts_adapter.config import Settings


def _parse_args(defaults: Settings) -> Settings:
    parser = argparse.ArgumentParser(description="pocket-tts REST adapter")
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument(
        "--language",
        default=defaults.language,
        help="e.g. english, french, german... Forces single-model mode: one "
        "model loads and both the fast and quality tiers use it, instead of "
        "the default two-tier setup.",
    )
    parser.add_argument(
        "--fast-language",
        default=defaults.fast_language,
        help="pocket-tts language for the 'fast' tier (ignored in single-model mode)",
    )
    parser.add_argument(
        "--quality-language",
        default=defaults.quality_language,
        help="pocket-tts language for the 'quality' tier (ignored in single-model mode)",
    )
    parser.add_argument(
        "--config", dest="config_path", default=defaults.config_path, help="path to a model yaml"
    )
    parser.add_argument("--quantize", action="store_true", default=defaults.quantize)
    parser.add_argument(
        "--workers",
        type=int,
        default=defaults.workers,
        help="number of TTSModel replicas to run concurrently",
    )
    parser.add_argument("--voices-dir", default=str(defaults.voices_dir))
    parser.add_argument("--voice-cache-size", type=int, default=defaults.voice_cache_size)
    args = parser.parse_args()
    return dataclasses.replace(
        defaults,
        host=args.host,
        port=args.port,
        language=args.language,
        fast_language=args.fast_language,
        quality_language=args.quality_language,
        config_path=args.config_path,
        quantize=args.quantize,
        workers=args.workers,
        voices_dir=Path(args.voices_dir),
        voice_cache_size=args.voice_cache_size,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = _parse_args(Settings.from_env())
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
