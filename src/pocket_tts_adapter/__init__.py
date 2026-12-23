"""`pocket-tts-adapter`: a lightweight REST wrapper around pocket-tts that
exposes a voice catalog (built-in + cloned) and text-to-speech synthesis,
scaled across a pool of model replicas. See `app.py` for the routes.
"""

from __future__ import annotations

import sys

# Block triton before anything imports torch. The CPU-only torch pin in
# pyproject.toml keeps it out of `uv sync`/`uv run` installs, but
# [tool.uv.sources] is ignored by pip, and an existing environment may
# already have CUDA torch or torchao. Importing triton's C extension
# re-enables the GIL on free-threaded Python, which serializes the replica
# pool. This service never uses a GPU, and torch treats an ImportError here
# as "triton not installed". setdefault keeps a triton that was already
# imported.
sys.modules.setdefault("triton", None)  # type: ignore[arg-type]

import argparse
import asyncio
import contextlib
import dataclasses
import logging
import socket
from collections.abc import Iterator
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from pocket_tts_adapter.app import create_app
from pocket_tts_adapter.cluster import KEEP_ALIVE_S
from pocket_tts_adapter.config import Settings

logger = logging.getLogger(__name__)

_MIN_TOKEN_LENGTH = 16


def _parse_args(defaults: Settings) -> tuple[argparse.ArgumentParser, Settings]:
    parser = argparse.ArgumentParser(
        description="pocket-tts REST adapter",
        epilog="The shared cluster token, needed with --cluster-port and --join, is "
        "read from the POCKET_TTS_CLUSTER_TOKEN environment variable only.",
    )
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
    parser.add_argument(
        "--cluster-host", default=defaults.cluster_host, help="bind host of the member API"
    )
    parser.add_argument(
        "--cluster-port",
        type=int,
        default=defaults.cluster_port,
        help="accept cluster members on this port (unset: clustering off)",
    )
    parser.add_argument(
        "--cluster-capacity",
        type=int,
        default=defaults.cluster_capacity,
        help="workers.total advertised per tier while clustering is on",
    )
    parser.add_argument(
        "--join",
        dest="join_url",
        default=defaults.join_url,
        help="run as a member of the coordinator at this URL; starts no HTTP server",
    )
    parser.add_argument(
        "--member-name", default=defaults.member_name, help="name shown in /health"
    )
    parser.add_argument(
        "--member-cache-dir",
        default=str(defaults.member_cache_dir),
        help="where a member keeps voice files downloaded from the coordinator",
    )
    args = parser.parse_args()
    return parser, dataclasses.replace(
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
        cluster_host=args.cluster_host,
        cluster_port=args.cluster_port,
        cluster_capacity=args.cluster_capacity,
        join_url=args.join_url,
        member_name=args.member_name,
        member_cache_dir=Path(args.member_cache_dir),
    )


def _cluster_error(settings: Settings) -> str | None:
    """Why the clustering settings can't be used, if they can't. Never
    includes the token.
    """
    if settings.cluster_port is None and settings.join_url is None:
        return None
    if settings.cluster_port is not None and settings.join_url is not None:
        return "--cluster-port and --join can't be used together"
    if len(settings.cluster_token or "") < _MIN_TOKEN_LENGTH:
        return (
            "clustering needs POCKET_TTS_CLUSTER_TOKEN set to at least "
            f"{_MIN_TOKEN_LENGTH} characters"
        )
    if settings.config_path is not None:
        return "clustering can't be used with --config: a custom model can't be compared"
    return None


class _SecondServer(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:  # the first server owns the signals
        yield


async def _serve_both(
    settings: Settings, app: FastAPI, member_socket: socket.socket
) -> bool:
    """Serves the API and the member API in one loop. `False` if the member
    API stopped by itself.
    """
    main_server = uvicorn.Server(
        uvicorn.Config(
            app, host=settings.host, port=settings.port, timeout_graceful_shutdown=10
        )
    )
    serving = asyncio.create_task(main_server.serve())
    while not main_server.started and not serving.done():
        await asyncio.sleep(0.1)
    if not main_server.started:
        await serving
        return True

    second = _SecondServer(
        uvicorn.Config(
            app.state.member_app,
            lifespan="off",
            access_log=False,
            timeout_keep_alive=KEEP_ALIVE_S,
            timeout_graceful_shutdown=2,
        )
    )
    members = asyncio.create_task(second.serve(sockets=[member_socket]))
    healthy = True
    try:
        await asyncio.wait({serving, members}, return_when=asyncio.FIRST_COMPLETED)
        if not serving.done() and not main_server.should_exit:
            healthy = False
            logger.error(
                "the member API stopped by itself; shutting down",
                exc_info=members.exception(),
            )
            main_server.should_exit = True
        await serving
    finally:
        second.should_exit = True
        await asyncio.wait({members})
    return healthy


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser, settings = _parse_args(Settings.from_env())
    error = _cluster_error(settings)
    if error is not None:
        parser.error(error)

    if settings.join_url is not None:
        from pocket_tts_adapter import member  # imports app.py, as this module does

        member.run(settings)
    elif settings.cluster_port is None:
        uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
    else:
        # Bound before anything loads, so a taken port fails at once.
        member_socket = uvicorn.Config(
            "unused", host=settings.cluster_host, port=settings.cluster_port
        ).bind_socket()
        app = create_app(settings)
        # uvicorn re-raises the signal it shut down on; uvicorn.run swallows
        # the resulting KeyboardInterrupt the same way.
        with contextlib.suppress(KeyboardInterrupt):
            if not asyncio.run(_serve_both(settings, app, member_socket)):
                sys.exit(1)  # non-zero, so systemd's Restart=on-failure applies


if __name__ == "__main__":
    main()
