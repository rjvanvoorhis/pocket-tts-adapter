"""Makes pocket-tts run its per-chunk helper threads on reused threads.

`TTSModel.generate_audio` starts two brand-new `threading.Thread`s for every
chunk of text: one autoregressive generator and one Mimi decoder (see
`_generate` and `_generate_audio_stream_short_text` in
`pocket_tts.models.tts_model`). Each of those threads does real torch work,
and a thread that has done torch work does not give all of its memory back
when it exits -- the allocator's per-thread caches stay committed.

Measured on this service (Windows, CPython 3.14t, torch CPU): about 4.7 MiB
of committed memory left behind per exited thread, so roughly 12 MiB per
chunk and 90-130 MiB per `/synthesize` request. The working set barely
moves, which is why it is easy to miss; the *commit charge* climbs until the
machine's limit is reached and torch fails with `DefaultCPUAllocator: not
enough memory`. A 3.5M-character book died that way a few hundred requests
in. The same work on a long-lived thread leaves nothing behind.

So the threads are kept instead of discarded. `install()` swaps the
`threading` name inside `pocket_tts.models.tts_model` for a proxy whose
`Thread` hands its target to a shared, lazily-grown pool of worker threads.
Nothing else about pocket-tts changes: the same functions run, in the same
order, with the same queues between them. Output matches the unpatched path
as closely as the unpatched path matches itself: same length, samples within
about 3e-6 (pocket-tts is not bit-reproducible run to run, because how many
frames the decoder batches per call depends on thread timing).
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from pocket_tts.models import tts_model

logger = logging.getLogger(__name__)

# An upper bound, not a size: `ThreadPoolExecutor` only starts a thread when
# no idle one is available, so the pool settles at two threads per render
# actually in flight (a generator and a decoder). It must never be the
# limiting factor -- a decoder that got a thread while its generator was
# left queued would wait forever -- so the cap sits far above any worker
# count this service is run with.
_MAX_HELPER_THREADS = 1024

_executor = ThreadPoolExecutor(
    max_workers=_MAX_HELPER_THREADS, thread_name_prefix="pocket-tts-helper"
)


def _log_unhandled(future: Future[Any]) -> None:
    # pocket-tts's own targets catch and report their exceptions through
    # their result queue, so this should never fire. A real `Thread` would
    # have printed an escaped exception rather than swallow it; keep that.
    error = future.exception()
    if error is not None:
        logger.error("pocket-tts helper thread raised", exc_info=error)


class _ReusedThread:
    """The slice of `threading.Thread` that pocket-tts uses, backed by the
    shared pool instead of a new OS thread per instance."""

    def __init__(
        self,
        group: None = None,
        target: Any = None,
        name: str | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        *,
        daemon: bool | None = None,
    ) -> None:
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}
        self._future: Future[Any] | None = None

    def start(self) -> None:
        if self._future is not None:
            raise RuntimeError("threads can only be started once")
        self._future = _executor.submit(self._target, *self._args, **self._kwargs)
        self._future.add_done_callback(_log_unhandled)

    def join(self, timeout: float | None = None) -> None:
        if self._future is not None:
            concurrent.futures.wait([self._future], timeout=timeout)

    def is_alive(self) -> bool:
        return self._future is not None and not self._future.done()


class _ThreadingProxy:
    """Stands in for the `threading` module inside `tts_model`: `Thread` is
    the reusing one, everything else (`Event`, ...) is the real thing."""

    Thread = _ReusedThread

    def __getattr__(self, name: str) -> Any:
        return getattr(threading, name)


def install() -> None:
    """Routes pocket-tts's helper threads through the shared pool.

    Idempotent. Call before any audio is generated.
    """
    if not isinstance(tts_model.threading, _ThreadingProxy):
        tts_model.threading = _ThreadingProxy()  # type: ignore[assignment]
