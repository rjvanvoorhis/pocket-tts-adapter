"""A fixed-size pool of `TTSModel` replicas shared across requests.

A single `TTSModel` instance is documented as not thread-safe (see
`pocket_tts.models.tts_model.TTSModel.generate_audio`), so handling more than
one request at a time means running several independent copies and handing
each request whichever copy is free -- not serializing everything behind one
lock on a single model.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import logging
import queue
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import torch

from pocket_tts import TTSModel

from pocket_tts_adapter import thread_reuse
from pocket_tts_adapter.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T")


class ModelPool:
    """Round-robins work across independent `TTSModel` replicas.

    All replicas are loaded from the same weights, so they're interchangeable
    from a caller's perspective -- a request just wants *a* free model, not a
    specific one.
    """

    def __init__(self, instances: list[TTSModel]) -> None:
        if not instances:
            raise ValueError("ModelPool needs at least one TTSModel instance")
        self.total = len(instances)
        self.sample_rate = instances[0].sample_rate
        self._queue: queue.Queue[TTSModel] = queue.Queue()
        for instance in instances:
            self._queue.put(instance)
        self._executor = ThreadPoolExecutor(
            max_workers=self.total, thread_name_prefix="pocket-tts-worker"
        )

    @classmethod
    def load(cls, settings: Settings) -> ModelPool:
        """Loads one model from weights, then clones it `workers - 1` times
        with the weights shared rather than copied.

        Cloning beats re-running `TTSModel.load_model` per replica (the copies
        skip the disk/network read), and sharing the weight tensors beats a
        plain deep copy: generation never writes to them. Every mutable thing
        lives in the `ModelState` passed into `generate_audio`, which it deep
        copies per chunk anyway -- the module tree is read-only, so one set of
        weights serves every replica.

        For the 100M English model that is the difference between 418 MiB of
        weights and `workers` x 418 MiB: a measured 1.15 GiB resident at 8
        workers against 4.73 GiB deep-copied, which is what makes a pool
        bigger than 8 fit on a 32 GiB machine at all. Throughput is unchanged
        (11.8x vs 11.4x real-time aggregate) and output is bit-identical.
        """
        # Before any audio is generated: pocket-tts would otherwise start two
        # new threads per chunk, each leaving committed memory behind on exit
        # until a long book exhausts the machine (see `thread_reuse.py`).
        thread_reuse.install()
        logger.info(
            "loading pocket-tts model (language=%s, config=%s, workers=%d)",
            settings.language,
            settings.config_path,
            settings.workers,
        )
        first = TTSModel.load_model(
            language=settings.language,
            config=settings.config_path,
            quantize=settings.quantize,
        )
        instances = [first] + [_clone_sharing_weights(first) for _ in range(settings.workers - 1)]
        # pocket-tts sets this to 1 when imported (tts_model.py). Left at
        # torch's default of one thread per core it would be catastrophic
        # here, not merely wasteful: every replica would open its own
        # intra-op pool over the same cores, and this workload is one small
        # matmul per 80ms audio frame, far too little work to divide.
        # Measured on the 100M model at 8 workers: 11.8x real-time aggregate
        # at one thread, 5.0x at two, 5.6x at four.
        if torch.get_num_threads() != 1:
            logger.warning(
                "torch intra-op threads is %d, not 1; expect roughly half the "
                "throughput from %d replicas contending over the same cores",
                torch.get_num_threads(),
                settings.workers,
            )
        # Replicas only run in parallel on a free-threaded interpreter with
        # the GIL actually off. Any extension module that doesn't declare
        # free-threading support re-enables it at import -- notably triton,
        # which the CUDA torch wheel drags in (hence the CPU-only torch pin
        # in pyproject.toml). With the GIL on, the pool serializes on Python
        # dispatch: both tiers collapse to the same ~0.5x real-time per
        # replica regardless of model size.
        gil_check = getattr(sys, "_is_gil_enabled", None)
        if gil_check is None or gil_check():
            logger.warning(
                "the GIL is enabled; %d replicas will serialize instead of "
                "running in parallel. Run on free-threaded Python and check "
                "for a module that re-enabled it (e.g. triton from a CUDA "
                "torch build; run with -W default to see which)",
                settings.workers,
            )
        logger.info("loaded %d model replica(s)", len(instances))
        return cls(instances)

    @property
    def busy(self) -> int:
        return self.total - self._queue.qsize()

    async def run(self, fn: Callable[[TTSModel], T]) -> T:
        """Runs `fn` on whichever pooled replica is next free.

        Blocks on a worker thread (never the event loop) until one is
        available, so a caller behind the pool's capacity just waits its
        turn rather than failing.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.run_sync, fn)

    def run_sync(self, fn: Callable[[TTSModel], T]) -> T:
        """`run` for a caller that already has its own thread: blocks it until
        a replica is free.
        """
        instance = self._queue.get()
        try:
            return fn(instance)
        finally:
            self._queue.put(instance)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)


def _clone_sharing_weights(model: TTSModel) -> TTSModel:
    """A separate `TTSModel` object over the same parameter and buffer tensors.

    Seeding the deepcopy memo with every tensor mapped to itself makes
    `copy.deepcopy` hand those back untouched while still rebuilding the rest
    of the object graph, so replicas stay independent Python objects (nothing
    relies on them sharing attributes) without duplicating the weights.
    """
    memo = {id(t): t for t in itertools.chain(model.parameters(), model.buffers())}
    return copy.deepcopy(model, memo)
