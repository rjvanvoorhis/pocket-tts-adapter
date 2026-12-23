"""Finds the worker count that renders fastest on this machine.

More workers is not faster: past some point they compete for the same cores
and memory, and total speed falls. Where that happens depends on the machine,
so measure it on each one:

    uv run python scripts/tune_workers.py

It needs nothing but the repo (the model is downloaded on first use), starts
no server, joins no cluster and changes no settings: it prints the
POCKET_TTS_WORKERS line to use. Takes roughly 5 to 10 minutes. Close heavy
programs first, stop any adapter running on this machine, and leave a laptop
plugged in, as it will be when it renders.

How it works: warm the machine up, since a hot laptop is slower than a cold
one; try 1, 2, 3... workers until speed has clearly fallen; then measure the
best count and its neighbours again and average. Speed is seconds of audio
made per second, over all workers.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import statistics
import sys
import threading
import time

# Imported before torch or pocket_tts: the package blocks triton, which would
# turn the GIL back on.
from pocket_tts_adapter.config import Settings
from pocket_tts_adapter.pool import ModelPool
from pocket_tts_adapter.text import chunk_for_model
from pocket_tts_adapter.voices import BUILTIN_VOICES

# Short sentences, so chunks finish often and a brief window measures well.
TEXT = (
    "The lighthouse keeper climbed the spiral stairs for the last time that "
    "evening, counting each step out of habit rather than need. Forty years of "
    "the same ascent had worn the stone treads smooth beneath his boots. At the "
    "top, the great lamp waited in its cage of glass, patient as always."
)
SETTLE_S = 4.0  # after starting the workers, before measuring
FALLEN = 0.92  # "clearly slower" than the best count so far
TIE = 0.98  # closer than this is noise: prefer fewer workers
LIGHTER = 0.93  # still worth offering as the lighter choice


class Bench:
    def __init__(self, pool: ModelPool, voice: str) -> None:
        self._pool = pool
        self._state = pool.run_sync(lambda model: model.get_state_for_audio_prompt(voice))
        self._lock = threading.Lock()

    def speed(self, workers: int, seconds: float) -> float:
        """Seconds of audio per second with `workers` replicas kept busy."""
        chunks: list[tuple[float, float, float]] = []  # start, end, seconds of audio
        errors: list[BaseException] = []
        stop = threading.Event()

        def render(model) -> None:
            texts = chunk_for_model(model, TEXT)
            while True:
                for text in texts:
                    if stop.is_set():
                        return
                    started = time.monotonic()
                    audio = model.generate_audio(self._state, text)
                    ended = time.monotonic()
                    with self._lock:
                        chunks.append((started, ended, audio.numel() / model.sample_rate))

        def work() -> None:
            try:
                self._pool.run_sync(render)
            except BaseException as exc:
                errors.append(exc)
                stop.set()

        threads = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
        for thread in threads:
            thread.start()
        stop.wait(SETTLE_S)
        begin = time.monotonic()
        stop.wait(seconds)
        end = time.monotonic()
        stop.set()
        # Every chunk running when the window closed is finished and counted,
        # by the share of it that fell inside the window.
        for thread in threads:
            while thread.is_alive():
                thread.join(0.5)  # short waits, so Ctrl-C works on Windows
        if errors:
            raise errors[0]
        return sum(
            audio * max(0.0, min(ended, end) - max(started, begin)) / (ended - started)
            for started, ended, audio in chunks
        ) / (end - begin)


def pick(results: dict[int, float]) -> tuple[int, int]:
    """The count to use, and the fewest workers that are nearly as fast."""
    best = max(results.values())
    recommended = min(n for n, speed in results.items() if speed >= best * TIE)
    lighter = min(n for n, speed in results.items() if speed >= best * LIGHTER)
    return recommended, lighter


def sweep(bench: Bench, limit: int, seconds: float) -> dict[int, float]:
    runs: dict[int, list[float]] = {}

    def measure(workers: int) -> float:
        speed = bench.speed(workers, seconds)
        runs.setdefault(workers, []).append(speed)
        print(f"{workers:>7}  {speed:>5.2f}x", flush=True)
        return speed

    print(f"{'workers':>7}  {'speed':>6}")
    best = 0.0
    fallen = 0
    # Every count up to 8, then every other one: the curve is flatter there.
    for workers in [n for n in range(1, limit + 1) if n <= 8 or n % 2 == 0 or n == limit]:
        speed = measure(workers)
        fallen = fallen + 1 if speed < best * FALLEN else 0
        best = max(best, speed)
        if fallen == 2:
            break

    print("again, around the best:")
    top = max(runs, key=lambda n: runs[n][0])
    for workers in range(min(top + 1, limit), max(top - 2, 0), -1):
        measure(workers)
        if len(runs[workers]) == 1:  # skipped by the first pass
            measure(workers)
    # Compare only counts measured twice: one lucky window shouldn't win.
    return {n: statistics.mean(speeds) for n, speeds in sorted(runs.items()) if len(speeds) > 1}


def main() -> None:
    logical = os.cpu_count() or 4
    parser = argparse.ArgumentParser(
        description="Finds the POCKET_TTS_WORKERS value that renders fastest on this machine."
    )
    parser.add_argument(
        "--model",
        choices=("quality", "fast"),
        default="quality",
        help="which model to tune for (default: quality)",
    )
    parser.add_argument(
        "--voice", choices=sorted(BUILTIN_VOICES), default="alba", metavar="NAME",
        help="built-in voice to render with (default: alba); it hardly affects speed",
    )
    parser.add_argument(
        "--max-workers", type=int, default=min(logical, 24),
        help="never try more than this (default: this machine's CPU threads, at most 24)",
    )
    parser.add_argument(
        "--seconds", type=float, default=20.0, help="how long to measure each count (default: 20)"
    )
    parser.add_argument(
        "--soak", type=float, default=60.0,
        help="seconds of rendering to warm the machine up first (default: 60)",
    )
    args = parser.parse_args()
    if args.max_workers < 1 or args.seconds < 5 or args.soak < 0:
        parser.error("--max-workers must be at least 1, --seconds at least 5, --soak at least 0")

    logging.basicConfig(level=logging.WARNING)
    if hasattr(os, "getloadavg"):  # not on Windows
        load = os.getloadavg()[0]
        if load > logical * 0.15:
            print(
                f"warning: this machine is already busy (load {load:.1f}); the result may be "
                "wrong. Stop other heavy programs, including any running adapter.",
                file=sys.stderr,
            )

    settings = Settings.from_env()
    language = settings.language or getattr(settings, f"{args.model}_language")
    print(f"loading {language} (downloaded on first use)...", flush=True)
    pool = ModelPool.load(
        dataclasses.replace(settings, language=language, workers=args.max_workers)
    )
    # Checked after loading, because an imported module can turn it back on.
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)
    if gil_enabled():
        sys.exit(
            "The GIL is on, so workers can't run in parallel and there is nothing to tune. "
            "Run this with `uv run` from the repo, which uses free-threaded Python."
        )

    bench = Bench(pool, args.voice)
    if args.soak:
        print(f"warming up for {args.soak:.0f}s...", flush=True)
        bench.speed(max(1, min(args.max_workers, logical // 2)), args.soak)

    results = sweep(bench, args.max_workers, args.seconds)
    recommended, lighter = pick(results)
    print("\naverage: " + ", ".join(f"{n} = {speed:.2f}x" for n, speed in results.items()))
    print(
        f"\nUse {recommended} worker(s): {results[recommended]:.1f}x real time on the "
        f"{args.model} model in this test (a real book may be somewhat slower)."
        f"\n\n    POCKET_TTS_WORKERS={recommended}\n"
    )
    print("Put that line in cluster.env (for a member) or set it in the environment.")
    if lighter < recommended:
        loss = 1 - results[lighter] / results[recommended]
        print(
            f"If you use this machine while it renders, {lighter} leaves more CPU free "
            f"and is only {loss:.0%} slower."
        )
    if recommended == args.max_workers and args.max_workers < logical:
        print("That is the most this run tried; raise --max-workers to look further.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        sys.stderr.flush()
        os._exit(130)  # don't wait for renders in flight
