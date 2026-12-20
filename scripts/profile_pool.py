"""In-process profiler for the model pool: replica strategy, worker count,
torch thread count, and flow-LM batching headroom.

Complements `bench.py`, which measures a running service over HTTP. This one
runs replicas directly in threads, so it can answer questions the service
can't be configured into -- what deep-copied replicas cost against shared
ones, what happens if torch's intra-op thread count is raised -- without a
restart per data point.

`docs/findings.md` records what this produced on a 16-core box and what was
concluded from it.

Usage:
    uv run python scripts/profile_pool.py --language english --voice simon-large
    uv run python scripts/profile_pool.py --only batching

Benchmarks are worthless on a loaded machine: this refuses to start if
another process is already burning CPU, and skips any sweep point whose
replicas wouldn't fit in RAM.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import gc
import logging
import sys
import threading
import time
from pathlib import Path

import pocket_tts_adapter  # noqa: F401  -- first: blocks triton before torch loads
import torch

from pocket_tts import TTSModel
from pocket_tts.modules.stateful_module import increment_steps, init_states

from pocket_tts_adapter.pool import _clone_sharing_weights
from pocket_tts_adapter.text import chunk_for_model

ROOT = Path(__file__).resolve().parent.parent
# Keep this clear of the machine's free RAM so a sweep point can't push the
# box into swap -- thrashing doesn't just slow the run, it invalidates it.
MEMORY_HEADROOM_GIB = 3.0


# --- Windows memory counters (stdlib only, like bench.py) --------------------

_K32 = ctypes.WinDLL("kernel32") if sys.platform == "win32" else None


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t)
        for name in (
            "PeakWorkingSetSize",
            "WorkingSetSize",
            "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage",
            "PagefileUsage",
            "PeakPagefileUsage",
        )
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ullTotalPhys",
            "ullAvailPhys",
            "ullTotalPageFile",
            "ullAvailPageFile",
            "ullTotalVirtual",
            "ullAvailVirtual",
            "ullAvailExtendedVirtual",
        )
    ]


if _K32 is not None:
    # Without these, ctypes defaults the handle to a C int and the
    # GetCurrentProcess pseudo-handle (-1, widened to 64 bits) overflows it.
    _K32.GetCurrentProcess.restype = ctypes.c_void_p
    _K32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_uint32,
    ]
    _K32.K32GetProcessMemoryInfo.restype = ctypes.c_int


def resident_gib() -> float:
    """This process's working set, or NaN off Windows."""
    if _K32 is None:
        return float("nan")
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    if not _K32.K32GetProcessMemoryInfo(
        _K32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        return float("nan")
    return counters.WorkingSetSize / 2**30


def free_gib() -> float:
    """Physical memory available machine-wide, or NaN off Windows."""
    if _K32 is None:
        return float("nan")
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    _K32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys / 2**30


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    @property
    def ticks(self) -> int:
        return (self.high << 32) | self.low


def _system_times() -> tuple[int, int]:
    """(idle ticks, total ticks) machine-wide."""
    idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
    _K32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    # Kernel time includes idle time, so kernel + user is the whole budget.
    return idle.ticks, kernel.ticks + user.ticks


def warn_if_machine_is_busy(threshold: float = 0.15) -> None:
    """Refuse to start quietly on a loaded box.

    A competing process invalidates every number here, and the failure is
    silent -- the sweep still produces a plausible-looking curve. Worth a
    second of startup to catch.
    """
    print(f"free RAM: {free_gib():.1f} GiB", file=sys.stderr)
    if _K32 is None:
        return
    idle_before, total_before = _system_times()
    time.sleep(1.0)
    idle_after, total_after = _system_times()
    total = total_after - total_before
    busy = 1.0 - (idle_after - idle_before) / total if total else 0.0
    if busy > threshold:
        print(
            f"WARNING: {busy:.0%} of CPU is already busy before this run started. "
            "Close other workloads -- these numbers will understate throughput.",
            file=sys.stderr,
        )
    else:
        print(f"machine is idle ({busy:.0%} CPU in use)", file=sys.stderr)


# --- Workloads ---------------------------------------------------------------


def render_once(model: TTSModel, state, chunks: list[str]) -> float:
    """Seconds of audio produced for one pass over `chunks`."""
    samples = sum(model.generate_audio(state, chunk).shape[-1] for chunk in chunks)
    return samples / model.sample_rate


def run_replicas(
    replicas: list[TTSModel], state, chunks: list[str], rounds: int
) -> tuple[float, float]:
    """Drive every replica concurrently; return (audio seconds, wall seconds)."""
    produced = [0.0]
    lock = threading.Lock()

    def worker(model: TTSModel) -> None:
        total = sum(render_once(model, state, chunks) for _ in range(rounds))
        with lock:
            produced[0] += total

    replicas[0].generate_audio(state, chunks[0])  # pay first-call costs before timing
    started = time.monotonic()
    threads = [threading.Thread(target=worker, args=(model,)) for model in replicas]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return produced[0], time.monotonic() - started


def sweep_replicas(
    base, state, chunks, widths, threads, make, label, weights_gib, rounds
) -> None:
    torch.set_num_threads(threads)
    for width in widths:
        # Shared replicas add no weights; deep copies add one full set each.
        needed = 0.0 if make is _clone_sharing_weights else weights_gib * (width - 1)
        if needed > free_gib() - MEMORY_HEADROOM_GIB:
            print(
                f"{label:>8} {threads:>2} {width:>3}   skipped: needs {needed:.1f} GiB, "
                f"only {free_gib():.1f} GiB free"
            )
            continue
        replicas = [base] + [make(base) for _ in range(width - 1)]
        audio, wall = run_replicas(replicas, state, chunks, rounds)
        print(
            f"{label:>8} {threads:>2} {width:>3} {audio:>8.1f} {wall:>7.1f} "
            f"{audio / wall:>7.1f}x {resident_gib():>7.2f} {free_gib():>7.1f}",
            flush=True,
        )
        del replicas
        gc.collect()


def profile_batching(model: TTSModel, batches: list[int], steps: int = 40) -> None:
    """Cost of one flow-LM decode step as batch size grows.

    The pool runs at batch 1, where the transformer is memory-bandwidth bound.
    If batch 8 costs far less than 8x batch 1, batching queued chunks is worth
    more than any further replica tuning.
    """
    d_model = model.config.flow_lm.transformer.d_model
    layers = model.config.flow_lm.transformer.num_layers
    print(f"\nflow LM decode step, d_model={d_model}, layers={layers}")
    print(f"{'batch':>5} {'ms/step':>9} {'ms/step/seq':>12} {'vs batch 1':>11}")
    baseline_per_sequence = None
    with torch.no_grad():
        for batch in batches:
            state = init_states(model.flow_lm, batch_size=batch, sequence_length=128)
            latents = torch.randn(batch, 1, d_model)
            for _ in range(5):
                model.flow_lm.transformer(latents, state)
                increment_steps(model.flow_lm, state, 1)
            started = time.perf_counter()
            for _ in range(steps):
                model.flow_lm.transformer(latents, state)
                increment_steps(model.flow_lm, state, 1)
            ms = (time.perf_counter() - started) * 1000 / steps
            per_sequence = ms / batch
            baseline_per_sequence = baseline_per_sequence or per_sequence
            print(
                f"{batch:>5} {ms:>9.2f} {per_sequence:>12.2f} "
                f"{baseline_per_sequence / per_sequence:>10.2f}x",
                flush=True,
            )
            del state, latents
            gc.collect()


# --- Entry point -------------------------------------------------------------


def parse_ints(raw: str) -> list[int]:
    return [int(part) for part in raw.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--language", default="english")
    parser.add_argument(
        "--voice",
        default="simon-large",
        help="voice id under --voices-dir, or a path to an audio/safetensors file",
    )
    parser.add_argument("--voices-dir", default=str(ROOT / "data" / "voices"))
    parser.add_argument("--text-file", default=str(ROOT / "sample-data" / "text.txt"))
    parser.add_argument("--workers", type=parse_ints, default=[1, 2, 4, 8, 12, 16, 24, 32])
    parser.add_argument(
        "--copy-workers",
        type=parse_ints,
        default=[4, 8, 16],
        help="worker counts to also measure with deep-copied replicas, for comparison",
    )
    parser.add_argument(
        "--threads",
        type=parse_ints,
        default=[2, 4],
        help="extra torch intra-op thread counts to measure at 8 workers (1 is always measured)",
    )
    parser.add_argument("--batches", type=parse_ints, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--rounds", type=int, default=1, help="renders per replica per point")
    parser.add_argument(
        "--only",
        choices=["replicas", "threads", "batching", "all"],
        default="all",
        help="run just one section",
    )
    args = parser.parse_args()

    logging.getLogger("pocket_tts").setLevel(logging.ERROR)
    logging.basicConfig(level=logging.ERROR)
    warn_if_machine_is_busy()

    base = TTSModel.load_model(language=args.language)
    source = Path(args.voices_dir) / f"{args.voice}.safetensors"
    state = base.get_state_for_audio_prompt(
        source if source.exists() else args.voice, truncate=True
    )
    weights_gib = sum(p.numel() * p.element_size() for p in base.parameters()) / 2**30
    print(
        f"{args.language}: {sum(p.numel() for p in base.parameters()) / 1e6:.1f}M params, "
        f"{weights_gib * 1024:.0f} MiB weights, torch threads={torch.get_num_threads()}, "
        f"resident {resident_gib():.2f} GiB"
    )
    chunks = chunk_for_model(base, Path(args.text_file).read_text(encoding="utf-8"))
    print(f"text: {len(chunks)} chunks, rounds: {args.rounds}")

    if args.only in ("replicas", "threads", "all"):
        print(
            f"\n{'mode':>8} {'T':>2} {'W':>3} {'audio s':>8} {'wall s':>7} "
            f"{'agg xRT':>8} {'rss GiB':>7} {'free':>7}"
        )
    if args.only in ("replicas", "all"):
        sweep_replicas(
            base, state, chunks, args.workers, 1, _clone_sharing_weights, "shared",
            weights_gib, args.rounds,
        )
        sweep_replicas(
            base, state, chunks, args.copy_workers, 1, copy.deepcopy, "deepcopy",
            weights_gib, args.rounds,
        )
    if args.only in ("threads", "all"):
        for threads in args.threads:
            sweep_replicas(
                base, state, chunks, [8], threads, _clone_sharing_weights, "shared",
                weights_gib, args.rounds,
            )
        torch.set_num_threads(1)
    if args.only in ("batching", "all"):
        profile_batching(base, args.batches)


if __name__ == "__main__":
    main()
