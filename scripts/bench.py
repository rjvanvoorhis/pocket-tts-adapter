"""Throughput benchmark for a running pocket-tts-adapter service.

Fires batches of concurrent `/synthesize` requests at each concurrency level
and reports aggregate real-time factor (seconds of audio generated per
wall-clock second) per level, so the scaling knee is visible in one run.

One server run covers the whole worker sweep: start the service with
`--workers` at least as high as the largest level (e.g. 16), and a level of
`c` keeps exactly `c` replicas busy -- equivalent to a `c`-worker server.
Comparing configurations that change the loaded model (`--quantize`,
`--language`) still needs a server restart per configuration.

Usage:
    uv run pocket-tts-adapter --language english_18m_2026-10 --workers 16
    uv run python scripts/bench.py [--levels 1,2,4,8,12,16] [--voice alba]

Stdlib only; no dependencies beyond the running service.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

# Sized to match the Rust side's TARGET_SEGMENT_CHARS (1000), so each request
# costs about what one real audiobook segment costs.
DEFAULT_TEXT = (
    "The lighthouse keeper climbed the spiral stairs for the last time that "
    "evening, counting each step out of habit rather than need. Forty years "
    "of the same ascent had worn the stone treads smooth beneath his boots, "
    "and the brass handrail carried the polish of ten thousand passing "
    "hands. At the top, the great lamp waited in its cage of glass, patient "
    "as always, indifferent to the storm gathering beyond the headland. He "
    "trimmed the wick, checked the clockwork, and wound the mechanism until "
    "it ticked with the steady confidence of a heart in good health. Below "
    "him the sea worked itself into a temper, throwing long gray shoulders "
    "against the rocks and falling back with a hiss he could feel through "
    "the floor. Ships would be watching for his light tonight, somewhere "
    "out in all that weather, and the thought settled him the way it always "
    "did. Whatever else changed on the mainland, this remained: the lamp "
    "turning, the beam sweeping its slow circle, and one small, stubborn "
    "star held against the dark."
)


@dataclass(frozen=True)
class RequestResult:
    audio_ms: int
    latency_s: float


@dataclass(frozen=True)
class LevelResult:
    concurrency: int
    requests: int
    wall_s: float
    audio_s: float
    mean_latency_s: float
    p95_latency_s: float

    @property
    def aggregate_rtf(self) -> float:
        """Seconds of audio produced per wall-clock second, all requests."""
        return self.audio_s / self.wall_s

    @property
    def mean_per_request_rtf(self) -> float:
        """How much faster than real time one request ran, on average.

        Includes any time spent queued behind busy replicas, so this falls
        as levels exceed what the server can truly run in parallel even
        while aggregate throughput holds.
        """
        return (self.audio_s / self.requests) / self.mean_latency_s


def get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def synthesize(base_url: str, voice: str, text: str, timeout: float) -> RequestResult:
    body = json.dumps({"text": text, "voice": voice}).encode()
    request = urllib.request.Request(
        f"{base_url}/synthesize",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()  # drain the WAV; only the header matters here
        duration_header = response.headers.get("X-Duration-Ms")
    if duration_header is None:
        raise RuntimeError("/synthesize response is missing the X-Duration-Ms header")
    return RequestResult(audio_ms=int(duration_header), latency_s=time.monotonic() - started)


def run_level(
    base_url: str, voice: str, text: str, timeout: float, concurrency: int, requests: int
) -> LevelResult:
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        started = time.monotonic()
        futures = [
            executor.submit(synthesize, base_url, voice, text, timeout)
            for _ in range(requests)
        ]
        results = [future.result() for future in futures]
        wall_s = time.monotonic() - started
    latencies = sorted(result.latency_s for result in results)
    return LevelResult(
        concurrency=concurrency,
        requests=requests,
        wall_s=wall_s,
        audio_s=sum(result.audio_ms for result in results) / 1000,
        mean_latency_s=statistics.mean(latencies),
        p95_latency_s=latencies[max(0, round(0.95 * len(latencies)) - 1)],
    )


def parse_levels(raw: str) -> list[int]:
    levels = [int(part) for part in raw.split(",") if part.strip()]
    if not levels or any(level < 1 for level in levels):
        raise argparse.ArgumentTypeError("levels must be positive integers, e.g. 1,2,4,8")
    return levels


def main() -> None:
    parser = argparse.ArgumentParser(description="pocket-tts-adapter throughput benchmark")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--voice", default=None, help="voice id (default: first voice the service lists)"
    )
    parser.add_argument(
        "--text-file", default=None, help="file with the text to synthesize per request"
    )
    parser.add_argument(
        "--levels",
        type=parse_levels,
        default=[1, 2, 4, 8, 12, 16],
        help="comma-separated concurrency levels to sweep (default: 1,2,4,8,12,16)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=4,
        help="requests per level = concurrency * rounds (default: 4)",
    )
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="per-request timeout in seconds"
    )
    parser.add_argument("--csv", default=None, help="also append results to this CSV file")
    args = parser.parse_args()

    if args.text_file is not None:
        with open(args.text_file, encoding="utf-8") as file:
            text = file.read().strip()
    else:
        text = DEFAULT_TEXT

    try:
        health = get_json(f"{args.base_url}/health", args.timeout)
    except (urllib.error.URLError, OSError) as exc:
        sys.exit(f"service unreachable at {args.base_url}: {exc}")
    workers = health.get("workers", {}).get("total", "?")
    language = health.get("language", "?")

    voice = args.voice
    if voice is None:
        voices = get_json(f"{args.base_url}/voices", args.timeout)["voices"]
        if not voices:
            sys.exit("service lists no voices; pass --voice explicitly")
        voice = voices[0]["id"]

    max_level = max(args.levels)
    if isinstance(workers, int) and max_level > workers:
        print(
            f"note: level {max_level} exceeds the server's {workers} worker(s); "
            "those levels measure queueing, not extra parallelism",
            file=sys.stderr,
        )

    print(f"server: {args.base_url} (language={language}, workers={workers})")
    print(f"voice: {voice}, text: {len(text)} chars, rounds: {args.rounds}")

    # One concurrent batch at the highest level, so every replica the sweep
    # will touch has paid its first-call costs (voice-state cache fill,
    # lazy torch kernel setup) before anything is timed.
    print(f"warmup: {max_level} request(s)...")
    run_level(args.base_url, voice, text, args.timeout, max_level, max_level)

    header = (
        f"{'conc':>4}  {'reqs':>4}  {'wall s':>7}  {'audio s':>8}  "
        f"{'agg xRT':>8}  {'req xRT':>8}  {'mean lat':>8}  {'p95 lat':>8}  {'scaling':>7}"
    )
    print(header)
    print("-" * len(header))

    results: list[LevelResult] = []
    for level in args.levels:
        result = run_level(
            args.base_url, voice, text, args.timeout, level, level * args.rounds
        )
        results.append(result)
        baseline = results[0]
        # Throughput gained per extra worker, relative to the first level.
        scaling = (result.aggregate_rtf / baseline.aggregate_rtf) / (
            result.concurrency / baseline.concurrency
        )
        print(
            f"{result.concurrency:>4}  {result.requests:>4}  {result.wall_s:>7.1f}  "
            f"{result.audio_s:>8.1f}  {result.aggregate_rtf:>7.1f}x  "
            f"{result.mean_per_request_rtf:>7.1f}x  {result.mean_latency_s:>7.1f}s  "
            f"{result.p95_latency_s:>7.1f}s  {scaling:>6.0%}"
        )

    if args.csv is not None:
        with open(args.csv, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(
                    [
                        "timestamp",
                        "language",
                        "workers",
                        "voice",
                        "text_chars",
                        "concurrency",
                        "requests",
                        "wall_s",
                        "audio_s",
                        "aggregate_rtf",
                        "mean_latency_s",
                        "p95_latency_s",
                    ]
                )
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            for result in results:
                writer.writerow(
                    [
                        stamp,
                        language,
                        workers,
                        voice,
                        len(text),
                        result.concurrency,
                        result.requests,
                        f"{result.wall_s:.2f}",
                        f"{result.audio_s:.2f}",
                        f"{result.aggregate_rtf:.2f}",
                        f"{result.mean_latency_s:.2f}",
                        f"{result.p95_latency_s:.2f}",
                    ]
                )
        print(f"appended {len(results)} row(s) to {args.csv}")


if __name__ == "__main__":
    main()
