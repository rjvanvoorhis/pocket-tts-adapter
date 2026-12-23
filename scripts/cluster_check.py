"""End-to-end check of clustering with real processes on 127.0.0.1.

Starts a coordinator and members from the current interpreter's environment,
one replica each of the 18M model, and prints one PASS/FAIL line per check.
Takes a few minutes; run it on an otherwise idle machine.

Usage:
    uv run python scripts/cluster_check.py

The cloned-voice check needs data/voices/english_18m_2026-10/simon.safetensors
and is skipped without it. Logs are kept in the temp directory it prints.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import requests

HOST = "127.0.0.1"
PORT, CLUSTER_PORT = 18000, 18001
BASE = f"http://{HOST}:{PORT}"
CLUSTER = f"http://{HOST}:{CLUSTER_PORT}"
LANGUAGE = "english_18m_2026-10"
CAPACITY = 32
REPO = Path(__file__).resolve().parent.parent
VOICE_FILE = REPO / "data" / "voices" / LANGUAGE / "simon.safetensors"
TEXT = (
    "The lighthouse keeper climbed the spiral stairs for the last time that "
    "evening, counting each step out of habit rather than need. Forty years "
    "of the same ascent had worn the stone treads smooth beneath his boots, "
    "and the brass handrail carried the polish of ten thousand passing hands. "
    "At the top, the great lamp waited in its cage of glass, patient as "
    "always, indifferent to the storm gathering beyond the headland."
)
START_TIMEOUT_S = 600.0


class Check:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.token = secrets.token_hex(16)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("POCKET_TTS_")}
        self.env["POCKET_TTS_CLUSTER_TOKEN"] = self.token
        self.processes: list[subprocess.Popen] = []
        self.pool = ThreadPoolExecutor(max_workers=32)
        self.failures = 0

    # -- processes ------------------------------------------------------------

    def start(self, name: str, *args: str, env: dict[str, str] | None = None) -> subprocess.Popen:
        with (self.tmp / f"{name}.log").open("ab") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from pocket_tts_adapter import main; main()",
                    "--language",
                    LANGUAGE,
                    "--workers",
                    "1",
                    *args,
                ],
                cwd=self.tmp,
                env=env or self.env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        self.processes.append(process)
        return process

    def coordinator(self) -> subprocess.Popen:
        process = self.start(
            "coordinator",
            "--host", HOST,
            "--port", str(PORT),
            "--cluster-host", HOST,
            "--cluster-port", str(CLUSTER_PORT),
            "--voices-dir", str(self.tmp / "voices"),
        )
        self.wait_for(lambda: self.health() is not None, START_TIMEOUT_S, "coordinator")
        return process

    def member(self, name: str, *, env: dict[str, str] | None = None) -> subprocess.Popen:
        return self.start(
            f"member-{name}",
            "--join", CLUSTER,
            "--member-name", name,
            "--member-cache-dir", str(self.tmp / f"cache-{name}"),
            env=env,
        )

    def stop(self, process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    # -- the service ----------------------------------------------------------

    def health(self) -> dict | None:
        try:
            return requests.get(f"{BASE}/health", timeout=10).json()
        except requests.ConnectionError:
            return None

    def find(self, name: str) -> dict | None:
        health = self.health()
        if health is None:
            return None
        return next((m for m in health["cluster"]["members"] if m["name"] == name), None)

    def synthesize(self, voice: str = "alba") -> requests.Response:
        return requests.post(
            f"{BASE}/synthesize", json={"text": TEXT, "voice": voice}, timeout=600
        )

    def submit(self, count: int, voice: str = "alba") -> list[Future[requests.Response]]:
        return [self.pool.submit(self.synthesize, voice) for _ in range(count)]

    def wait_for(self, condition: Callable[[], object], timeout: float, what: str) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            if what == "coordinator" and self.processes[-1].poll() is not None:
                raise RuntimeError("the coordinator exited while starting")
            if time.monotonic() > deadline:
                raise RuntimeError(f"timed out waiting for {what}")
            time.sleep(0.2)

    def all_ok(self, futures: list[Future[requests.Response]]) -> None:
        statuses = [future.result().status_code for future in futures]
        assert set(statuses) == {200}, f"statuses: {statuses}"

    def report(self, label: str, check: Callable[[], None]) -> None:
        started = time.monotonic()
        try:
            check()
        except Exception as exc:
            self.failures += 1
            print(f"FAIL {label}: {type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"PASS {label} ({time.monotonic() - started:.0f}s)", flush=True)

    # -- checks ---------------------------------------------------------------

    def alone(self) -> None:
        self.coordinator_process = self.coordinator()
        health = self.health()
        assert health is not None
        assert health["workers"]["total"] == CAPACITY, health["workers"]
        assert health["models"]["quality"]["workers"]["total"] == CAPACITY
        assert health["cluster"]["enabled"] and not health["cluster"]["members"]
        response = self.synthesize()
        assert response.status_code == 200, response.text
        assert int(response.headers["X-Duration-Ms"]) > 0

    def join_mid_flight(self) -> None:
        futures = self.submit(12)
        self.a = self.member("A")
        completed = 0
        while not all(f.done() for f in futures):
            completed = max(completed, (self.find("A") or {}).get("completed", 0))
            time.sleep(0.2)
        self.all_ok(futures)
        completed = max(completed, (self.find("A") or {}).get("completed", 0))
        assert completed >= 1, "member A completed nothing"

    def cloned_voice(self) -> None:
        before = self.find("A")
        assert before is not None, "member A is not there"
        self.all_ok(self.submit(4, "simon"))
        after = self.find("A")
        assert after is not None and after["completed"] > before["completed"], after
        expected = hashlib.sha256(VOICE_FILE.read_bytes()).hexdigest()
        cached = self.tmp / "cache-A" / LANGUAGE / f"{expected}.safetensors"
        assert cached.is_file(), f"{cached} is missing"
        assert hashlib.sha256(cached.read_bytes()).hexdigest() == expected

    def killed_member(self) -> None:
        futures = self.submit(8)
        self.wait_for(lambda: (self.find("A") or {}).get("busy"), 60, "A to be busy")
        self.a.kill()
        self.a.wait()
        killed = time.monotonic()
        self.wait_for(lambda: self.find("A") is None, 30, "A to disappear")
        print(f"     member A was gone {time.monotonic() - killed:.0f}s after the kill")
        self.all_ok(futures)

    def interrupted_member(self) -> None:
        b = self.member("B")
        self.wait_for(lambda: self.find("B"), START_TIMEOUT_S, "B to join")
        futures = self.submit(8)
        self.wait_for(lambda: (self.find("B") or {}).get("busy"), 60, "B to be busy")
        b.send_signal(signal.SIGINT)
        assert b.wait(120) == 0, f"B exited {b.returncode}"
        self.all_ok(futures)
        assert self.find("B") is None, "B is still listed"

    def refused(self) -> None:
        wrong = secrets.token_hex(16)
        member = self.member("C", env={**self.env, "POCKET_TTS_CLUSTER_TOKEN": wrong})
        assert member.wait(START_TIMEOUT_S) == 2, f"C exited {member.returncode}"
        log = (self.tmp / "member-C.log").read_text(errors="replace")
        assert wrong not in log and self.token not in log, "a token is in the log"
        response = requests.post(
            f"{CLUSTER}/cluster/join",
            headers={"Authorization": f"Bearer {self.token}"},
            json={
                "protocol": 1,
                "name": "D",
                "slots": 1,
                "fingerprint": "0" * 64,
                "model_keys": {"fast": LANGUAGE, "quality": LANGUAGE},
                "versions": {},
            },
            timeout=10,
        )
        assert response.status_code == 409, f"{response.status_code}: {response.text}"

    def client_disconnect(self) -> None:
        body = json.dumps({"text": TEXT, "voice": "alba"}).encode()
        head = (
            f"POST /synthesize HTTP/1.1\r\nHost: {HOST}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode()
        connections = [socket.create_connection((HOST, PORT)) for _ in range(8)]
        try:
            for connection in connections:
                connection.sendall(head + body)
            self.wait_for(
                lambda: self.health()["cluster"]["queued"]["fast"] >= 5, 10, "requests to queue"
            )
        finally:
            for connection in connections:
                connection.close()
        self.wait_for(
            lambda: self.health()["cluster"]["queued"]["fast"] == 0, 5, "the queue to empty"
        )

    def coordinator_restart(self) -> None:
        b2 = self.member("B2")
        self.wait_for(lambda: self.find("B2"), START_TIMEOUT_S, "B2 to join")
        self.stop(self.coordinator_process)
        self.coordinator_process = self.coordinator()
        self.wait_for(lambda: self.find("B2"), 60, "B2 to rejoin")
        self.all_ok(self.submit(6))
        member = self.find("B2")
        assert b2.poll() is None and member is not None and member["completed"] >= 1, member

    def no_gil_warning(self) -> None:
        for path in sorted(self.tmp.glob("*.log")):
            assert "the GIL is enabled" not in path.read_text(errors="replace"), path.name


def main() -> None:
    for port in (PORT, CLUSTER_PORT):
        with socket.socket() as probe:
            if probe.connect_ex((HOST, port)) == 0:
                sys.exit(f"port {port} is already in use")

    tmp = Path(tempfile.mkdtemp(prefix="cluster-check-"))
    print(f"logs: {tmp}", flush=True)
    check = Check(tmp)
    bucket = tmp / "voices" / LANGUAGE
    bucket.mkdir(parents=True)
    has_voice = VOICE_FILE.is_file()
    if has_voice:
        shutil.copy(VOICE_FILE, bucket / VOICE_FILE.name)
    try:
        check.report("1 coordinator alone", check.alone)
        check.report("2 member joins mid-flight", check.join_mid_flight)
        if has_voice:
            check.report("3 cloned voice on a member", check.cloned_voice)
        else:
            print(f"SKIP 3 cloned voice on a member: no {VOICE_FILE}")
        check.report("4 killed member", check.killed_member)
        check.report("5 interrupted member", check.interrupted_member)
        check.report("6 wrong token and fingerprint", check.refused)
        check.report("7 client disconnect", check.client_disconnect)
        check.report("8 coordinator restart", check.coordinator_restart)
        check.report("no GIL warning in any log", check.no_gil_warning)
    finally:
        for process in check.processes:
            check.stop(process)
        check.pool.shutdown(wait=False, cancel_futures=True)
        for directory in [tmp / "voices", *tmp.glob("cache-*")]:
            shutil.rmtree(directory, ignore_errors=True)
    print(f"{check.failures} check(s) failed" if check.failures else "all checks passed")
    sys.exit(1 if check.failures else 0)


if __name__ == "__main__":
    main()
