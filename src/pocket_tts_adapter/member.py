"""`pocket-tts-adapter --join <url>`: renders segments for a coordinator
(see `cluster.py`). No HTTP server; each replica has a thread that long-polls
for a segment, renders it and posts the WAV back, while the main thread joins
and heartbeats.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import logging
import os
import platform
import re
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import FrameType
from typing import NoReturn
from urllib.parse import quote

import requests
import torch

from pocket_tts import TTSModel

from pocket_tts_adapter.app import _TIERS, _model_key, _tier_languages
from pocket_tts_adapter.audio import duration_ms, encode_wav
from pocket_tts_adapter.cluster import HEARTBEAT_S, POLL_S, PROTOCOL
from pocket_tts_adapter.config import Settings
from pocket_tts_adapter.pool import ModelPool
from pocket_tts_adapter.render import fingerprint, render_utterance
from pocket_tts_adapter.voice_cache import VoiceStateCache
from pocket_tts_adapter.voices import BUILTIN_VOICES

logger = logging.getLogger(__name__)

_RETRY_S = 5.0
_MAX_ERRORS_IN_A_ROW = 5
_RESULT_ATTEMPTS = 3
_SHA256 = re.compile(r"[0-9a-f]{64}")


class Member:
    def __init__(self, settings: Settings) -> None:
        assert settings.join_url is not None and settings.cluster_token is not None
        self._url = settings.join_url.rstrip("/")
        self._token = settings.cluster_token
        self._name = settings.member_name[:64]
        self._cache_dir = settings.member_cache_dir
        self._fingerprint = fingerprint(settings)

        # Loaded exactly as the coordinator's lifespan does it: one pool per
        # distinct language.
        tier_languages = _tier_languages(settings)
        self._pools: list[tuple[ModelPool, list[str]]] = []
        for language in dict.fromkeys(tier_languages.values()):
            pool = ModelPool.load(dataclasses.replace(settings, language=language))
            tiers = [tier for tier, lang in tier_languages.items() if lang == language]
            self._pools.append((pool, tiers))
        self._model_keys = {
            tier: _model_key(settings, tier_languages[tier]) for tier in _TIERS
        }
        # Per tier, which is how the coordinator counts capacity.
        self._slots = min(self._pools[0][0].total, 256)

        self._voice_states = VoiceStateCache(settings.voice_cache_size)
        self._download_lock = threading.Lock()

        self._joined = threading.Event()
        self._stop = threading.Event()  # leaving: take no more segments
        self._member_id = ""
        self._heartbeat_s = HEARTBEAT_S
        self._poll_s = POLL_S
        self._status = ""
        self._signals = 0
        self._broken = False  # too many render errors

        self._lock = threading.Lock()  # guards everything below
        self._held: set[str] = set()
        self._errors_in_a_row = 0
        self._segments = 0
        self._audio_s = 0.0

    # -- main thread ----------------------------------------------------------

    def run(self) -> None:
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)
        session = self._session()
        workers = [
            threading.Thread(
                target=self._work, args=(pool, tiers), name=f"member-{tiers[0]}-{i}", daemon=True
            )
            for pool, tiers in self._pools
            for i in range(pool.total)
        ]
        for worker in workers:
            worker.start()

        next_beat = 0.0
        left = False
        while True:
            if self._signals >= 2:
                self._leave(session, abandon=True)
                self._exit(1)
            if self._broken:
                logger.error(
                    "%d renders failed in a row; something is wrong with this machine",
                    _MAX_ERRORS_IN_A_ROW,
                )
                self._stop.set()
                self._leave(session, abandon=True)
                self._exit(1)
            if self._signals and not self._stop.is_set():
                self._stop.set()
                with self._lock:
                    held = len(self._held)
                logger.info(
                    "finishing %d segment(s); press Ctrl-C again to leave now", held
                )
                next_beat = 0.0
            if self._stop.is_set():
                if not left and self._joined.is_set():
                    left = self._leave(session, abandon=False)
                if not any(worker.is_alive() for worker in workers):
                    break
            if time.monotonic() >= next_beat:
                next_beat = time.monotonic() + self._beat(session)
            # Short steps: on Windows a long wait holds up Ctrl-C.
            time.sleep(0.2)

        self._log_totals()
        for pool, _ in self._pools:
            pool.shutdown()

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        self._signals += 1

    def _beat(self, session: requests.Session) -> float:
        """Joins or heartbeats; returns how long to wait before the next one."""
        try:
            if self._joined.is_set():
                return self._heartbeat(session)
            if self._stop.is_set():
                return self._heartbeat_s
            return self._join(session)
        except (requests.RequestException, ValueError, KeyError) as exc:
            self._report(f"cannot reach the coordinator ({type(exc).__name__})")
            return _RETRY_S

    def _join(self, session: requests.Session) -> float:
        response = session.post(
            f"{self._url}/cluster/join",
            json={
                "protocol": PROTOCOL,
                "name": self._name,
                "slots": self._slots,
                "fingerprint": self._fingerprint,
                "model_keys": self._model_keys,
                "versions": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "pocket-tts": importlib.metadata.version("pocket-tts"),
                },
            },
            timeout=10,
        )
        self._check_final(response)
        if response.status_code != 200:
            self._report(f"coordinator answered {response.status_code} to join")
            return _RETRY_S
        answer = response.json()
        self._member_id = answer["member_id"]
        self._heartbeat_s = answer["heartbeat_s"]
        self._poll_s = answer["poll_s"]
        self._joined.set()
        self._report(f"joined {self._url} as {self._name!r}")
        return self._heartbeat_s

    def _heartbeat(self, session: requests.Session) -> float:
        with self._lock:
            held = sorted(self._held)
        response = session.post(
            f"{self._url}/cluster/heartbeat",
            json={"member_id": self._member_id, "held": held},
            timeout=5,
        )
        self._check_final(response)
        if response.status_code == 404:
            self._joined.clear()
            if self._stop.is_set():
                return self._heartbeat_s
            self._report("the coordinator no longer knows us; rejoining")
            return 0.0
        if response.status_code != 204:
            self._report(f"coordinator answered {response.status_code} to a heartbeat")
            return _RETRY_S
        self._report(f"joined {self._url} as {self._name!r}")
        return self._heartbeat_s

    def _report(self, status: str) -> None:
        """Logs only changes, so an unreachable coordinator isn't a flood."""
        if status != self._status:
            self._status = status
            logger.info(status)

    def _check_final(self, response: requests.Response) -> None:
        if response.status_code not in (401, 409):
            return
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = response.reason
        logger.error("the coordinator refused us (%d): %s", response.status_code, detail)
        self._exit(2)

    def _leave(self, session: requests.Session, *, abandon: bool) -> bool:
        if not self._joined.is_set():
            return False
        try:
            response = session.post(
                f"{self._url}/cluster/leave",
                json={"member_id": self._member_id, "abandon": abandon},
                timeout=2 if abandon else 5,
            )
        except requests.RequestException as exc:
            logger.warning("could not tell the coordinator we're leaving (%s)", type(exc).__name__)
            return False
        return response.status_code == 204

    def _exit(self, code: int) -> NoReturn:
        """Exits without waiting for renders in flight."""
        self._log_totals()
        logging.shutdown()
        sys.stdout.flush()
        os._exit(code)

    def _log_totals(self) -> None:
        with self._lock:
            logger.info(
                "rendered %d segment(s), %.1fs of audio", self._segments, self._audio_s
            )

    # -- worker threads -------------------------------------------------------

    def _session(self) -> requests.Session:
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {self._token}"
        return session

    def _work(self, pool: ModelPool, tiers: list[str]) -> None:
        session = self._session()
        while not self._stop.is_set():
            if not self._joined.wait(0.5):
                continue
            try:
                self._lease_one(session, pool, tiers)
            except Exception:
                logger.exception("worker failed")
                self._stop.wait(_RETRY_S)

    def _lease_one(self, session: requests.Session, pool: ModelPool, tiers: list[str]) -> None:
        member_id = self._member_id
        try:
            response = session.post(
                f"{self._url}/cluster/lease",
                json={"member_id": member_id, "tiers": tiers},
                timeout=self._poll_s + 10,
            )
        except requests.RequestException:
            self._stop.wait(_RETRY_S)  # the main thread reports it
            return
        if response.status_code == 204:
            return
        if response.status_code != 200:
            # 404: the main thread is about to rejoin.
            self._stop.wait(1.0 if response.status_code == 404 else _RETRY_S)
            return

        task = response.json()
        task_id = task["task_id"]
        # Listed in heartbeats until the coordinator has the outcome.
        with self._lock:
            self._held.add(task_id)
        try:
            if self._stop.is_set():
                session.post(
                    f"{self._url}/cluster/tasks/{task_id}/release",
                    json={"member_id": member_id},
                    timeout=10,
                )
            else:
                self._render(session, pool, member_id, task)
        finally:
            with self._lock:
                self._held.discard(task_id)

    def _render(
        self, session: requests.Session, pool: ModelPool, member_id: str, task: dict
    ) -> None:
        task_id, tier = task["task_id"], task["tier"]
        started = time.monotonic()
        try:
            model_key = self._model_keys[tier]
            source, voice_key = self._voice(session, model_key, task["voice"])

            def render(model: TTSModel) -> tuple[bytes, int]:
                state = self._voice_states.get(model_key, voice_key)
                if state is None:
                    state = model.get_state_for_audio_prompt(source, truncate=True)
                    self._voice_states.put(model_key, voice_key, state)
                audio = render_utterance(model, state, task["text"])
                rate = pool.sample_rate
                return encode_wav(audio, rate), duration_ms(audio, rate)

            wav, audio_ms = pool.run_sync(render)
        except Exception as exc:
            logger.exception("segment %s failed", task_id)
            self._post_error(session, member_id, task_id, f"{type(exc).__name__}: {exc}"[:500])
            return
        taken = time.monotonic() - started
        with self._lock:
            self._errors_in_a_row = 0
        if not self._post_result(session, member_id, task_id, wav):
            return
        audio_s = audio_ms / 1000
        with self._lock:
            self._segments += 1
            self._audio_s += audio_s
        logger.info(
            "%s: %.1fs of audio in %.1fs (%.1fx)", tier, audio_s, taken, audio_s / taken
        )

    def _voice(
        self, session: requests.Session, model_key: str, voice: dict
    ) -> tuple[str | Path, str]:
        """What to load the voice's state from, and its cache key. Cloned
        voices are always the coordinator's file, matched by hash; this
        machine's own voices directory is never read.
        """
        sha256 = voice["sha256"]
        if sha256 is None:
            if voice["id"] not in BUILTIN_VOICES:
                raise ValueError(f"not a built-in voice: {voice['id']!r}")
            return voice["id"], voice["id"]
        if not _SHA256.fullmatch(sha256):
            raise ValueError("malformed voice hash")

        path = self._cache_dir / model_key / f"{sha256}.safetensors"
        with self._download_lock:
            if not path.is_file():
                self._download(session, model_key, sha256, path)
        return path, sha256

    def _download(
        self, session: requests.Session, model_key: str, sha256: str, path: Path
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{self._url}/cluster/voices/{quote(model_key, safe='')}/{sha256}"
        temp: Path | None = None
        try:
            digest = hashlib.sha256()
            with session.get(url, stream=True, timeout=60) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, suffix=".part", delete=False
                ) as file:
                    temp = Path(file.name)
                    for chunk in response.iter_content(1 << 20):
                        digest.update(chunk)
                        file.write(chunk)
            if digest.hexdigest() != sha256:
                raise ValueError("downloaded voice file does not match its hash")
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def _post_result(
        self, session: requests.Session, member_id: str, task_id: str, wav: bytes
    ) -> bool:
        for attempt in range(1, _RESULT_ATTEMPTS + 1):
            try:
                response = session.post(
                    f"{self._url}/cluster/tasks/{task_id}/result",
                    params={"member_id": member_id},
                    data=wav,
                    headers={"Content-Type": "audio/wav"},
                    timeout=60,
                )
            except (requests.ConnectionError, requests.Timeout):
                if attempt < _RESULT_ATTEMPTS:
                    time.sleep(2)
                continue
            if response.status_code == 204:
                return True
            logger.warning(
                "the coordinator did not take segment %s (%d); discarding it",
                task_id,
                response.status_code,
            )
            return False
        # No longer listed in heartbeats, so the coordinator will requeue it.
        logger.warning("could not deliver segment %s; discarding it", task_id)
        return False

    def _post_error(
        self, session: requests.Session, member_id: str, task_id: str, detail: str
    ) -> None:
        with self._lock:
            self._errors_in_a_row += 1
            broken = self._errors_in_a_row >= _MAX_ERRORS_IN_A_ROW
        try:
            session.post(
                f"{self._url}/cluster/tasks/{task_id}/error",
                json={"member_id": member_id, "detail": detail},
                timeout=10,
            )
        except requests.RequestException as exc:
            logger.warning("could not report the failure (%s)", type(exc).__name__)
        # After the report, so the main thread's /leave doesn't get there first.
        if broken:
            self._broken = True


def run(settings: Settings) -> None:
    Member(settings).run()
