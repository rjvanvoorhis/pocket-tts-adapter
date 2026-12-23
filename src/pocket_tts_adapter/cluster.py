"""The coordinator side of clustering: one queue of segments that local
replicas and remote members both pull from, and the HTTP API members use.

A segment handed out by `Hub.take` must always end in `complete`,
`fail_local`, a requeue or `cancel`: the caller of `/synthesize` waits with no
timeout, so a lost segment hangs a book forever. For members, which can crash
or sleep at any moment, `Hub.reap` is the backstop.

Must not import torch or pocket_tts.
"""

from __future__ import annotations

import asyncio
import hmac
import io
import logging
import secrets
import time
import wave
from collections import deque
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

PROTOCOL = 1

LOCAL = "local"
HEARTBEAT_S = 5.0  # members send one this often
MEMBER_TIMEOUT_S = 20.0  # silent this long: gone
# How long the member API keeps an idle connection open. Must be well above
# HEARTBEAT_S: uvicorn's default is also 5 s, so it would close the connection
# just as the next heartbeat is sent on it.
KEEP_ALIVE_S = 60
LEASE_GRACE_S = 15.0  # a lease older than this must appear in heartbeats
LEASE_MAX_S = 600.0  # a render longer than this is stuck
POLL_S = 20.0  # long-poll length
MAX_LOSSES = 3
MAX_RESULT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class VoiceRef:
    id: str
    model_key: str
    sha256: str | None  # None: built-in


@dataclass(frozen=True)
class Clip:
    wav: bytes
    duration_ms: int


@dataclass(eq=False)
class Task:
    id: str
    tier: str
    text: str
    voice: VoiceRef
    future: asyncio.Future[Clip]
    holder: str | None = None  # None: queued. LOCAL, or a member id
    held_since: float = 0.0
    losses: int = 0
    local_only: bool = False


@dataclass(eq=False)
class Member:
    id: str
    name: str
    slots: int
    last_seen: float
    draining: bool = False
    completed: int = 0


class Hub:
    """Single event loop, no locks except one `asyncio.Condition`. Every
    method but `take` is synchronous, so each state change is atomic and
    can't be interrupted by a cancellation.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._changed = asyncio.Condition()
        self._wakers: set[asyncio.Task[None]] = set()
        self._queue: deque[Task] = deque()
        self._held: dict[str, Task] = {}  # in the order they were taken
        self._members: dict[str, Member] = {}
        self._reported: dict[str, set[str]] = {}  # each member's latest heartbeat

    # -- segments -----------------------------------------------------------

    def submit(self, tier: str, text: str, voice: VoiceRef) -> Task:
        task = Task(
            id=secrets.token_hex(8),
            tier=tier,
            text=text,
            voice=voice,
            future=asyncio.get_running_loop().create_future(),
        )
        self._queue.append(task)
        self._wake()
        return task

    async def take(self, tiers: Collection[str], holder: str) -> Task | None:
        """The first queued task `holder` may run, waiting for one if need be.
        `None` if `holder` is a member that is draining or gone. Callers bound
        the wait with `asyncio.timeout`.
        """
        async with self._changed:
            while True:
                if holder != LOCAL:
                    member = self._members.get(holder)
                    if member is None or member.draining:
                        return None
                for task in self._queue:
                    if task.tier in tiers and (holder == LOCAL or not task.local_only):
                        # No await from here to the return, or a timeout
                        # could lose the task.
                        self._queue.remove(task)
                        task.holder = holder
                        task.held_since = self._clock()
                        self._held[task.id] = task
                        return task
                await self._changed.wait()

    def held_by(self, task_id: str, holder: str) -> Task | None:
        task = self._held.get(task_id)
        return task if task is not None and task.holder == holder else None

    def complete(self, task_id: str, holder: str, clip: Clip) -> bool:
        task = self.held_by(task_id, holder)
        if task is None:
            return False
        del self._held[task_id]
        if not task.future.done():
            task.future.set_result(clip)
        member = self._members.get(holder)
        if member is not None:
            member.completed += 1
            self._drop_if_drained(holder)
        return True

    def fail_local(self, task: Task, exc: BaseException) -> None:
        """The only way a render error reaches a caller."""
        if self._held.get(task.id) is not task:
            return  # cancelled: nobody is waiting
        del self._held[task.id]
        if not task.future.done():
            task.future.set_exception(exc)

    def member_error(self, task_id: str, member_id: str, detail: str) -> bool:
        task = self.held_by(task_id, member_id)
        if task is None:
            return False
        logger.warning(
            "member %s failed segment %s: %s", self._name(member_id), task_id, detail
        )
        task.local_only = True
        self._requeue([task], "member error")
        self._drop_if_drained(member_id)
        return True

    def release(self, task_id: str, member_id: str) -> None:
        task = self.held_by(task_id, member_id)
        if task is None:
            return
        self._requeue([task], "released")
        self._drop_if_drained(member_id)

    def cancel(self, task: Task) -> None:
        """Forgets a task, queued or held; a late result is then refused. A
        no-op once the task has finished.
        """
        if self._held.get(task.id) is task:
            del self._held[task.id]
            if task.holder is not None:
                self._drop_if_drained(task.holder)
        elif task in self._queue:
            self._queue.remove(task)

    # -- members ------------------------------------------------------------

    def join(self, name: str, slots: int) -> Member:
        member = Member(
            id=secrets.token_hex(8), name=name, slots=slots, last_seen=self._clock()
        )
        self._members[member.id] = member
        self._reported[member.id] = set()
        logger.info("member %s joined with %d slot(s)", name, slots)
        return member

    def known(self, member_id: str) -> bool:
        return member_id in self._members

    def heartbeat(self, member_id: str, held: set[str]) -> bool:
        member = self._members.get(member_id)
        if member is None:
            return False
        member.last_seen = self._clock()
        self._reported[member_id] = held
        return True

    def leave(self, member_id: str, abandon: bool) -> None:
        member = self._members.get(member_id)
        if member is None:
            return
        logger.info("member %s is leaving%s", member.name, " now" if abandon else "")
        member.draining = True
        if abandon:
            self._requeue(self._tasks_of(member_id), "member left")
        self._drop_if_drained(member_id)
        self._wake()  # ends the member's waiting polls

    def reap(self) -> None:
        """Requeues as lost whatever members can no longer be trusted to
        finish. Never touches `LOCAL`.
        """
        now = self._clock()
        for member in list(self._members.values()):
            silent = now - member.last_seen
            if silent >= MEMBER_TIMEOUT_S:
                logger.warning("member %s silent for %.0fs; removing it", member.name, silent)
                self._requeue(self._tasks_of(member.id), "member silent", lost=True)
                self._remove(member.id)

        stale: dict[str, list[Task]] = {}
        for task in self._held.values():
            if task.holder is None or task.holder == LOCAL:
                continue
            age = now - task.held_since
            if age > LEASE_MAX_S:
                stale.setdefault("render took too long", []).append(task)
            elif age > LEASE_GRACE_S and task.id not in self._reported.get(task.holder, ()):
                stale.setdefault("not listed in heartbeats", []).append(task)
        for reason, tasks in stale.items():
            holders = {task.holder for task in tasks}
            self._requeue(tasks, reason, lost=True)
            for member_id in holders:
                self._drop_if_drained(member_id)

    # -- /health ------------------------------------------------------------

    def running(self, tier: str) -> int:
        return sum(task.tier == tier for task in self._held.values())

    def queued(self, tier: str) -> int:
        return sum(task.tier == tier for task in self._queue)

    def members(self) -> list[dict]:
        now = self._clock()
        return [
            {
                "name": member.name,
                "slots": member.slots,
                "busy": len(self._tasks_of(member.id)),
                "completed": member.completed,
                "last_seen_s": round(now - member.last_seen, 1),
                "draining": member.draining,
            }
            for member in self._members.values()
        ]

    # -- internals ----------------------------------------------------------

    def _name(self, member_id: str | None) -> str:
        member = self._members.get(member_id or "")
        return member.name if member is not None else "(gone)"

    def _tasks_of(self, member_id: str) -> list[Task]:
        return [task for task in self._held.values() if task.holder == member_id]

    def _requeue(self, tasks: list[Task], reason: str, *, lost: bool = False) -> None:
        """Puts held tasks back at the front of the queue, keeping their order."""
        for task in reversed(tasks):
            name = self._name(task.holder)
            del self._held[task.id]
            task.holder = None
            if lost:
                task.losses += 1
                if task.losses >= MAX_LOSSES:
                    task.local_only = True
            logger.warning(
                "requeued segment %s from member %s: %s%s",
                task.id,
                name,
                reason,
                " (now local only)" if task.local_only else "",
            )
            self._queue.appendleft(task)
        if tasks:
            self._wake()

    def _drop_if_drained(self, member_id: str) -> None:
        member = self._members.get(member_id)
        if member is not None and member.draining and not self._tasks_of(member_id):
            logger.info("member %s left", member.name)
            self._remove(member_id)

    def _remove(self, member_id: str) -> None:
        self._members.pop(member_id, None)
        self._reported.pop(member_id, None)
        self._wake()

    def _wake(self) -> None:
        # A Condition can only be notified while holding its lock, which a
        # synchronous method can't wait for.
        waker = asyncio.get_running_loop().create_task(self._notify())
        self._wakers.add(waker)
        waker.add_done_callback(self._wakers.discard)

    async def _notify(self) -> None:
        async with self._changed:
            self._changed.notify_all()


# -- the member API ---------------------------------------------------------


class _JoinRequest(BaseModel):
    protocol: int
    name: str = Field(max_length=64)
    slots: int = Field(ge=1, le=256)
    fingerprint: str
    model_keys: dict[str, str]
    versions: dict[str, str] = Field(default_factory=dict)


class _HeartbeatRequest(BaseModel):
    member_id: str
    held: list[str]


class _LeaseRequest(BaseModel):
    member_id: str
    tiers: list[str]


class _ErrorRequest(BaseModel):
    member_id: str
    detail: str


class _ReleaseRequest(BaseModel):
    member_id: str


class _LeaveRequest(BaseModel):
    member_id: str
    abandon: bool


def _wav_duration_ms(data: bytes, sample_rate: int) -> int:
    """The duration of a member's result; `ValueError` if it isn't the kind of
    WAV `audio.encode_wav` writes. Same formula as `audio.duration_ms`.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as reader:
            params = reader.getparams()
            pcm = reader.readframes(params.nframes)
    except Exception as exc:
        raise ValueError(f"not a WAV file: {type(exc).__name__}: {exc}") from exc
    if (params.nchannels, params.sampwidth, params.framerate) != (1, 2, sample_rate):
        raise ValueError(
            f"expected mono 16-bit {sample_rate} Hz, got {params.nchannels} channel(s), "
            f"{8 * params.sampwidth}-bit, {params.framerate} Hz"
        )
    if params.nframes < 1 or len(pcm) != params.nframes * 2:
        raise ValueError("empty or truncated WAV")
    return int(params.nframes * 1000 / sample_rate)


def create_member_app(
    hub: Hub,
    *,
    token: str,
    fingerprint: str,
    model_keys: Mapping[str, str],
    voice_file: Callable[[tuple[str, str]], Path | None],
    sample_rate: Mapping[str, int],  # per tier
) -> FastAPI:
    expected = f"Bearer {token}".encode()

    def authorize(authorization: str = Header("")) -> None:
        if not hmac.compare_digest(authorization.encode("latin-1"), expected):
            raise HTTPException(401, "missing or wrong cluster token")

    app = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        dependencies=[Depends(authorize)],
    )

    @app.post("/cluster/join")
    async def join(body: _JoinRequest) -> dict:
        differs = []
        if body.protocol != PROTOCOL:
            differs.append(f"protocol (coordinator {PROTOCOL}, member {body.protocol})")
        if body.fingerprint != fingerprint:
            differs.append(
                "fingerprint (pocket-tts version, --quantize, text.py, audio.py or render.py)"
            )
        if body.model_keys != dict(model_keys):
            differs.append(f"models (coordinator {dict(model_keys)}, member {body.model_keys})")
        if differs:
            detail = (
                f"member does not match the coordinator: {'; '.join(differs)}. "
                "Update both sides to the same commit and use the same model settings."
            )
            logger.warning("refused member %r: %s", body.name, detail)
            raise HTTPException(409, detail)
        member = hub.join(body.name, body.slots)
        logger.info("member %r versions: %r", body.name, body.versions)
        return {"member_id": member.id, "heartbeat_s": HEARTBEAT_S, "poll_s": POLL_S}

    @app.post("/cluster/heartbeat", status_code=204)
    async def heartbeat(body: _HeartbeatRequest) -> Response:
        if not hub.heartbeat(body.member_id, set(body.held)):
            raise HTTPException(404, "unknown member")
        return Response(status_code=204)

    @app.post("/cluster/lease")
    async def lease(body: _LeaseRequest):
        if not hub.known(body.member_id):
            raise HTTPException(404, "unknown member")
        try:
            async with asyncio.timeout(POLL_S):
                task = await hub.take(set(body.tiers), body.member_id)
        except TimeoutError:
            task = None
        if task is None:
            if not hub.known(body.member_id):
                raise HTTPException(404, "unknown member")
            return Response(status_code=204)
        return {
            "task_id": task.id,
            "tier": task.tier,
            "text": task.text,
            "voice": {
                "id": task.voice.id,
                "model_key": task.voice.model_key,
                "sha256": task.voice.sha256,
            },
        }

    @app.post("/cluster/tasks/{task_id}/result", status_code=204)
    async def result(task_id: str, member_id: str, request: Request) -> Response:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_RESULT_BYTES:
                hub.member_error(task_id, member_id, "result is too large")
                raise HTTPException(413, "result is too large")
        # No await from here on, so the task can't change hands in between.
        task = hub.held_by(task_id, member_id)
        if task is None:
            raise HTTPException(410, "segment is no longer held")
        wav = bytes(data)
        try:
            duration_ms = _wav_duration_ms(wav, sample_rate[task.tier])
        except ValueError as exc:
            hub.member_error(task_id, member_id, f"invalid result: {exc}")
            raise HTTPException(422, str(exc)) from exc
        hub.complete(task_id, member_id, Clip(wav, duration_ms))
        return Response(status_code=204)

    @app.post("/cluster/tasks/{task_id}/error", status_code=204)
    async def error(task_id: str, body: _ErrorRequest) -> Response:
        if not hub.member_error(task_id, body.member_id, body.detail[:500]):
            raise HTTPException(410, "segment is no longer held")
        return Response(status_code=204)

    @app.post("/cluster/tasks/{task_id}/release", status_code=204)
    async def release(task_id: str, body: _ReleaseRequest) -> Response:
        hub.release(task_id, body.member_id)
        return Response(status_code=204)

    @app.post("/cluster/leave", status_code=204)
    async def leave(body: _LeaveRequest) -> Response:
        hub.leave(body.member_id, body.abandon)
        return Response(status_code=204)

    @app.get("/cluster/voices/{model_key}/{sha256}")
    async def voice(model_key: str, sha256: str) -> FileResponse:
        # Looked up, never built into a path.
        path = voice_file((model_key, sha256))
        if path is None or not path.is_file():
            raise HTTPException(404, "unknown voice file")
        return FileResponse(path, media_type="application/octet-stream")

    return app
