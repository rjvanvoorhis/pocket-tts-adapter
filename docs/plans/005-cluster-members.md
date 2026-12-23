# Plan 005 — cluster members: other machines render for one coordinator

Status: ready for implementation
Planned by: strong-model session, 2026-12-23. Deployment on the Forge laptop
is a separate plan: `new-proxmox/docs/plans/005-tts-cluster-rollout.md`.

## Context / why

Audiobook Forge (`book-converter-rs`) runs on a laptop and renders through the
adapter on the same machine. TTS is the bottleneck (laptop: 7.3x real time on
the quality model). Other machines in the house should be able to join and
leave at any time to add throughput, while Forge keeps talking to one adapter.

Design, settled with the user:

- The always-on adapter is the **coordinator** and still renders with its own
  replicas. Every `/synthesize` goes into one queue. Local replicas and
  remote members both take from it, first free first.
- **Members pull.** `pocket-tts-adapter --join <url>` starts no HTTP server.
  Each free replica long-polls the coordinator for a segment, renders it and
  posts the WAV back.
- Members use a **second port** with a **shared bearer token**. The existing
  API stays on its own port, which on the laptop is loopback only.

Facts the implementer should not re-derive:

- **Push / load balancing doesn't work here.** One member (`10.9.9.138`) is
  behind a second router. It can reach the laptop; the laptop has no route to
  it.
- **Forge needs no change, and must get none.** Its client
  (`crates/adapter-tts-pockettts/src/lib.rs`) uses `GET /health`
  (`models.<tier>.model_key`, `models.<tier>.workers.total`), `GET /voices`,
  and `POST /synthesize` (WAV body + `X-Duration-Ms`), with no request
  timeout. These shapes must stay compatible; adding keys is fine.
- **Forge reads `workers.total` once per job** and keeps that many requests in
  flight for the whole book. A member that joins mid-book would get no work if
  `total` were the live replica count. So with clustering on, `total` is a
  fixed advertised capacity (default 32) and the excess waits in our queue.
  Forge's port documents `total` as a hint and expects the engine to queue.
- **One failed `/synthesize` fails the whole book** (`result?` in
  `render_segments`), and Forge can't resume a book. A member's crash, sleep
  or render error must therefore never reach Forge: the segment is requeued,
  and the coordinator's own replicas have the last word.
- **When Forge cancels a job it drops its connections.** Queued segments must
  then be dropped too, or up to 32 dead segments would render first.
- **The same voice name is not the same voice file.** `simon.safetensors`
  has different sha256 values on the workstation and the laptop, for both
  models, though both were cloned from the same WAV. Members must use the
  coordinator's file, matched by sha256, and never their own `data/voices`.
- Built-in voices are precomputed states at a pinned HF revision
  (`get_predefined_voice`), so a member may resolve them by name.
- pocket-tts pins the weights' HF revision inside its bundled config, so the
  same pocket-tts version + language means the same weights.
- `requests` is already installed through pocket-tts. `httpx` and `pytest`
  are not installed: use `requests` and stdlib `unittest`.
- `uvicorn.Server.serve()` installs signal handlers through
  `capture_signals()`. Two servers in one loop would fight over them, so the
  second one needs that method overridden (step 6).
- A segment is about 1000 characters: about a minute of audio, 3 MB of WAV and
  tens of seconds of rendering. Lease round trips are negligible, so there is
  no prefetching.

## Files to touch (and nothing else)

New:
- `src/pocket_tts_adapter/cluster.py`: queue, members, leases, and the member
  API. **Must not import torch or pocket_tts.**
- `src/pocket_tts_adapter/member.py`: the `--join` client.
- `src/pocket_tts_adapter/render.py`: the shared render function and
  fingerprint.
- `tests/test_cluster.py`: stdlib `unittest`.
- `scripts/cluster_check.py`: end-to-end check with real processes.

Edited:
- `src/pocket_tts_adapter/app.py` (lifespan, `/health`, `/synthesize`)
- `src/pocket_tts_adapter/pool.py` (rename `_run_sync` to public `run_sync`)
- `src/pocket_tts_adapter/config.py`, `src/pocket_tts_adapter/__init__.py`
- `pyproject.toml` (add `"requests>=2.32"`, already locked transitively) and
  `uv.lock` (only through `uv lock`)
- `.gitignore` (add `cluster.env`)
- `README.md`

Do NOT modify `text.py`, `audio.py`, `voices.py`, `voice_cache.py`,
`thread_reuse.py`, `static/demo.html`, `scripts/bench.py`,
`scripts/profile_pool.py`, or anything in `book-converter-rs`.

## Steps

### 1. `config.py`: settings

| Field | Env var | Default | Meaning |
|---|---|---|---|
| `cluster_host` | `POCKET_TTS_CLUSTER_HOST` | `0.0.0.0` | Bind host of the member API |
| `cluster_port` | `POCKET_TTS_CLUSTER_PORT` | `None` | Set it to accept members. Unset: clustering off |
| `cluster_capacity` | `POCKET_TTS_CLUSTER_CAPACITY` | `32` | `workers.total` advertised per tier while clustering is on |
| `cluster_token` | `POCKET_TTS_CLUSTER_TOKEN` | `None` | Shared secret, needed on both sides |
| `join_url` | `POCKET_TTS_JOIN` | `None` | Coordinator's member URL. Set: run as a member |
| `member_name` | `POCKET_TTS_MEMBER_NAME` | `socket.gethostname()` | Name shown in `/health` |
| `member_cache_dir` | `POCKET_TTS_MEMBER_CACHE_DIR` | `./data/member-voices` | Voice files downloaded from the coordinator |

Declare `cluster_token` with `field(default=None, repr=False)` so it can't
reach a log. Add CLI flags for all except the token: `--cluster-host`,
`--cluster-port`, `--cluster-capacity`, `--join`, `--member-name`,
`--member-cache-dir`. The token is env-only; say so in `--help`.

Validate in `main()` before loading any model, exiting through
`parser.error`-style messages (exit 2):
- `cluster_port` and `join_url` together: error.
- Either one without a token of at least 16 characters: error naming the
  variable, never printing the value.
- Either one with `config_path`: error (a custom model can't be compared).

### 2. `render.py`: one render path for everyone

```python
def render_utterance(model, state, text) -> torch.Tensor:
    chunks = chunk_for_model(model, text)
    return torch.cat([model.generate_audio(state, chunk) for chunk in chunks], dim=0)

def fingerprint(settings) -> str: ...
```

Move the body of `/synthesize`'s inner `render` here, with its comment.
`fingerprint` is the sha256 hex of: the installed pocket-tts version, the
quantize flag, and the bytes of `text.py`, `audio.py` and `render.py`, with
`\r\n` replaced by `\n` (Windows checkouts). It makes a member with different
chunking or model code refuse to join, rather than change the sound of a book
halfway through. It deliberately excludes the torch version and OS.

### 3. `cluster.py`: the queue (`Hub`)

Single event loop, no locks except one `asyncio.Condition`. Take a
`clock: Callable[[], float] = time.monotonic` argument so tests can move time.

```python
LOCAL = "local"
HEARTBEAT_S = 5.0        # members send one this often
MEMBER_TIMEOUT_S = 20.0  # silent this long: gone
LEASE_GRACE_S = 15.0     # a lease older than this must appear in heartbeats
LEASE_MAX_S = 600.0      # a render longer than this is stuck
POLL_S = 20.0            # long-poll length
MAX_LOSSES = 3

@dataclass(frozen=True)
class VoiceRef:  id: str; model_key: str; sha256: str | None  # None: built-in
@dataclass(frozen=True)
class Clip:      wav: bytes; duration_ms: int
@dataclass(eq=False)
class Task:
    id: str; tier: str; text: str; voice: VoiceRef
    future: asyncio.Future[Clip]
    holder: str | None = None   # None: queued. LOCAL, or a member id
    held_since: float = 0.0
    losses: int = 0
    local_only: bool = False
@dataclass(eq=False)
class Member:
    id: str; name: str; slots: int; last_seen: float
    draining: bool = False; completed: int = 0
```

- `submit(tier, text, voice) -> Task`: append to one FIFO deque, notify.
- `take(tiers, holder) -> Task | None`: wait until the deque has a task whose
  tier is in `tiers` and that `holder` may run (`local_only` tasks only go to
  `LOCAL`). Pop the first match, set `holder`/`held_since`, return it. Return
  `None` if `holder` is a member that is draining or gone, checked on every
  wake-up. Callers bound the wait with `asyncio.timeout`. There must be **no
  `await` between popping and returning**, or a timeout could lose a task.
- `complete(task_id, holder, clip) -> bool`: `False` if this holder no longer
  has the task. Otherwise set the result and count it for the member.
- `fail_local(task, exc)`: set the exception. This is the only way a render
  error reaches a caller.
- `member_error(task_id, member_id, detail) -> bool`: log a warning, set
  `local_only = True`, requeue.
- `release(task_id, member_id)`: requeue, no penalty (a member handing back a
  segment while leaving).
- `cancel(task)`: drop it from the deque, or forget it if held. A late result
  is then refused.
- `join(name, slots) -> Member` (id = `secrets.token_hex(8)`),
  `heartbeat(member_id, held: set[str]) -> bool` (`False`: unknown member),
  `leave(member_id, abandon: bool)`. Leaving sets `draining` and notifies;
  with `abandon` it removes the member and requeues its tasks at once. Remove
  a draining member once it holds nothing.
- `reap()`: requeue as **lost** every task held by a member that has been
  silent for `MEMBER_TIMEOUT_S` (also remove the member), every task older
  than `LEASE_GRACE_S` that the member's latest heartbeat didn't list, and
  every member-held task older than `LEASE_MAX_S`. Never reap `LOCAL`.
- Requeueing puts the task at the **front**. A lost task gets `losses += 1`
  and becomes `local_only` at `MAX_LOSSES`. Every requeue is logged with the
  member's name and the reason.
- `running(tier)`, `queued(tier)` and `members()` for `/health`.

`complete` must accept a result from the current holder even if a cancelled
future is already done (`if not future.done()`).

### 4. `cluster.py`: the member API

`create_member_app(hub, *, token, fingerprint, model_keys, voice_file,
sample_rate) -> FastAPI`, with `docs_url`, `redoc_url` and `openapi_url` all
`None`. One dependency on every route checks
`Authorization: Bearer <token>` with `hmac.compare_digest` on bytes → 401.

| Route | Body → response |
|---|---|
| `POST /cluster/join` | `{protocol: 1, name, slots, fingerprint, model_keys: {fast, quality}, versions: {...}}` → `{member_id, heartbeat_s, poll_s}`. A `protocol`, `fingerprint` or `model_keys` mismatch → 409 whose `detail` says what differs and to update both sides to the same commit. `versions` (python, torch, pocket-tts) is only logged. Limit `name` to 64 characters and `slots` to 1–256 |
| `POST /cluster/heartbeat` | `{member_id, held: [task ids]}` → 204, or 404 if unknown (the member rejoins) |
| `POST /cluster/lease` | `{member_id, tiers: [...]}` → waits up to `POLL_S`. 204 if there is nothing; 404 if unknown; else `{task_id, tier, text, voice: {id, model_key, sha256}}` |
| `POST /cluster/tasks/{id}/result?member_id=` | WAV bytes → 204, or 410 if no longer held |
| `POST /cluster/tasks/{id}/error` | `{member_id, detail}` → 204 or 410 |
| `POST /cluster/tasks/{id}/release` | `{member_id}` → 204 |
| `POST /cluster/leave` | `{member_id, abandon}` → 204 |
| `GET /cluster/voices/{model_key}/{sha256}` | the `.safetensors` file, or 404 |

- **Results are checked, not trusted.** Stream the body and stop at 64 MiB
  (413). Parse it with `wave`: mono, 16-bit, the tier's sample rate, at least
  one frame. Compute `duration_ms` from the frame count, with the same formula
  as `audio.duration_ms`. An invalid WAV → 422 and `hub.member_error`.
- **Voices are looked up, never built into a path.** `voice_file` is a lookup
  into the dict step 5 fills. Request values must never reach `Path`.

### 5. `app.py`: route `/synthesize` through the hub

There is one code path whether or not clustering is on.

Lifespan, after pools and voices exist:
- `app.state.hub = Hub()`.
- For every **distinct** pool, start `pool.total` consumer tasks with that
  pool's set of tiers (aliased tiers share one pool: one set of consumers for
  both).
- Start a reaper calling `hub.reap()` every 2 s.
- When clustering is on, set `app.state.member_app = create_member_app(...)`.
- On shutdown cancel these tasks, then shut the pools down as today.

Consumer loop: `take(tiers, LOCAL)`, then one `pool.run(...)` that gets the
voice state (cache, else `get_state_for_audio_prompt` as today, then
`cache.put`), renders through `render_utterance`, and encodes the WAV. Then
`complete`. State errors in `_VOICE_INPUT_ERRORS` become a `VoiceInputError`
(→ 400, as today); a `RuntimeError` from generation becomes a
`GenerationError` (→ 502 `generation failed: ...`, as today). **Any** other
exception goes to `fail_local` as itself. A consumer must never die: a dead
one is a silently lost replica.

`/synthesize` keeps its checks (empty text 400, unknown voice 404, voice
missing for the tier 400 with the same message) and does them **before**
submitting. For a cloned voice, compute the file's sha256 with
`asyncio.to_thread`, memoised by `(path, st_mtime_ns, st_size)`, and record
`(model_key, sha256) -> path` for step 4. Then:

```python
task = hub.submit(...)
try:
    while not task.future.done():
        await asyncio.wait({task.future}, timeout=1.0)
        if not task.future.done() and await request.is_disconnected():
            return Response(status_code=499)
    clip = task.future.result()
finally:
    hub.cancel(task)      # a no-op once finished
```

Add `request: Request` to the signature. The response stays the same.

`/health`: `busy` becomes `hub.running(tier)`. `total` stays `pool.total` with
clustering off. With it on, `total` is `max(cluster_capacity, pool.total + the
slots of non-draining members)`, for the per-tier and the top-level value.
Add:

```json
"cluster": {"enabled": true, "local_slots": 4, "queued": {"fast": 0, "quality": 28},
  "members": [{"name": "workstation", "slots": 4, "busy": 4, "completed": 120,
               "last_seen_s": 1.2, "draining": false}]}
```

`local_slots` is per tier. Don't include member ids or the token.

`POST /voices` and `DELETE /voices` don't change. Cloning keeps using
`pool.run` directly and gets the next free thread.

### 6. `__init__.py`: three ways to start

- `join_url` set → `member.run(settings)`; no uvicorn.
- `cluster_port` unset → `uvicorn.run(...)` exactly as today.
- `cluster_port` set → two servers in one loop:

```python
class _SecondServer(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):   # the first server owns the signals
        yield

async def _serve_both(settings, app, member_socket):
    main = uvicorn.Server(uvicorn.Config(app, host=..., port=..., timeout_graceful_shutdown=10))
    serving = asyncio.create_task(main.serve())
    while not main.started and not serving.done():
        await asyncio.sleep(0.1)
    if main.started:
        second = _SecondServer(uvicorn.Config(app.state.member_app, lifespan="off",
                               access_log=False, timeout_graceful_shutdown=2))
        members = asyncio.create_task(second.serve(sockets=[member_socket]))
        await serving
        second.should_exit = True
        await members
    else:
        await serving
```

Bind `member_socket` with `uvicorn.Config(...).bind_socket()` **before**
creating the app, so a taken port fails at once instead of after loading the
models. If the second server stops by itself, log an error and set
`main.should_exit = True`, so systemd restarts the pair (extend the sketch to
wait for whichever finishes first).

### 7. `member.py`: the `--join` client

Threads and `requests`, no asyncio. One `requests.Session` per thread, with
the token in its headers. Never log the headers.

1. Load the pools exactly as the coordinator's lifespan does (reuse
   `_tier_languages`, `_model_key` and `ModelPool.load`; one pool per distinct
   language).
2. The **main thread** joins, then heartbeats every `heartbeat_s` with the ids
   of the tasks its threads hold. If the coordinator is unreachable, or answers
   5xx, retry every 5 s forever and log only when the state changes. A 404
   means rejoin. **401 and 409 are final:** print the server's `detail` and
   exit 2.
3. `pool.total` **worker threads** per pool. Each waits until joined, leases
   (request timeout `poll_s + 10`), loads the voice, renders through
   `pool.run_sync`, encodes with `encode_wav`, and posts the result. Try a
   result post 3 times on connection errors, 2 s apart; on 404 or 410 discard
   it. On any render or voice exception, post `/error` with
   `f"{type(exc).__name__}: {exc}"` cut to 500 characters. After 5 errors in a
   row across the process, log it, leave and exit 1: something is wrong with
   this machine.
4. **Voices.** Built-in: by name. Cloned: `<cache_dir>/<model_key>/<sha256>.safetensors`,
   where `model_key` is the member's own value for the tier and `sha256` must
   match `^[0-9a-f]{64}$`. Download to a temp file in the same folder, check
   the hash, then `os.replace`. Hold one lock so replicas don't download the
   same file at once. Keep decoded states in a `VoiceStateCache`, using the
   sha256 (or the built-in name) as the voice id. **Never look in
   `voices_dir`.**
5. **Leaving.** The first Ctrl-C or SIGTERM logs "finishing N segment(s);
   press Ctrl-C again to leave now", posts `/leave` with `abandon: false`, and
   lets threads finish. A lease that arrives after that is released, not
   rendered. **Keep sending heartbeats while draining**, or the coordinator
   gives the work away. The second signal posts `/leave` with `abandon: true`
   (2 s timeout) and calls `os._exit(1)`.
6. Log one line per finished segment: tier, seconds of audio, seconds taken,
   speed. On exit log the totals.

On Windows a long `Event.wait()` in the main thread can hold up Ctrl-C, so the
main loop waits in steps of at most 0.5 s. Signal handlers only set flags.

### 8. `tests/test_cluster.py`

`unittest.IsolatedAsyncioTestCase` and a fake clock. Cover: FIFO order and
tier filtering; a timed-out `take` loses nothing; a silent member's task is
requeued first in line and its late result refused; a lease missing from
heartbeats is requeued after the grace period; a member error makes the task
local-only and a member's `take` skips it; three losses make it local-only;
draining returns `None` to waiting polls and lets held work finish; abandon
requeues at once; cancel works for queued and held tasks; `LOCAL` is never
reaped.

### 9. `scripts/cluster_check.py`

Starts real processes from the current interpreter's environment on
`127.0.0.1` ports 18000 and 18001, single-model
`--language english_18m_2026-10`, one worker each, a random token, and temp
voice and cache directories. It reads only
`data/voices/english_18m_2026-10/simon.safetensors`, which it copies into the
coordinator's temp voices directory; without that file it skips the cloned
voice part and says so. It always stops its own processes. Checks, one
PASS/FAIL line each, non-zero exit on any failure:

1. Coordinator alone: `/health` shows capacity 32 and one request succeeds.
2. Member A joins **while** 12 requests are in flight and completes at least one.
3. The cloned voice renders on A, and the file in A's cache has the
   coordinator's sha256.
4. `kill -9` A while `/health` shows it busy: all requests still return 200
   and A disappears from `/health` within 30 s.
5. Member B gets SIGINT while busy: it exits 0, and no request fails.
6. Wrong token: exits 2 without printing the token. A wrong fingerprint sent
   directly to `/cluster/join`: 409.
7. Client disconnect: open 8 requests, drop them all, and `queued` reaches 0
   within 5 s.
8. Restart the coordinator with B2 joined: B2 rejoins by itself and renders.

### 10. `README.md`

A "Cluster" section: what the coordinator and members do, the settings table,
how to start a member, how to leave, how to read `/health`'s `cluster` key,
and that every machine must run the same commit. The member example:

```sh
# cluster.env (git-ignored):
#   POCKET_TTS_JOIN=http://192.168.0.200:8001
#   POCKET_TTS_CLUSTER_TOKEN=...
#   POCKET_TTS_WORKERS=4
uv run --env-file cluster.env pocket-tts-adapter
```

State that the token crosses the LAN in plain HTTP, so the member port must
not be exposed to the internet. Correct the `/health` row.

## Acceptance checks

1. `uv lock --check` passes, and the `uv.lock` diff only adds `requests` to
   this package's own dependencies.
2. `uv run python -m unittest discover -s tests -v`: all pass.
3. `uv run python -c "import ast,pathlib; t=ast.parse(pathlib.Path('src/pocket_tts_adapter/cluster.py').read_text()); print([n.names[0].name if isinstance(n, ast.Import) else n.module for n in ast.walk(t) if isinstance(n,(ast.Import,ast.ImportFrom))])"`:
   no torch, no pocket_tts, nothing that imports them.
4. `uv run python scripts/cluster_check.py`: all PASS.
5. Clustering off, `uv run pocket-tts-adapter --workers 2`: `/health` shows
   `total: 2` and `cluster.enabled: false`; `/synthesize` works on both tiers;
   unknown voice → 404; empty text → 400; `/demo` loads.
6. `POCKET_TTS_CLUSTER_PORT=8001` without a token exits 2 before any model
   loads.
7. The member log of check 4 has no "the GIL is enabled" warning.
8. Idle machine only: `scripts/bench.py` at levels 1, 4 and 8 with
   `--workers 8`, clustering off, against the parent commit. Aggregate speed
   within 5%. Skip and say so if the machine is busy.
9. **Listening check (verifier/user):** the same paragraph rendered by the
   coordinator and by a member with the cloned voice sounds like one narrator.

## Out of scope

- Any change to Forge, including a member list in its UI.
- Resuming books after a coordinator restart. A restart still fails the
  running book, as today.
- Rendering the last segments twice to avoid waiting on a slow member.
- Discovery (mDNS), TLS, per-member tokens, a member service or tray app.
- Batching, new tiers, or members that load only one tier.
- Syncing cloned voices between `data/voices` directories.

## Risks / notes for the implementer

- **A lost segment hangs a book forever**, because Forge has no timeout. Every
  path out of `take` must end in complete, fail, requeue or cancel. If a check
  hangs, look here first.
- `request.is_disconnected()` works after FastAPI has read the body, but is
  only useful inside the polling loop above. Don't replace it with middleware.
- `asyncio.timeout` around `take`: `Condition.wait()` re-acquires the lock
  before raising, so nothing is popped on timeout. Keep it that way.
- `pool.run` uses an executor with as many threads as replicas. The consumers
  keep it exactly full, and cloning queues behind them. That is intended.
- Import cycle: `member.py` needs helpers from `app.py`, and `__init__.py`
  imports `app.py`. Import `member` inside `main()`.
- If check 4 fails with a fingerprint mismatch between two processes of the
  same checkout, something nondeterministic got into `fingerprint`.
- A suspended laptop member wakes up with leases that were given away. Its
  results get 410 and its heartbeat 404, and it rejoins. That is normal, not
  an error to report.

## Routing log

- **Implementer:** `plan-implementer` (Sonnet), 2026-12-23.
- **Round-trips for fixes:** 0. The verifier read the full source diff and
  found nothing to send back.
- **Deviations, all accepted:** if the member API stops by itself the process
  exits 1, so systemd restarts it (untested path); an oversized result is
  requeued as a member error; after 5 errors in a row a member leaves with
  `abandon: true`; a member refuses a built-in voice name it doesn't know;
  `/health` has the `cluster` key with clustering off too.
- **Checks re-run by the verifier:** `uv lock --check`, 17/17 unit tests, and
  all of `scripts/cluster_check.py`: PASS. Checks 3 and 5 to 8 were run by the
  implementer only (`bench.py` at 8 workers: 24.7x before, 24.4x to 24.5x
  after).
- **Extra verifier test,** because `cluster_check.py` is single-model only:
  both tiers loaded, cloned voice, 32 quality and 4 fast requests in flight,
  member frozen with SIGSTOP mid-render. It was dropped after 22 s, rejoined
  when resumed, and all 36 requests returned 200 with correct durations.
  SIGTERM with work in flight exits within 10 s.
- **Known noise:** stopping the coordinator while requests are in flight logs
  one `CancelledError` traceback per request.
- **Still open:** check 9 (listening), a member on another machine, and
  Windows. The first two are in the rollout plan's part D.
