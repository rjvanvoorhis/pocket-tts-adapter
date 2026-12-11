"""A small LRU over decoded voice-conditioning states, shared by the whole
model pool.

A `ModelState` is just a dict of tensors derived from the model's (shared,
identical-across-replicas) weights -- it isn't tied to the particular
`TTSModel` Python object that computed it. So one cache serves every replica
in a pool, rather than each replica needing its own. Handing out the same
cached state to concurrent requests is safe because
`TTSModel.generate_audio(..., copy_state=True)` deep-copies it before
mutating, which is also the default.

States are model-specific (see `voices.py`), hence the compound
`(model_key, voice_id)` key: the same voice id can have one cached state per
model it's been synthesized with.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

from pocket_tts.modules.stateful_module import ModelState


class VoiceStateCache:
    def __init__(self, max_size: int) -> None:
        self._max_size = max_size
        self._lock = threading.Lock()
        self._states: OrderedDict[tuple[str, str], ModelState] = OrderedDict()

    def get(self, model_key: str, voice_id: str) -> ModelState | None:
        key = (model_key, voice_id)
        with self._lock:
            state = self._states.get(key)
            if state is not None:
                self._states.move_to_end(key)
            return state

    def put(self, model_key: str, voice_id: str, state: ModelState) -> None:
        key = (model_key, voice_id)
        with self._lock:
            self._states[key] = state
            self._states.move_to_end(key)
            while len(self._states) > self._max_size:
                self._states.popitem(last=False)

    def discard(self, voice_id: str) -> None:
        """Drops `voice_id` under every model key -- a caller discarding a
        voice (e.g. `DELETE /voices/{id}`) doesn't know, or care, which tiers
        had it cached."""
        with self._lock:
            for key in [k for k in self._states if k[1] == voice_id]:
                del self._states[key]
