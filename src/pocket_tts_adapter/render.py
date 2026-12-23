"""The one render path, shared by the coordinator's replicas and members, and
the fingerprint that tells whether two machines run the same one.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path

import torch

from pocket_tts import TTSModel
from pocket_tts.modules.stateful_module import ModelState

from pocket_tts_adapter.config import Settings
from pocket_tts_adapter.text import chunk_for_model

# The sources that decide what a render sounds like, besides pocket-tts itself.
_FINGERPRINTED = ("text.py", "audio.py", "render.py")


def render_utterance(model: TTSModel, state: ModelState, text: str) -> torch.Tensor:
    # Chunked here rather than inside generate_audio: pocket-tts only warns
    # about a chunk that exceeds the budget and generates it anyway, which
    # the 18M model turns into garble (see `text.py`).
    chunks = chunk_for_model(model, text)
    return torch.cat([model.generate_audio(state, chunk) for chunk in chunks], dim=0)


def fingerprint(settings: Settings) -> str:
    """A member whose fingerprint differs from the coordinator's is refused,
    rather than changing the sound of a book halfway through. Deliberately
    independent of the torch version and the OS.
    """
    digest = hashlib.sha256()
    digest.update(importlib.metadata.version("pocket-tts").encode())
    digest.update(f"\0quantize={int(settings.quantize)}".encode())
    source_dir = Path(__file__).parent
    for name in _FINGERPRINTED:
        # Windows checkouts have CRLF line endings.
        source = (source_dir / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"\0{name}\0{len(source)}\0".encode())
        digest.update(source)
    return digest.hexdigest()
