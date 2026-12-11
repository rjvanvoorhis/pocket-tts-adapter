"""WAV encoding for a single generated utterance."""

from __future__ import annotations

import io
import wave

import torch


def _samples(audio: torch.Tensor) -> torch.Tensor:
    return audio.reshape(-1)


def encode_wav(audio: torch.Tensor, sample_rate: int) -> bytes:
    pcm16 = (_samples(audio).clamp(-1, 1) * 32767).short().cpu().numpy().tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm16)
    return buffer.getvalue()


def duration_ms(audio: torch.Tensor, sample_rate: int) -> int:
    return int(_samples(audio).shape[0] * 1000 / sample_rate)
