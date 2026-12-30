"""Local $0 TTS wrapper using kokoro-onnx with two distinct voices (Caller vs Agent)."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from simula_eval.audio.chaos import TARGET_SAMPLE_RATE, resample_audio


class TTSBackend(Protocol):
    def synthesize(self, text: str, role: str = "caller") -> tuple[np.ndarray, int]: ...


class KokoroTTS:
    """Runs Kokoro-ONNX locally with separate voices for caller and target agent."""

    def __init__(
        self,
        model_path: str = "kokoro-v1.0.onnx",
        voices_path: str = "voices-v1.0.bin",
        caller_voice: str = "af_heart",
        agent_voice: str = "am_adam",
        lang: str = "en-us",
        speed: float = 1.0,
    ) -> None:
        from kokoro_onnx import Kokoro  # type: ignore

        self._kokoro = Kokoro(model_path, voices_path)
        self.caller_voice = caller_voice
        self.agent_voice = agent_voice
        self.lang = lang
        self.speed = speed

    def synthesize(self, text: str, role: str = "caller") -> tuple[np.ndarray, int]:
        voice = self.caller_voice if role == "caller" else self.agent_voice
        samples, sr = self._kokoro.create(text, voice=voice, speed=self.speed, lang=self.lang)
        audio = resample_audio(np.asarray(samples, dtype=np.float32), int(sr), TARGET_SAMPLE_RATE)
        return audio, TARGET_SAMPLE_RATE
