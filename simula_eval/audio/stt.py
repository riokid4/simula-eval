"""Local $0 STT wrapper using faster-whisper on Kaggle/Colab GPU."""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from simula_eval.audio.chaos import TARGET_SAMPLE_RATE, resample_audio


class STTBackend(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> tuple[str, float]: ...


class FasterWhisperSTT:
    """Transcribes noisy/telephony audio locally on GPU and measures latency."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cuda",
        compute_type: str = "float16",
    ) -> None:
        from faster_whisper import WhisperModel  # type: ignore

        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> tuple[str, float]:
        wav_16k = resample_audio(audio, sr, 16000)
        t0 = time.perf_counter()
        segments, _info = self._model.transcribe(wav_16k, beam_size=1, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return text, latency_ms
