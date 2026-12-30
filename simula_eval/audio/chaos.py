"""Audio & Speech Chaos utilities (noise SNR, telephony filter, barge-in, WAV stitching)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

TARGET_SAMPLE_RATE = 24000


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return arr.reshape(-1)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    arr = to_mono_float32(audio)
    if src_sr == dst_sr or arr.size == 0:
        return arr
    from math import gcd

    g = gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    return resample_poly(arr, up, down).astype(np.float32)


def peak_normalize(audio: np.ndarray, target_peak: float = 0.92) -> np.ndarray:
    arr = to_mono_float32(audio)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-6:
        return arr
    if peak > target_peak:
        return (arr * (target_peak / peak)).astype(np.float32)
    return arr


def _generate_colored_noise(num_samples: int, sr: int, condition: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(num_samples).astype(np.float32)
    if num_samples < 64:
        return white

    if condition == "office":
        sos = butter(3, [150, 1200], btype="bandpass", fs=sr, output="sos")
        return sosfiltfilt(sos, white).astype(np.float32)
    if condition == "cafe":
        sos = butter(3, [250, 2600], btype="bandpass", fs=sr, output="sos")
        babble = sosfiltfilt(sos, white).astype(np.float32)
        mod = 0.7 + 0.3 * np.sin(np.linspace(0, 12.0 * np.pi, num_samples, dtype=np.float32))
        return (babble * mod).astype(np.float32)
    if condition == "street":
        sos = butter(3, [80, 1800], btype="bandpass", fs=sr, output="sos")
        rumble = sosfiltfilt(sos, white).astype(np.float32)
        burst = 0.8 + 0.2 * np.abs(np.sin(np.linspace(0, 7.0 * np.pi, num_samples, dtype=np.float32)))
        return (rumble * burst).astype(np.float32)
    return white


def inject_noise_snr(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    condition: str = "clean",
    snr_db: float = 25.0,
    seed: int = 0,
) -> np.ndarray:
    """Mix band-limited background noise into speech at the requested SNR (dB)."""
    arr = to_mono_float32(audio)
    if arr.size == 0 or condition == "clean" or snr_db >= 40.0:
        return peak_normalize(arr)

    rng = np.random.default_rng(seed)
    noise = _generate_colored_noise(arr.size, sr, condition, rng)

    sig_power = float(np.mean(arr**2))
    noise_power = float(np.mean(noise**2))
    if sig_power < 1e-10 or noise_power < 1e-10:
        return peak_normalize(arr)

    desired_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(desired_noise_power / noise_power))
    mixed = arr + noise * scale
    return peak_normalize(mixed)


def apply_telephony_bandpass(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
) -> np.ndarray:
    """Simulate narrowband PSTN/mobile phone audio (300-3400 Hz)."""
    arr = to_mono_float32(audio)
    if arr.size < 64:
        return arr
    nyq = sr / 2.0
    low = max(20.0, min(low_hz, nyq - 100.0))
    high = max(low + 50.0, min(high_hz, nyq - 20.0))
    sos = butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    filtered = sosfiltfilt(sos, arr).astype(np.float32)
    return peak_normalize(filtered)


def stitch_conversation(
    segments: list[tuple[np.ndarray, float]],
    sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Stitch (audio, gap_seconds) into one continuous call track.

    Negative gap_seconds creates a realistic barge-in overlap!
    """
    if not segments:
        return np.zeros(0, dtype=np.float32)

    timeline = to_mono_float32(segments[0][0]).copy()
    for audio, gap_sec in segments[1:]:
        clip = to_mono_float32(audio)
        gap_samples = int(round(gap_sec * sr))
        if gap_samples >= 0:
            silence = np.zeros(gap_samples, dtype=np.float32)
            timeline = np.concatenate([timeline, silence, clip])
        else:
            overlap = min(abs(gap_samples), timeline.size, clip.size)
            if overlap <= 0:
                timeline = np.concatenate([timeline, clip])
            else:
                head = timeline[:-overlap]
                blended = timeline[-overlap:] + clip[:overlap]
                tail = clip[overlap:]
                timeline = np.concatenate([head, blended, tail])

    return peak_normalize(timeline)


def save_wav(path: str | Path, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), peak_normalize(audio), sr, subtype="PCM_16")
    return str(out)


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32")
    return to_mono_float32(audio), int(sr)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Standard word-level Levenshtein error rate (0.0 = exact match)."""
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, r_word in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_word in enumerate(hyp, start=1):
            cur = dp[j]
            cost = 0 if r_word == h_word else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[len(hyp)] / len(ref), 3)
