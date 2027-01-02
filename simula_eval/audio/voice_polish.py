"""Speech normalization, matched telephony filtering, and smooth ambient audio mixing."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from simula_eval.audio.chaos import (
    TARGET_SAMPLE_RATE,
    peak_normalize,
    resample_audio,
    to_mono_float32,
)

TTS_PHONETIC_MAP = {
    r"\bNaijaTel\b": "Nigh-jah Tell",
    r"\bnaira\b": "nigh-rah",
    r"\bNIN\b": "N I N",
    r"\bNIMC\b": "N I M C",
    r"\bNCC\b": "N C C",
    r"\bOTP\b": "O T P",
    r"\bAisha\b": "Eye-ee-shah",
    r"\bMuhammed\b": "Moo-hah-med",
    r"\bMohammed\b": "Moo-hah-med",
    r"\bFunmi\b": "Foon-mee",
    r"\bAdeyemi\b": "Ah-day-yeh-mee",
    r"\bChinedu\b": "Chee-neh-doo",
    r"\bOkafor\b": "Oh-kah-for",
    r"\bOkonkwo\b": "Oh-kohn-kwoh",
    r"\bChukwu\b": "Choo-kwoo",
    r"\bOladipo\b": "Oh-lah-dee-poh",
    r"\bAmina\b": "Ah-mee-nah",
    r"\bFatima\b": "Fah-tee-mah",
    r"\bNgozi\b": "En-go-zee",
    r"\bTunde\b": "Toon-day",
    r"\bBalogun\b": "Bah-lo-goon",
    r"\bmins\b": "minutes",
    r"\bmin\b": "minute",
}


def normalize_for_tts(text: str, max_sentences: int = 2, apply_phonetics: bool = False) -> str:
    """Clean text for natural spoken TTS without ever slicing mid-sentence."""
    cleaned = re.sub(r"\[END_CALL\]", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\*[^*]*\*|\[[^\]]*\]|\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"[#*_`>]+", "", cleaned)

    cleaned = re.sub(
        r"(?:₦|NGN\s*|N(?=\d))(\d+(?:\.\d+)?)\s*[kK]\b",
        lambda m: f"{int(float(m.group(1)) * 1000)} naira",
        cleaned,
    )
    cleaned = re.sub(
        r"(?:₦|NGN\s*|N(?=\d))(\d[\d,]*)",
        lambda m: f"{m.group(1).replace(',', '')} naira",
        cleaned,
    )

    def _space_digits(match: re.Match[str]) -> str:
        d = re.sub(r"\D", "", match.group(0))
        if len(d) == 11:
            return f"{' '.join(d[:4])}, {' '.join(d[4:7])}, {' '.join(d[7:])}"
        return " ".join(d)

    cleaned = re.sub(r"\b\d[\d\s-]{9,13}\d\b", _space_digits, cleaned)

    if apply_phonetics:
        cleaned = re.sub(
            r"\b([A-Z]{2,4})-(\d{3,6})\b",
            lambda m: f"{' '.join(m.group(1))}, {' '.join(m.group(2))}",
            cleaned,
        )
        for pattern, replacement in TTS_PHONETIC_MAP.items():
            cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r"\s+", " ", cleaned).strip().strip('"')

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if sentences:
        cleaned = " ".join(sentences[:max_sentences])

    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned or "Sorry, could you say that again?"


def apply_matched_phone_channel(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    arr = to_mono_float32(audio)
    if arr.size < 64:
        return arr
    sos = butter(3, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    filtered = sosfiltfilt(sos, arr).astype(np.float32)
    warm = np.tanh(filtered * 1.15).astype(np.float32)
    fade = min(int(0.015 * sr), warm.size // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        warm[:fade] *= ramp
        warm[-fade:] *= ramp[::-1]
    return peak_normalize(warm, target_peak=0.88)


def _load_or_synth_ambient(
    num_samples: int,
    sr: int,
    condition: str,
    rng: np.random.Generator,
    ambient_wav_path: str | Path | None = None,
) -> np.ndarray:
    if ambient_wav_path and Path(ambient_wav_path).exists():
        raw, src_sr = sf.read(str(ambient_wav_path), dtype="float32")
        clip = resample_audio(raw, int(src_sr), sr)
        if clip.size > 0:
            reps = int(np.ceil(num_samples / clip.size))
            return np.tile(clip, reps)[:num_samples].astype(np.float32)

    white = rng.standard_normal(num_samples).astype(np.float32)
    if num_samples < 64:
        return white

    if condition == "lagos_traffic":
        sos_low = butter(2, [70.0, 550.0], btype="bandpass", fs=sr, output="sos")
        sos_mid = butter(2, [550.0, 1600.0], btype="bandpass", fs=sr, output="sos")
        rumble = sosfiltfilt(sos_low, white) + 0.30 * sosfiltfilt(sos_mid, white)
        sway = 0.85 + 0.15 * np.sin(np.linspace(0, 5.0 * np.pi, num_samples, dtype=np.float32))
        return (rumble * sway).astype(np.float32)

    if condition == "generator_hum":
        t = np.linspace(0, num_samples / float(sr), num_samples, dtype=np.float32)
        hum = 0.55 * np.sin(2 * np.pi * 100.0 * t) + 0.35 * np.sin(2 * np.pi * 200.0 * t)
        sos = butter(2, [90.0, 700.0], btype="bandpass", fs=sr, output="sos")
        return (hum + 0.45 * sosfiltfilt(sos, white)).astype(np.float32)

    sos = butter(2, [120.0, 900.0], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, white).astype(np.float32)


def mix_caller_turn_audio(
    caller_wav: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    condition: str = "lagos_traffic",
    snr_db: float = 14.0,
    seed: int = 0,
    ambient_wav_path: str | Path | None = None,
) -> np.ndarray:
    speech = apply_matched_phone_channel(caller_wav, sr=sr)
    if condition == "clean" or speech.size < 64:
        return speech
    rng = np.random.default_rng(seed)
    noise = _load_or_synth_ambient(speech.size, sr, condition, rng, ambient_wav_path)
    noise = apply_matched_phone_channel(noise, sr=sr)

    sig_p = float(np.mean(speech**2))
    noi_p = float(np.mean(noise**2))
    if sig_p < 1e-10 or noi_p < 1e-10:
        return speech
    scale = float(np.sqrt((sig_p / (10.0 ** (snr_db / 10.0))) / noi_p))
    return peak_normalize(speech + noise * scale, target_peak=0.90)


def stitch_natural_phone_call(
    turn_clips: list[tuple[str, np.ndarray]],
    sr: int = TARGET_SAMPLE_RATE,
    condition: str = "lagos_traffic",
    seed: int = 0,
    ambient_wav_path: str | Path | None = None,
) -> np.ndarray:
    if not turn_clips:
        return np.zeros(0, dtype=np.float32)

    rng = np.random.default_rng(seed)
    pieces: list[np.ndarray] = []
    for idx, (_role, clip) in enumerate(turn_clips):
        pieces.append(to_mono_float32(clip))
        if idx < len(turn_clips) - 1:
            gap_sec = float(rng.uniform(0.22, 0.42))
            pieces.append(np.zeros(int(gap_sec * sr), dtype=np.float32))

    voice_track = np.concatenate(pieces)
    bed = _load_or_synth_ambient(voice_track.size, sr, condition, rng, ambient_wav_path)
    bed = apply_matched_phone_channel(bed, sr=sr)
    bed_rms = float(np.sqrt(np.mean(bed**2)) + 1e-8)
    comfort_level = 0.012 if condition != "clean" else 0.004
    mixed = voice_track + bed * (comfort_level / bed_rms)
    return peak_normalize(mixed, target_peak=0.92)
