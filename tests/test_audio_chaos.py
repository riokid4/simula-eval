import numpy as np
from simula_eval.audio.chaos import (
    TARGET_SAMPLE_RATE,
    apply_telephony_bandpass,
    compute_wer,
    inject_noise_snr,
    load_wav,
    save_wav,
    stitch_conversation,
)


def _sine_wave(freq=440.0, duration=0.5, sr=TARGET_SAMPLE_RATE):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    return 0.4 * np.sin(2 * np.pi * freq * t)


def test_noise_and_telephony_prevent_clipping():
    clean = _sine_wave()
    noisy = inject_noise_snr(clean, condition="street", snr_db=8.0, seed=7)
    assert noisy.shape == clean.shape
    assert float(np.max(np.abs(noisy))) <= 0.95
    assert not np.allclose(noisy, clean)

    phone = apply_telephony_bandpass(noisy)
    assert phone.shape == clean.shape
    assert float(np.max(np.abs(phone))) <= 0.95


def test_stitch_conversation_supports_barge_in_overlap(tmp_path):
    a = _sine_wave(duration=0.6)
    b = _sine_wave(freq=660.0, duration=0.6)

    normal = stitch_conversation([(a, 0.0), (b, 0.4)])
    barge_in = stitch_conversation([(a, 0.0), (b, -0.25)])
    assert barge_in.size < normal.size

    wav_path = save_wav(tmp_path / "call.wav", barge_in)
    loaded, sr = load_wav(wav_path)
    assert sr == TARGET_SAMPLE_RATE
    assert loaded.size == barge_in.size


def test_compute_wer():
    assert compute_wer("hello world", "hello world") == 0.0
    assert compute_wer("hello world", "hello there") == 0.5
    assert compute_wer("", "") == 0.0
