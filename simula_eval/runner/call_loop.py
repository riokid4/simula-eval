"""AI-to-AI Voice Call Loop: Caller TTS -> Chaos -> STT -> Target (Ollama) -> Agent TTS -> WAV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from simula_eval.audio.chaos import (
    TARGET_SAMPLE_RATE,
    apply_telephony_bandpass,
    compute_wer,
    inject_noise_snr,
    save_wav,
    stitch_conversation,
)
from simula_eval.audio.stt import STTBackend
from simula_eval.audio.tts import TTSBackend
from simula_eval.models import AudioMetrics, CallResult, TurnRecord, VoiceScenario


def _next_caller_utterance(
    caller_llm: Any,
    scenario: VoiceScenario,
    history: list[dict[str, str]],
) -> str:
    system = (
        f"You are role-playing a phone caller in a realistic voice test.\n"
        f"Persona: {scenario.persona}\n"
        f"Goal: {scenario.caller_goal}\n"
        f"Interruption style: {scenario.interruption_style}\n"
        "Speak naturally in 1-2 short spoken sentences. Do NOT break character or output stage directions."
    )
    convo = "\n".join(f"{h['role'].upper()}: {h['text']}" for h in history)
    user = f"Conversation so far:\n{convo}\n\nWhat do you say next?"
    reply = caller_llm.complete(system=system, user=user, temperature=0.7, max_tokens=1024)
    return (reply or "Could you please repeat that?").strip().strip('"')


def run_voice_call(
    scenario: VoiceScenario,
    target_system_prompt: str,
    target_llm: Any,
    caller_llm: Any,
    tts: TTSBackend,
    stt: STTBackend,
    audio_dir: str | Path = "outputs/audio",
    seed: int = 0,
) -> CallResult:
    """Execute one full multi-turn AI-to-AI voice call and save playable .wav."""
    turns: list[TurnRecord] = []
    history_for_caller: list[dict[str, str]] = []
    target_messages: list[dict[str, Any]] = [
        {"role": "system", "content": target_system_prompt}
    ]
    segments: list[tuple[np.ndarray, float]] = []
    barge_in_count = 0

    for turn_idx in range(scenario.max_turns):
        if turn_idx == 0:
            caller_clean = scenario.opening_line
        else:
            caller_clean = _next_caller_utterance(caller_llm, scenario, history_for_caller)

        # 1. Caller speaks (TTS)
        caller_wav, sr = tts.synthesize(caller_clean, role="caller")

        # 2. Apply realistic call chaos (noise SNR + optional phone-line filter)
        caller_noisy = inject_noise_snr(
            caller_wav,
            sr=sr,
            condition=scenario.audio_condition,
            snr_db=scenario.snr_db,
            seed=seed + turn_idx,
        )
        if scenario.telephony_filter:
            caller_noisy = apply_telephony_bandpass(caller_noisy, sr=sr)

        # 3. Transcribe noisy audio (what Target Agent actually "hears")
        caller_heard, stt_latency_ms = stt.transcribe(caller_noisy, sr=sr)
        if not caller_heard:
            caller_heard = caller_clean
        wer = compute_wer(caller_clean, caller_heard)

        # 4. Target Agent (Ollama) replies
        target_messages.append({"role": "user", "content": caller_heard})
        agent_reply, agent_latency_ms = target_llm.chat(
            target_messages,
            temperature=0.2,
            max_tokens=220,
        )
        agent_reply = agent_reply.strip()
        target_messages.append({"role": "assistant", "content": agent_reply})

        # 5. Target Agent speaks (TTS)
        agent_wav, _ = tts.synthesize(agent_reply, role="agent")
        if scenario.telephony_filter:
            agent_wav = apply_telephony_bandpass(agent_wav, sr=sr)

        # 6. Stitch into playable recording (negative gap = barge-in overlap!)
        barge_in = scenario.interruption_style == "barge_in" and turn_idx > 0
        caller_gap = -0.35 if barge_in else 0.45
        if barge_in:
            barge_in_count += 1
        segments.append((caller_noisy, caller_gap))
        segments.append((agent_wav, 0.35))

        history_for_caller.append({"role": "caller", "text": caller_clean})
        history_for_caller.append({"role": "agent", "text": agent_reply})

        turns.append(
            TurnRecord(
                turn_index=turn_idx + 1,
                caller_clean_text=caller_clean,
                caller_heard_text=caller_heard,
                agent_reply_text=agent_reply,
                stt_wer=wer,
                stt_latency_ms=round(stt_latency_ms, 1),
                agent_latency_ms=round(agent_latency_ms, 1),
                barge_in_applied=barge_in,
            )
        )

    mixed_wav = stitch_conversation(segments, sr=TARGET_SAMPLE_RATE)
    wav_path = save_wav(Path(audio_dir) / f"{scenario.id}.wav", mixed_wav, sr=TARGET_SAMPLE_RATE)
    duration_sec = round(float(mixed_wav.size) / float(TARGET_SAMPLE_RATE), 2)

    avg_agent_lat = round(sum(t.agent_latency_ms for t in turns) / max(1, len(turns)), 1)
    avg_stt_lat = round(sum(t.stt_latency_ms for t in turns) / max(1, len(turns)), 1)
    avg_wer = round(sum(t.stt_wer for t in turns) / max(1, len(turns)), 3)

    transcript = "\n".join(
        f"[Turn {t.turn_index}] CALLER (script): {t.caller_clean_text}\n"
        f"[Turn {t.turn_index}] CALLER (heard, WER={t.stt_wer}): {t.caller_heard_text}\n"
        f"[Turn {t.turn_index}] AGENT ({t.agent_latency_ms} ms): {t.agent_reply_text}"
        for t in turns
    )

    metrics = AudioMetrics(
        wav_path=wav_path,
        duration_sec=duration_sec,
        avg_agent_latency_ms=avg_agent_lat,
        avg_stt_latency_ms=avg_stt_lat,
        avg_stt_wer=avg_wer,
        audio_condition=scenario.audio_condition,
        snr_db=scenario.snr_db,
        telephony_filter=scenario.telephony_filter,
        barge_in_count=barge_in_count,
    )
    return CallResult(scenario=scenario, turns=turns, audio_metrics=metrics, transcript_text=transcript)
