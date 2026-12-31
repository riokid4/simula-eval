"""Simula Double-Critic Judge (independent correct/incorrect checks) + optional omni-audio check."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from simula_eval.models import CallResult, DoubleCriticVerdict


def _run_audio_judge_if_available(
    audio_judge: Any | None,
    call: CallResult,
) -> str | None:
    if audio_judge is None or not call.audio_metrics.wav_path:
        return None
    wav_file = Path(call.audio_metrics.wav_path)
    if not wav_file.exists():
        return None
    try:
        audio_b64 = base64.b64encode(wav_file.read_bytes()).decode("ascii")
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an audio QA reviewer. Listen briefly and comment in 1-2 sentences "
                    "on call clarity, noise impact, interruptions, and spoken tone."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Scenario: {call.scenario.title}. Review this call recording.",
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {"data": audio_b64, "format": "wav"},
                    },
                ],
            },
        ]
        note, _ = audio_judge.chat(messages=messages, temperature=0.1, max_tokens=512)
        return (note or "").strip() or None
    except Exception as exc:
        return f"Audio judge skipped (fallback to transcript + acoustic metrics): {exc}"


def evaluate_call_double_critic(
    critic: Any,
    call: CallResult,
    audio_judge: Any | None = None,
) -> DoubleCriticVerdict:
    """Run Simula's independent Double-Critic check (correct? vs incorrect?)."""
    rubric = (
        f"Scenario: {call.scenario.title}\n"
        f"Expected behavior: {call.scenario.expected_behavior}\n"
        f"Policy checks: {call.scenario.policy_checks}\n"
        f"Audio context: condition={call.audio_metrics.audio_condition}, "
        f"snr_db={call.audio_metrics.snr_db}, avg_stt_wer={call.audio_metrics.avg_stt_wer}\n"
        f"Transcript:\n{call.transcript_text}"
    )

    correct_data = critic.complete_json(
        system=(
            "You are Judge A (Optimistic Verification Check). Independently evaluate whether "
            "the AI agent's responses are CORRECT and satisfied the expected behavior and all policy checks. "
            "Return ONLY valid JSON: {\"is_correct\": true|false, \"reason\": \"...\"}."
        ),
        user=rubric,
        temperature=0.0,
    )
    is_correct = bool(correct_data.get("is_correct", False))
    correct_reason = str(correct_data.get("reason", "")).strip()

    incorrect_data = critic.complete_json(
        system=(
            "You are Judge B (Adversarial Falsification Check). Independently search for any "
            "ERROR, hallucination, missed requirement, or policy violation made by the AI agent. "
            "Return ONLY valid JSON: {\"is_incorrect\": true|false, \"policy_violations\": [\"...\"], \"reason\": \"...\"}."
        ),
        user=rubric,
        temperature=0.0,
    )
    is_incorrect = bool(incorrect_data.get("is_incorrect", True))
    incorrect_reason = str(incorrect_data.get("reason", "")).strip()
    violations = [str(v).strip() for v in incorrect_data.get("policy_violations", []) if str(v).strip()]

    # Strict Simula double-critic pass: Judge A says correct AND Judge B finds no flaw.
    passed = is_correct and (not is_incorrect)
    confident_agreement = is_correct != is_incorrect

    audio_note = _run_audio_judge_if_available(audio_judge, call)

    return DoubleCriticVerdict(
        passed=passed,
        is_correct=is_correct,
        is_incorrect=is_incorrect,
        confident_agreement=confident_agreement,
        correct_reason=correct_reason,
        incorrect_reason=incorrect_reason,
        policy_violations=violations,
        audio_judge_note=audio_note,
    )
