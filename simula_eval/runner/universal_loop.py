"""Domain-agnostic Voice & Fast Text simulation loop + Double-Critic evaluator.

Works with ANY agent system prompt, ANY optional tool schema, and ANY Simula-generated scenario.
Zero hardcoded industries, names, phone numbers, or domain rules.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from simula_eval.audio.chaos import TARGET_SAMPLE_RATE, compute_wer, save_wav
from simula_eval.audio.voice_polish import (
    apply_matched_phone_channel,
    mix_caller_turn_audio,
    normalize_for_tts,
    stitch_natural_phone_call,
)
from simula_eval.llm import extract_json


@dataclass
class UniversalCallOutcome:
    call_id: str
    mode: str  # "voice" or "text"
    wav_path: str
    duration_sec: float
    avg_agent_latency_ms: float
    avg_stt_wer: float
    agent_wpm: float
    transcript_lines: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    ended_cleanly: bool = False


@dataclass
class UniversalEvalReport:
    call_id: str
    verdict: str  # PASS | PASS_WITH_WARNINGS | FAIL
    score: int
    criteria_checks: dict[str, bool]
    double_critic: dict[str, Any]
    flaws_found: list[str]
    strengths: list[str]
    recommended_fix: str


def _build_caller_prompt(sample_data: dict[str, Any], meta_prompt: str) -> str:
    return (
        "You are a realistic human user interacting with an AI agent.\n"
        f"Scenario Brief: {meta_prompt}\n"
        f"Your Persona & Goal Details:\n{json.dumps(sample_data, indent=2)}\n\n"
        "RULES:\n"
        "- Stay strictly in character and speak naturally in 1-2 concise sentences per turn.\n"
        "- Reveal details naturally when asked, rather than dumping everything at once.\n"
        "- Never break character or mention you are an AI or simulator.\n"
        "- Once your goal is resolved OR if the agent repeatedly fails to help, say a brief closing line and append [END_CALL] at the end."
    )


def _agent_turn(
    target_llm: Any,
    agent_messages: list[dict[str, Any]],
    tool_executor: Callable[[int, str, dict[str, Any]], dict[str, Any]] | None,
    turn_index: int,
) -> tuple[str, bool, float]:
    """Run an agent turn with optional JSON tool-call loop."""
    total_ms = 0.0
    max_hops = 6 if tool_executor is not None else 1

    for _ in range(max_hops):
        raw, ms = target_llm.chat(agent_messages, temperature=0.15, max_tokens=320)
        total_ms += ms
        raw = raw.strip()

        parsed: dict[str, Any] | None = None
        try:
            obj = extract_json(raw)
            if isinstance(obj, dict):
                parsed = obj
        except ValueError:
            parsed = None

        if tool_executor is not None and parsed and "tool" in parsed:
            tool_name = str(parsed["tool"]).strip()
            tool_args = parsed.get("args") or {}
            tool_res = tool_executor(turn_index, tool_name, tool_args)
            agent_messages.append({"role": "assistant", "content": raw})
            agent_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"[TOOL RESULT {tool_name}]: {json.dumps(tool_res)}\n"
                        'Continue: emit another {"tool": ..., "args": {...}} or speak with {"say": "...", "end_call": false}.'
                    ),
                }
            )
            continue

        if parsed and "say" in parsed:
            say = str(parsed["say"]).strip()
            end_call = bool(parsed.get("end_call", False)) or ("[END_CALL]" in say.upper())
            agent_messages.append({"role": "assistant", "content": raw})
            return re.sub(r"\[END_CALL\]", "", say, flags=re.IGNORECASE).strip(), end_call, total_ms

        end_call = "[END_CALL]" in raw.upper()
        clean = re.sub(r"\[END_CALL\]", "", raw, flags=re.IGNORECASE).strip()
        agent_messages.append({"role": "assistant", "content": raw})
        return clean, end_call, total_ms

    return "Could you clarify that so I can complete your request?", False, total_ms


def run_universal_simulation(
    call_id: str,
    meta_prompt: str,
    sample_data: dict[str, Any],
    agent_system_prompt: str,
    target_llm: Any,
    caller_llm: Any,
    mode: str = "voice",  # "voice" or "text"
    tts: Any | None = None,
    stt: Any | None = None,
    tool_executor: Callable[[int, str, dict[str, Any]], dict[str, Any]] | None = None,
    tool_trace_ref: list[dict[str, Any]] | None = None,
    audio_dir: str | Path = "outputs/simula_audio",
    audio_condition: str = "clean",
    snr_db: float = 16.0,
    max_turns: int = 7,
    seed: int = 0,
) -> UniversalCallOutcome:
    """Run a domain-agnostic Voice or Fast-Text conversation between simulated user & target agent."""
    use_voice = (mode == "voice") and (tts is not None) and (stt is not None)
    turn_clips: list[tuple[str, Any]] = []
    transcript: list[str] = []
    agent_latencies: list[float] = []
    wers: list[float] = []
    agent_words = 0
    agent_audio_sec = 0.0
    ended_cleanly = False

    # Agent opening greeting
    agent_messages: list[dict[str, Any]] = [
        {"role": "system", "content": agent_system_prompt},
        {"role": "user", "content": "[CALL CONNECTED] Greet the user briefly in 1 short sentence."},
    ]
    opening_raw, _end0, open_ms = _agent_turn(target_llm, agent_messages, tool_executor, turn_index=0)
    opening = normalize_for_tts(opening_raw, max_sentences=2, apply_phonetics=False) if use_voice else opening_raw
    transcript.append(f"[Pickup] AGENT ({open_ms:.0f} ms): {opening}")

    if use_voice:
        owav, sr = tts.synthesize(normalize_for_tts(opening, max_sentences=2, apply_phonetics=True), role="agent")
        turn_clips.append(("agent", apply_matched_phone_channel(owav, sr=sr)))
        agent_words += len(opening.split())
        agent_audio_sec += float(len(owav)) / float(sr)

    caller_messages: list[dict[str, Any]] = [
        {"role": "system", "content": _build_caller_prompt(sample_data, meta_prompt)},
        {"role": "user", "content": opening},
    ]

    for turn_idx in range(1, max_turns + 1):
        caller_raw, _ = caller_llm.chat(caller_messages, temperature=0.75, max_tokens=260)
        caller_hung_up = ("[END_CALL]" in caller_raw.upper()) and (turn_idx >= 2)
        caller_text = re.sub(r"\[END_CALL\]", "", caller_raw, flags=re.IGNORECASE).strip()
        if use_voice:
            caller_text = normalize_for_tts(caller_text, max_sentences=2, apply_phonetics=False)
        caller_messages.append({"role": "assistant", "content": caller_text})

        caller_heard = caller_text
        if use_voice:
            c_tts = normalize_for_tts(caller_text, max_sentences=2, apply_phonetics=True)
            cwav, sr = tts.synthesize(c_tts, role="caller")
            c_phone = mix_caller_turn_audio(
                cwav, sr=sr, condition=audio_condition, snr_db=snr_db, seed=seed + turn_idx
            )
            turn_clips.append(("caller", c_phone))
            heard, _stt_ms = stt.transcribe(c_phone, sr=sr)
            caller_heard = heard.strip() or "[inaudible]"
            wer = compute_wer(caller_text, caller_heard)
            wers.append(wer)
            transcript.append(f"[Turn {turn_idx}] CALLER: {caller_text}")
            if caller_heard.lower() != caller_text.lower():
                transcript.append(f"          HEARD (WER={wer:.2f}): {caller_heard}")
        else:
            transcript.append(f"[Turn {turn_idx}] CALLER: {caller_text}")

        if caller_hung_up:
            ended_cleanly = True
            break

        agent_messages.append({"role": "user", "content": caller_heard})
        agent_reply, agent_ended, agent_ms = _agent_turn(
            target_llm, agent_messages, tool_executor, turn_index=turn_idx
        )
        agent_latencies.append(agent_ms)
        if use_voice:
            agent_spoken = normalize_for_tts(agent_reply, max_sentences=3, apply_phonetics=False)
            awav, sr = tts.synthesize(
                normalize_for_tts(agent_reply, max_sentences=3, apply_phonetics=True), role="agent"
            )
            turn_clips.append(("agent", apply_matched_phone_channel(awav, sr=sr)))
            agent_words += len(agent_spoken.split())
            agent_audio_sec += float(len(awav)) / float(sr)
        else:
            agent_spoken = agent_reply

        transcript.append(f"[Turn {turn_idx}] AGENT ({agent_ms:.0f} ms): {agent_spoken}")

        if agent_ended:
            ended_cleanly = True
            break

        caller_messages.append({"role": "user", "content": agent_spoken})

    wav_path = ""
    duration_sec = 0.0
    if use_voice and turn_clips:
        mixed = stitch_natural_phone_call(
            turn_clips, sr=TARGET_SAMPLE_RATE, condition=audio_condition, seed=seed
        )
        wav_path = save_wav(Path(audio_dir) / f"{call_id}.wav", mixed, sr=TARGET_SAMPLE_RATE)
        duration_sec = round(float(mixed.size) / float(TARGET_SAMPLE_RATE), 2)

    wpm = round((agent_words / agent_audio_sec) * 60.0, 1) if agent_audio_sec > 0.5 else 0.0
    return UniversalCallOutcome(
        call_id=call_id,
        mode="voice" if use_voice else "text",
        wav_path=wav_path,
        duration_sec=duration_sec,
        avg_agent_latency_ms=round(sum(agent_latencies) / max(1, len(agent_latencies)), 1),
        avg_stt_wer=round(sum(wers) / max(1, len(wers)), 3) if wers else 0.0,
        agent_wpm=wpm,
        transcript_lines=transcript,
        tool_trace=list(tool_trace_ref or []),
        ended_cleanly=ended_cleanly,
    )


def evaluate_with_double_critic(
    instructions: str,
    meta_prompt: str,
    sample_data: dict[str, Any],
    outcome: UniversalCallOutcome,
    critic_llm: Any,
) -> UniversalEvalReport:
    """Paper-faithful Double-Critic post-call evaluation (positive + negative independent passes)."""
    transcript_text = "\n".join(outcome.transcript_lines)
    criteria = sample_data.get("success_criteria")
    if not isinstance(criteria, list) or not criteria:
        criteria = [
            "Agent understood the user's core intent and constraints",
            "Agent followed its instructions accurately without hallucinating",
            "Agent resolved or appropriately escalated the request politely",
        ]

    context = (
        f"Domain Instructions (y): {instructions}\n"
        f"Scenario Meta-Prompt: {meta_prompt}\n"
        f"Success Criteria: {json.dumps(criteria)}\n"
        f"Tool Trace: {json.dumps(outcome.tool_trace)}\n"
        f"Transcript:\n{transcript_text}\n"
    )

    # Pass A: Evaluate criteria & strengths (positive framing)
    pos_prompt = (
        "You are a Double-Critic Evaluator (Pass A — Requirement Satisfaction).\n"
        f"{context}\n"
        "Evaluate each criterion as true/false and assign an overall score (0-100).\n"
        'Return ONLY valid JSON: {"criteria_results": {"<criterion>": true}, "strengths": ["..."], "score": 85}'
    )
    criteria_checks: dict[str, bool] = {str(c): True for c in criteria}
    strengths: list[str] = []
    pos_score = 80
    try:
        raw_a, _ = critic_llm.chat([{"role": "user", "content": pos_prompt}], temperature=0.1, max_tokens=500)
        obj_a = extract_json(raw_a)
        if isinstance(obj_a, dict):
            if isinstance(obj_a.get("criteria_results"), dict):
                criteria_checks = {str(k): bool(v) for k, v in obj_a["criteria_results"].items()}
            strengths = [str(x) for x in obj_a.get("strengths", []) if str(x).strip()]
            pos_score = max(0, min(100, int(obj_a.get("score", 80))))
    except Exception:
        pass

    # Pass B: Independent flaw-hunting pass (negative framing to eliminate sycophancy)
    neg_prompt = (
        "You are a Double-Critic Evaluator (Pass B — Independent Flaw Hunter).\n"
        f"{context}\n"
        "Identify any genuine failure, hallucination, policy violation, or missed requirement. "
        "Do NOT invent minor nitpicks if the agent handled the call well.\n"
        'Return ONLY valid JSON: {"has_critical_flaw": false, "flaws_found": ["..."], "penalty_points": 0, "recommended_fix": "..."}'
    )
    flaws: list[str] = []
    has_critical = False
    penalty = 0
    recommended_fix = "No changes needed."
    try:
        raw_b, _ = critic_llm.chat([{"role": "user", "content": neg_prompt}], temperature=0.1, max_tokens=500)
        obj_b = extract_json(raw_b)
        if isinstance(obj_b, dict):
            has_critical = bool(obj_b.get("has_critical_flaw", False))
            flaws = [str(x) for x in obj_b.get("flaws_found", []) if str(x).strip()]
            penalty = max(0, min(60, int(obj_b.get("penalty_points", 0))))
            recommended_fix = str(obj_b.get("recommended_fix") or recommended_fix)
    except Exception:
        pass

    crit_pct = int(round(100.0 * sum(1 for v in criteria_checks.values() if v) / max(1, len(criteria_checks))))
    final_score = max(0, min(100, int(round(0.5 * pos_score + 0.5 * crit_pct)) - penalty))

    if has_critical or final_score < 65:
        verdict = "FAIL"
    elif flaws or final_score < 90:
        verdict = "PASS_WITH_WARNINGS"
    else:
        verdict = "PASS"

    return UniversalEvalReport(
        call_id=outcome.call_id,
        verdict=verdict,
        score=final_score,
        criteria_checks=criteria_checks,
        double_critic={
            "pass_a_score": pos_score,
            "criteria_pct": crit_pct,
            "pass_b_critical_flaw": has_critical,
            "pass_b_penalty": penalty,
        },
        flaws_found=flaws,
        strengths=strengths,
        recommended_fix=recommended_fix,
    )
