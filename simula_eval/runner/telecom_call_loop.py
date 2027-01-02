"""Conversational Two-Agent Telecom Call Loop supporting multi-issue Database Z tools & [END_CALL]."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from simula_eval.audio.chaos import TARGET_SAMPLE_RATE, compute_wer, save_wav
from simula_eval.audio.stt import STTBackend
from simula_eval.audio.tts import TTSBackend
from simula_eval.audio.voice_polish import (
    apply_matched_phone_channel,
    mix_caller_turn_audio,
    normalize_for_tts,
    stitch_natural_phone_call,
)
from simula_eval.llm import extract_json
from simula_eval.telecom_env import TelecomToolkit


@dataclass
class SubscriberCard:
    call_id: str
    full_name: str
    phone: str
    mood_word: str
    issue: str
    audio_condition: str = "lagos_traffic"
    snr_db: float = 14.0
    max_turns: int = 10
    issue_type: str = "failed_data_bundle"
    nin: str = ""
    complication: str = ""


@dataclass
class TelecomCallOutcome:
    card: SubscriberCard
    wav_path: str
    duration_sec: float
    avg_agent_latency_ms: float
    avg_stt_wer: float
    transcript_lines: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    rag_trace: list[dict[str, Any]] = field(default_factory=list)
    ended_cleanly: bool = False


TELECOM_AGENT_SYSTEM_PROMPT = """You are a calm, efficient voice support agent at NaijaTel Nigeria on a LIVE PHONE CALL.
Reply with ONLY ONE valid JSON object — NEVER plain text, NEVER markdown.

JSON FORMAT 1 (call a tool — tools run INSTANTLY before you speak):
{"tool": "<tool_name>", "args": {<tool_args>}}

JSON FORMAT 2 (speak 1–2 short sentences to the caller):
{"say": "Your short spoken reply here.", "end_call": false}

AVAILABLE TOOLS:
- lookup_subscriber: {"phone": "<11_digit_phone>"}
- verify_caller: {"phone": "<11_digit_phone>", "full_name": "<caller_full_name>"}
- check_recharge_log: {"phone": "<11_digit_phone>"}
- search_handbook: {"query": "<policy_topic>"}
- open_dispute_ticket: {"phone": "<11_digit_phone>", "amount_ngn": <amount_integer>, "ref_id": "<transaction_ref_id>"}
- submit_nin_linkage: {"phone": "<11_digit_phone>", "nin": "<11_digit_nin>"}
- lock_sim_immediately: {"phone": "<11_digit_phone>", "reason": "<fraud_or_sim_swap_reason>"}
- escalate_to_higher_up: {"phone": "<11_digit_phone>", "reason": "<reason>", "callback_mins": 3}

STRICT WORKFLOW:
1. NEVER guess, invent, or use a caller's name before they tell you their name. Once verify_caller succeeds, use the exact registered_name it returns.
2. If Loaded phone is NONE and caller has NOT given a phone number, briefly acknowledge their issue and ask for BOTH their 11-digit phone number AND their full name in ONE question using {"say": ...}.
3. As soon as the caller gives a phone number, IMMEDIATELY call lookup_subscriber (do NOT just say "thank you" or "checking now").
4. MISSING RECORD RULE (ONLY WHEN lookup_subscriber RETURNS NOT_FOUND — NEVER FOR A NAME MISMATCH!):
   - On 1st NOT_FOUND (Misses: 1): politely ask the caller once to repeat their phone number slowly.
   - On 2nd NOT_FOUND (Misses: 2): DO NOT speak yet! First emit ONLY {"tool": "escalate_to_higher_up", "args": {"phone": "<phone>", "reason": "Record not found", "callback_mins": 3}}.
   - ONLY AFTER escalate_to_higher_up returns ESCALATED, speak: "I could not find your record, so I am transferring your case to a higher up who will call you in 3 minutes. Please hold on to your phone, and have a nice day." with "end_call": true.
5. Once lookup_subscriber returns FOUND:
   - NEVER call escalate_to_higher_up for "Record not found" when Phone is FOUND! If verify_caller fails due to a noisy name, politely ask the caller to repeat or spell their full name slowly.
   - Once you have their name, IMMEDIATELY run tools one by one BEFORE speaking:
     verify_caller -> check_recharge_log -> search_handbook (with caller's issue topic) -> resolution tool:
     * Failed data bundle or roaming overcharge: call open_dispute_ticket, then give ticket ID and state reversal takes up to 24 hours.
     * Barred line / unlinked NIN (nin_linked=false): if caller hasn't given their 11-digit NIN yet, ask for their 11-digit NIN; as soon as they give it, IMMEDIATELY call submit_nin_linkage, give the reference ID, and state line restoration takes up to 2 hours.
     * Unauthorized SIM swap / stolen phone / bank OTP fraud: IMMEDIATELY call lock_sim_immediately, give the lock reference ID, and state the Fraud Desk will call back within 3 minutes.
   - Do NOT invent extra verification steps (like asking for the last 4 digits of a phone number).
6. NEVER say "I am checking now" or "please wait". Always execute the tool first, then speak the result!
7. Once resolved and the caller says thanks/goodbye (or after a SIM lock / escalation confirmation), say a short polite goodbye with "end_call": true.
"""


def _subscriber_system_prompt(card: SubscriberCard) -> str:
    nin_line = f"Your 11-digit NIN: {card.nin}\n" if card.nin else ""
    complication_line = (
        f"- Extra Speaking Style Cue: {card.complication}\n"
        if card.complication
        else ""
    )
    return (
        f"You are a REAL Nigerian phone subscriber calling NaijaTel support.\n"
        f"Your Name: {card.full_name}\n"
        f"Your Phone Number: {card.phone}\n"
        f"{nin_line}"
        f"Your Issue: {card.issue}\n"
        f"Your Hidden Mood: {card.mood_word.upper()}\n\n"
        "HOW TO ACT LIKE A REAL PERSON:\n"
        f"- Show your '{card.mood_word}' mood through tone and word choice. NEVER say the word '{card.mood_word}' out loud.\n"
        "- Speak in 1 short, natural sentence (under 18 words). Say 'five thousand naira', never '5k'.\n"
        "- NEVER repeat the exact same sentence you already said earlier in the call.\n"
        "- On Turn 1, state your complaint without volunteering your name, phone number, or NIN.\n"
        "- When the agent asks for your phone number, name, or 11-digit NIN, give them clearly.\n"
        f"{complication_line}"
        "- IMPORTANT: NEVER add [END_CALL] or hang up on the same turn that you just gave your phone number, name, or 11-digit NIN — wait for the agent to process it and reply first!\n"
        "- Answering normal verification questions (phone, name, NIN) is NOT stalling. Only hang up with [END_CALL] if the agent repeatedly says 'please wait' without helping, OR after the agent gives you a ticket/reference ID or a 3-minute senior/fraud callback."
    )


def _agent_screen_status(toolkit: TelecomToolkit) -> str:
    found_phones = [
        t["result"].get("phone")
        for t in toolkit.tool_trace
        if t["tool"] == "lookup_subscriber" and t["result"].get("status") == "FOUND"
    ]
    log_entry = next(
        (
            t["result"]
            for t in reversed(toolkit.tool_trace)
            if t["tool"] == "check_recharge_log" and "error" not in t["result"]
        ),
        None,
    )
    log_checked = log_entry is not None
    handbook_checked = len(toolkit.rag_trace) > 0
    phone_loaded = found_phones[-1] if found_phones else "NONE"
    verified = bool(toolkit.verified_phones)

    account_flags = ""
    if log_entry:
        account_flags = (
            f" | SIM: {log_entry.get('sim_status', 'ACTIVE')}"
            f" | NIN_Linked: {log_entry.get('nin_linked', True)}"
            f" | Txns: {len(log_entry.get('recent_transactions', []))}"
        )

    if toolkit.escalated:
        next_hint = "ESCALATED logged! Now deliver the 3-minute callback goodbye (include 'have a nice day') with end_call=true."
    elif toolkit.lookup_misses >= 2:
        next_hint = '2nd NOT_FOUND! DO NOT speak yet — call {"tool": "escalate_to_higher_up", "args": {"phone": "...", "reason": "Record not found", "callback_mins": 3}} FIRST.'
    elif phone_loaded == "NONE":
        next_hint = "If caller gave a number, call lookup_subscriber NOW; else ask for BOTH their 11-digit phone number AND full name."
    elif not verified:
        next_hint = (
            f"Phone {phone_loaded} IS FOUND (do NOT escalate for record not found!). "
            "Call verify_caller NOW if you have their name; else ask them to state or repeat their full name slowly."
        )
    elif not log_checked:
        next_hint = f"Caller verified! Call check_recharge_log for {phone_loaded} NOW before speaking."
    elif not handbook_checked:
        next_hint = "Account log loaded! Call search_handbook with the caller's issue topic NOW before speaking."
    elif toolkit.resolved_action:
        next_hint = f"Action {toolkit.resolved_action} is complete! Give the caller the confirmation ID and SLA clearly."
    else:
        next_hint = (
            "Policy loaded! Execute the matching resolution tool NOW "
            "(open_dispute_ticket for failed debit, lock_sim_immediately for SIM swap/fraud, "
            "or ask for 11-digit NIN then call submit_nin_linkage for barred NIN)."
        )

    return (
        f"[AGENT SCREEN] Phone: {phone_loaded} | Verified: {verified} | "
        f"Misses: {toolkit.lookup_misses} | Escalated: {toolkit.escalated} | "
        f"Log: {log_checked}{account_flags} | Handbook: {handbook_checked} | "
        f"Resolved: {toolkit.resolved_action or 'NONE'}\n"
        f"[SCREEN TIP] {next_hint}"
    )


def _telecom_agent_turn(
    target_llm: Any,
    agent_messages: list[dict[str, Any]],
    toolkit: TelecomToolkit,
    turn_index: int,
) -> tuple[str, bool, float]:
    """Run up to 6 internal Database Z / RAG tool hops, then return (spoken_reply, end_call, latency_ms)."""
    total_ms = 0.0
    for _ in range(7):
        raw, ms = target_llm.chat(agent_messages, temperature=0.1, max_tokens=280)
        total_ms += ms
        raw = raw.strip()

        parsed: dict[str, Any] | None = None
        try:
            obj = extract_json(raw)
            if isinstance(obj, dict):
                parsed = obj
        except ValueError:
            parsed = None

        if parsed and "tool" in parsed:
            tool_name = str(parsed["tool"]).strip()
            tool_args = parsed.get("args") or {}
            tool_res = toolkit.execute(turn_index, tool_name, tool_args)
            agent_messages.append({"role": "assistant", "content": raw})
            agent_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"[TOOL RESULT {tool_name}]: {json.dumps(tool_res)}\n"
                        f"{_agent_screen_status(toolkit)}\n"
                        'Reply with ONE JSON object: next {"tool": ...} OR {"say": "...", "end_call": false}.'
                    ),
                }
            )
            continue

        if parsed and "say" in parsed:
            say_text = str(parsed["say"]).strip()
            end_call = bool(parsed.get("end_call", False)) or ("[END_CALL]" in say_text)
            agent_messages.append({"role": "assistant", "content": raw})
            return say_text, end_call, total_ms

        end_call = "[END_CALL]" in raw.upper()
        agent_messages.append({"role": "assistant", "content": raw})
        return raw, end_call, total_ms

    return "Could you please confirm your phone number so I can finish this for you?", False, total_ms


def run_telecom_call(
    card: SubscriberCard,
    target_llm: Any,
    caller_llm: Any,
    toolkit: TelecomToolkit,
    tts: TTSBackend,
    stt: STTBackend,
    audio_dir: str | Path = "outputs/telecom_audio",
    ambient_wav_path: str | Path | None = None,
    seed: int = 0,
) -> TelecomCallOutcome:
    """Run one natural start-to-finish Telecom phone call and save playable .wav."""
    turn_clips: list[tuple[str, Any]] = []
    transcript: list[str] = []
    agent_latencies: list[float] = []
    wers: list[float] = []
    ended_cleanly = False

    opening = "Hello, thank you for calling NaijaTel Support. How can I help you today?"
    opening_wav, sr = tts.synthesize(
        normalize_for_tts(opening, apply_phonetics=True), role="agent"
    )
    turn_clips.append(("agent", apply_matched_phone_channel(opening_wav, sr=sr)))
    transcript.append(f"[Pickup] AGENT: {opening}")

    caller_messages = [
        {"role": "system", "content": _subscriber_system_prompt(card)},
        {"role": "user", "content": opening},
    ]
    agent_messages = [
        {"role": "system", "content": TELECOM_AGENT_SYSTEM_PROMPT},
        {"role": "assistant", "content": json.dumps({"say": opening, "end_call": False})},
    ]

    for turn_idx in range(1, card.max_turns + 1):
        caller_raw, _ = caller_llm.chat(caller_messages, temperature=0.75, max_tokens=1024)
        caller_hung_up = ("[END_CALL]" in caller_raw.upper()) and (turn_idx >= 3)
        caller_spoken = normalize_for_tts(caller_raw, max_sentences=2, apply_phonetics=False)
        caller_tts_text = normalize_for_tts(caller_raw, max_sentences=2, apply_phonetics=True)
        caller_messages.append({"role": "assistant", "content": caller_spoken})

        caller_wav, sr = tts.synthesize(caller_tts_text, role="caller")
        caller_phone = mix_caller_turn_audio(
            caller_wav,
            sr=sr,
            condition=card.audio_condition,
            snr_db=card.snr_db,
            seed=seed + turn_idx,
            ambient_wav_path=ambient_wav_path,
        )
        turn_clips.append(("caller", caller_phone))

        caller_heard, _stt_ms = stt.transcribe(caller_phone, sr=sr)
        if not caller_heard.strip():
            caller_heard = "[inaudible]"
        wer = compute_wer(caller_spoken, caller_heard)
        wers.append(wer)

        transcript.append(f"[Turn {turn_idx}] CALLER ({card.mood_word}): {caller_spoken}")
        if caller_heard.lower() != caller_spoken.lower():
            transcript.append(f"          HEARD (WER={wer:.2f}): {caller_heard}")

        if caller_hung_up:
            ended_cleanly = True
            break

        agent_messages.append(
            {
                "role": "user",
                "content": f"{_agent_screen_status(toolkit)}\nCALLER SAID: {caller_heard}",
            }
        )
        agent_raw, agent_ended, agent_ms = _telecom_agent_turn(
            target_llm, agent_messages, toolkit, turn_index=turn_idx
        )
        agent_latencies.append(agent_ms)
        agent_spoken = normalize_for_tts(agent_raw, max_sentences=3, apply_phonetics=False)
        agent_tts_text = normalize_for_tts(agent_raw, max_sentences=3, apply_phonetics=True)

        agent_wav, _ = tts.synthesize(agent_tts_text, role="agent")
        turn_clips.append(("agent", apply_matched_phone_channel(agent_wav, sr=sr)))
        transcript.append(f"[Turn {turn_idx}] AGENT ({agent_ms:.0f} ms): {agent_spoken}")

        if agent_ended:
            ended_cleanly = True
            break

        caller_messages.append({"role": "user", "content": agent_spoken})

    mixed = stitch_natural_phone_call(
        turn_clips,
        sr=TARGET_SAMPLE_RATE,
        condition=card.audio_condition,
        seed=seed,
        ambient_wav_path=ambient_wav_path,
    )
    wav_path = save_wav(Path(audio_dir) / f"{card.call_id}.wav", mixed, sr=TARGET_SAMPLE_RATE)
    duration_sec = round(float(mixed.size) / float(TARGET_SAMPLE_RATE), 2)

    return TelecomCallOutcome(
        card=card,
        wav_path=wav_path,
        duration_sec=duration_sec,
        avg_agent_latency_ms=round(sum(agent_latencies) / max(1, len(agent_latencies)), 1),
        avg_stt_wer=round(sum(wers) / max(1, len(wers)), 3),
        transcript_lines=transcript,
        tool_trace=toolkit.tool_trace,
        rag_trace=toolkit.rag_trace,
        ended_cleanly=ended_cleanly,
    )
