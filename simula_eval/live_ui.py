"""1-Button Live Call Gradio UI for human-in-the-loop microphone testing of NaijaTel Support AI."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import soundfile as sf

from simula_eval.audio.chaos import TARGET_SAMPLE_RATE, resample_audio, save_wav
from simula_eval.audio.voice_polish import apply_matched_phone_channel, normalize_for_tts
from simula_eval.runner.telecom_call_loop import (
    TELECOM_AGENT_SYSTEM_PROMPT,
    _agent_screen_status,
    _telecom_agent_turn,
)
from simula_eval.telecom_env import (
    DatabaseZ,
    SubscriberRecord,
    TelecomHandbookRAG,
    TelecomToolkit,
)

LIVE_PRESETS: dict[str, dict[str, Any]] = {
    "Failed ₦5,000 Data Bundle — Chinedu Okafor (08034567890)": {
        "hint": (
            "**Your Persona:** You are **Chinedu Okafor**, phone **`0803 456 7890`**. "
            "You bought a ₦5,000 Monthly 20GB Bundle today, airtime was deducted, and you got no data. "
            "Expect: Dispute ticket `TKT-xxxxx` + 24-hour reversal SLA."
        ),
        "record": SubscriberRecord(
            phone="08034567890",
            full_name="Chinedu Okafor",
            nin_linked=True,
            airtime_balance_ngn=420,
            data_balance_mb=15,
            recent_transactions=[
                {
                    "ref_id": "NTX-88412",
                    "type": "data_bundle_purchase",
                    "plan": "Monthly 20GB Bundle",
                    "amount_ngn": 5000,
                    "status": "FAILED_DEBIT_PENDING_REVERSAL",
                    "timestamp": "Today 11:20 AM",
                }
            ],
            sim_status="ACTIVE",
        ),
        "delete_phone": None,
    },
    "NIN-Barred Line — Amina Bello (08129004411 | NIN: 44112233445)": {
        "hint": (
            "**Your Persona:** You are **Amina Bello**, phone **`0812 900 4411`**, "
            "11-digit NIN **`4411 223 3445`**. Your outgoing calls and data were barred for unlinked NIN. "
            "Expect: NIN linkage ref `NIN-xxxxx` + 2-hour restoration SLA."
        ),
        "record": SubscriberRecord(
            phone="08129004411",
            full_name="Amina Bello",
            nin_linked=False,
            airtime_balance_ngn=1500,
            data_balance_mb=0,
            recent_transactions=[],
            sim_status="BARRED_NIN",
        ),
        "delete_phone": None,
    },
    "SIM Swap Fraud Alert — Bayo Oladipo (08065544332)": {
        "hint": (
            "**Your Persona:** You are **Bayo Oladipo**, phone **`0806 554 4332`**. "
            "Your line suddenly lost signal and you are getting unauthorized bank OTPs (SIM swap fraud). "
            "Expect: Immediate SIM freeze `LCK-xxxxx` + 3-minute Fraud Desk callback."
        ),
        "record": SubscriberRecord(
            phone="08065544332",
            full_name="Bayo Oladipo",
            nin_linked=True,
            airtime_balance_ngn=2350,
            data_balance_mb=4200,
            recent_transactions=[],
            sim_status="ACTIVE",
        ),
        "delete_phone": None,
    },
    "Missing Account Escalation — Tunde Balogun (09091112233)": {
        "hint": (
            "**Your Persona:** You are **Tunde Balogun**, phone **`0909 111 2233`** (NOT in Database Z). "
            "Expect: Agent asks you to repeat your number once, then logs a 3-minute higher-up callback escalation and wishes you a nice day."
        ),
        "record": None,
        "delete_phone": "09091112233",
    },
}


def launch_live_call_ui(
    target_llm: Any,
    db: DatabaseZ,
    rag: TelecomHandbookRAG,
    tts: Any,
    stt: Any,
    share: bool = True,
    audio_dir: str | Path = "outputs/live_calls",
) -> Any:
    """Create and launch a live Gradio voice-call tester with real-time SQLite & Tool Trace panels."""
    import gradio as gr

    out_dir = Path(audio_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opening_text = "Hello, thank you for calling NaijaTel Support. How can I help you today?"

    def _synth_agent_wav(text: str, tag: str) -> str:
        spoken_tts = normalize_for_tts(text, max_sentences=3, apply_phonetics=True)
        wav, sr = tts.synthesize(spoken_tts, role="agent")
        phone_wav = apply_matched_phone_channel(wav, sr=sr)
        path = out_dir / f"agent_{tag}_{int(time.time() * 1000)}.wav"
        return save_wav(path, phone_wav, sr=TARGET_SAMPLE_RATE)

    def _format_transcript(lines: list[str]) -> str:
        if not lines:
            return "_Press **Start / Reset Call** to ring NaijaTel Support._"
        return "\n\n".join(lines)

    def _snapshot_sqlite() -> str:
        payload = {
            "dispute_tickets": db.get_tickets()[:10],
            "service_actions_nin_and_sim_lock": db.get_service_actions()[:10],
            "escalations": db.get_escalations()[:10],
        }
        return json.dumps(payload, indent=2)

    def start_call(preset_name: str):
        preset = LIVE_PRESETS.get(preset_name) or next(iter(LIVE_PRESETS.values()))
        if preset["record"] is not None:
            db.upsert(preset["record"])
        if preset["delete_phone"]:
            db.delete(preset["delete_phone"])

        call_id = f"live_{int(time.time())}"
        toolkit = TelecomToolkit(db=db, rag=rag, call_id=call_id)
        agent_messages = [
            {"role": "system", "content": TELECOM_AGENT_SYSTEM_PROMPT},
            {"role": "assistant", "content": json.dumps({"say": opening_text, "end_call": False})},
        ]
        state = {
            "call_id": call_id,
            "turn": 0,
            "ended": False,
            "toolkit": toolkit,
            "agent_messages": agent_messages,
            "transcript": [f"**[Pickup] NaijaTel Agent:** {opening_text}"],
        }
        wav_path = _synth_agent_wav(opening_text, "pickup")
        return (
            state,
            preset["hint"],
            _format_transcript(state["transcript"]),
            wav_path,
            _agent_screen_status(toolkit),
            json.dumps([], indent=2),
            _snapshot_sqlite(),
            None,
            "",
        )

    def handle_user_turn(audio_filepath: str | None, typed_text: str, state: dict[str, Any] | None):
        if not state or "toolkit" not in state:
            return (
                state,
                "_Click **Start / Reset Call** first._",
                None,
                "No active call.",
                "[]",
                _snapshot_sqlite(),
                None,
                "",
            )

        if state.get("ended"):
            return (
                state,
                _format_transcript(state["transcript"] + ["_[Call has ended — click **Start / Reset Call** for a new call.]_"]),
                None,
                _agent_screen_status(state["toolkit"]),
                json.dumps(state["toolkit"].tool_trace, indent=2),
                _snapshot_sqlite(),
                None,
                "",
            )

        user_said = (typed_text or "").strip()
        stt_ms = 0.0
        if not user_said and audio_filepath:
            raw_audio, sr = sf.read(audio_filepath, dtype="float32")
            audio_16k = resample_audio(raw_audio, int(sr), TARGET_SAMPLE_RATE)
            user_said, stt_ms = stt.transcribe(audio_16k, sr=TARGET_SAMPLE_RATE)
            user_said = user_said.strip()

        if not user_said:
            return (
                state,
                _format_transcript(state["transcript"]),
                None,
                _agent_screen_status(state["toolkit"]),
                json.dumps(state["toolkit"].tool_trace, indent=2),
                _snapshot_sqlite(),
                None,
                "",
            )

        state["turn"] += 1
        turn_idx = state["turn"]
        toolkit: TelecomToolkit = state["toolkit"]
        agent_messages = state["agent_messages"]

        stt_tag = f" _(Whisper {stt_ms:.0f} ms)_" if stt_ms > 0 else " _(typed)_"
        state["transcript"].append(f"**[Turn {turn_idx}] You{stt_tag}:** {user_said}")

        agent_messages.append(
            {
                "role": "user",
                "content": f"{_agent_screen_status(toolkit)}\nCALLER SAID: {user_said}",
            }
        )
        agent_raw, agent_ended, agent_ms = _telecom_agent_turn(
            target_llm, agent_messages, toolkit, turn_index=turn_idx
        )
        agent_spoken = normalize_for_tts(agent_raw, max_sentences=3, apply_phonetics=False)
        end_tag = " **[CALL ENDED]**" if agent_ended else ""
        state["transcript"].append(
            f"**[Turn {turn_idx}] NaijaTel Agent ({agent_ms:.0f} ms):** {agent_spoken}{end_tag}"
        )
        state["ended"] = agent_ended

        wav_path = _synth_agent_wav(agent_spoken, f"t{turn_idx}")
        return (
            state,
            _format_transcript(state["transcript"]),
            wav_path,
            _agent_screen_status(toolkit),
            json.dumps(toolkit.tool_trace, indent=2),
            _snapshot_sqlite(),
            None,
            "",
        )

    preset_choices = list(LIVE_PRESETS.keys())

    with gr.Blocks(title="NaijaTel Simula — Live Voice Call Tester") as demo:
        gr.Markdown(
            "# NaijaTel Support AI — Live Human-in-the-Loop Call Tester\n"
            "Pick a subscriber persona, press **Start / Reset Call**, speak into your mic (or type), "
            "hear the agent reply over a telephony filter, and watch **Tool Traces + SQLite Database Z** update live."
        )
        state = gr.State(value=None)

        with gr.Row():
            preset_dd = gr.Dropdown(
                choices=preset_choices,
                value=preset_choices[0],
                label="Test Scenario Preset (Auto-Seeded in SQLite Database Z)",
                scale=3,
            )
            start_btn = gr.Button("Start / Reset Call", variant="primary", scale=1)

        persona_md = gr.Markdown(LIVE_PRESETS[preset_choices[0]]["hint"])

        with gr.Row():
            with gr.Column(scale=5):
                gr.Markdown("### Live Phone Call")
                transcript_md = gr.Markdown("_Click **Start / Reset Call** to begin._")
                agent_audio = gr.Audio(label="NaijaTel Agent Voice Reply", autoplay=True)
                mic_input = gr.Audio(
                    sources=["microphone"],
                    type="filepath",
                    label="Hold / Click to Record Your Voice",
                )
                text_input = gr.Textbox(
                    label="Or Type Your Turn (optional fallback)",
                    placeholder="e.g. My 5000 naira data bundle failed, my number is 08034567890...",
                )
                send_btn = gr.Button("Send Voice / Text Turn", variant="secondary")

            with gr.Column(scale=5):
                gr.Markdown("### Live Observability (Agent Screen + Tools + SQLite)")
                screen_box = gr.Textbox(label="Agent Screen Status", lines=3, interactive=False)
                trace_box = gr.Code(label="Live Tool & Handbook RAG Trace", language="json")
                sqlite_box = gr.Code(label="Live SQLite Database Z Writes", language="json")

        start_btn.click(
            fn=start_call,
            inputs=[preset_dd],
            outputs=[
                state,
                persona_md,
                transcript_md,
                agent_audio,
                screen_box,
                trace_box,
                sqlite_box,
                mic_input,
                text_input,
            ],
        )
        send_btn.click(
            fn=handle_user_turn,
            inputs=[mic_input, text_input, state],
            outputs=[
                state,
                transcript_md,
                agent_audio,
                screen_box,
                trace_box,
                sqlite_box,
                mic_input,
                text_input,
            ],
        )
        text_input.submit(
            fn=handle_user_turn,
            inputs=[mic_input, text_input, state],
            outputs=[
                state,
                transcript_md,
                agent_audio,
                screen_box,
                trace_box,
                sqlite_box,
                mic_input,
                text_input,
            ],
        )

    demo.launch(share=share, debug=False)
    return demo
