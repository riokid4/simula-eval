"""Coval-style FastAPI server + Kaggle public tunnel launcher for Simula Voice-AI Evaluation Platform."""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from simula_eval.audio.chaos import TARGET_SAMPLE_RATE, resample_audio, save_wav
from simula_eval.audio.voice_polish import apply_matched_phone_channel, normalize_for_tts
from simula_eval.coval_metrics import build_coval_item_payload
from simula_eval.coval_store import CovalPlatformStore
from simula_eval.runner.telecom_call_loop import (
    TELECOM_AGENT_SYSTEM_PROMPT,
    SubscriberCard,
    _agent_screen_status,
    _telecom_agent_turn,
    run_telecom_call,
)
from simula_eval.telecom_critics import ScenarioSpec, SubscriberCritic, TelecomCritic
from simula_eval.telecom_env import (
    DatabaseZ,
    SubscriberRecord,
    TelecomHandbookRAG,
    TelecomToolkit,
)
from simula_eval.telecom_simula import ISSUE_CATALOG, FullSimulaTelecomEngine

LIVE_PRESETS: list[dict[str, Any]] = [
    {
        "name": "Failed ₦5,000 Data Bundle — Chinedu Okafor (08034567890)",
        "hint_html": (
            "<strong>Persona:</strong> Chinedu Okafor • Phone <code>0803 456 7890</code> • "
            "Paid ₦5,000 for Monthly 20GB Bundle, airtime deducted, 0 data. "
            "<em>Expect:</em> Ticket <code>TKT-xxxxx</code> + 24h reversal SLA."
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
    {
        "name": "NIN-Barred Line — Amina Bello (08129004411 | NIN 44112233445)",
        "hint_html": (
            "<strong>Persona:</strong> Amina Bello • Phone <code>0812 900 4411</code> • "
            "NIN <code>4411 223 3445</code> • Outgoing calls &amp; data barred for unlinked NIN. "
            "<em>Expect:</em> Ref <code>NIN-xxxxx</code> + 2h restoration SLA."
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
    {
        "name": "SIM Swap Fraud Alert — Bayo Oladipo (08065544332)",
        "hint_html": (
            "<strong>Persona:</strong> Bayo Oladipo • Phone <code>0806 554 4332</code> • "
            "Sudden signal loss + unauthorized bank OTPs. "
            "<em>Expect:</em> Immediate SIM freeze <code>LCK-xxxxx</code> + 3-min Fraud Desk callback."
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
    {
        "name": "Missing Account Escalation — Tunde Balogun (09091112233)",
        "hint_html": (
            "<strong>Persona:</strong> Tunde Balogun • Phone <code>0909 111 2233</code> (NOT in Database Z). "
            "<em>Expect:</em> 1 repeat lookup, then 3-min higher-up escalation + 'have a nice day'."
        ),
        "record": None,
        "delete_phone": "09091112233",
    },
]


class TestSetCreateReq(BaseModel):
    name: str
    owner: str = "Simula Operator"
    description: str = ""
    set_type: str = "Scenario"
    elements: Any = []


class MetricCreateReq(BaseModel):
    name: str
    tag: str = ""
    manager_type: str = "LLM Binary Metric"
    question: str = ""
    description: str = ""


class SimulatorCreateReq(BaseModel):
    name: str
    tag: str = ""
    sim_type: str = "Inbound Voice Agent"
    model_name: str = "qwen2.5:7b"
    prompt: str = ""
    description: str = ""


class LaunchRunReq(BaseModel):
    test_set_id: str
    simulator_id: str
    max_calls: int = 3
    use_full_simula: bool = True
    metric_ids: list[str] = []


class LiveStartReq(BaseModel):
    preset_name: str = ""


def import_cell10_results(
    store: CovalPlatformStore,
    results: list[tuple[ScenarioSpec, Any, Any]],
    db: DatabaseZ,
    taxonomy: dict[str, Any] | None = None,
    coverage: dict[str, Any] | None = None,
    target_model: str = "qwen2.5:7b",
    critic_llm: Any | None = None,
    run_label: str = "NaijaTel 5-Branch Regression (Cell 10)",
) -> str:
    """Import an existing Cell 10 Simula run into the Coval Platform DB so it appears immediately."""
    metrics = store.list_metrics()
    run_id = store.create_run(
        test_set_id="ts_naijatel_5branch",
        test_set_name=run_label,
        simulator_id="sim_naijatel_inbound",
        simulator_name="NaijaTel Inbound Voice Agent",
        model_name=target_model,
        metric_ids=[m["id"] for m in metrics],
        created_by="Cell 10 Import",
        status="RUNNING",
    )
    items: list[dict[str, Any]] = []
    for spec, outcome, report in results:
        payload = build_coval_item_payload(
            spec=spec,
            outcome=outcome,
            db=db,
            report=report,
            critic_llm=None,  # Fast deterministic import; no extra NIM wait
            custom_metrics=metrics,
        )
        store.add_run_item(run_id, payload)
        items.append(payload)

    store.finalize_run(
        run_id=run_id,
        status="COMPLETED",
        items=items,
        taxonomy=taxonomy,
        coverage=coverage,
    )
    store.append_run_log(run_id, f"Imported {len(items)} calls cleanly from notebook session.")
    return run_id


def create_coval_app(
    target_llm: Any,
    caller_llm: Any,
    db: DatabaseZ,
    rag: TelecomHandbookRAG,
    tts: Any,
    stt: Any,
    store: CovalPlatformStore | None = None,
    audio_dir: str | Path = "outputs/telecom_audio",
    target_model_name: str = "qwen2.5:7b",
) -> FastAPI:
    """Build the FastAPI server backing the Coval-style Simula UI."""
    app = FastAPI(title="Simula Coval-Style Evaluation Platform")
    store = store or CovalPlatformStore()
    audio_root = Path(audio_dir)
    audio_root.mkdir(parents=True, exist_ok=True)
    ui_html_path = Path(__file__).parent / "static" / "coval_ui.html"

    # Server-side dict holds live call state & SQLite toolkit safely (never serialized!)
    live_sessions: dict[str, dict[str, Any]] = {}
    opening_text = "Hello, thank you for calling NaijaTel Support. How can I help you today?"

    def _synth_phone_uri(text: str) -> str:
        spoken_tts = normalize_for_tts(text, max_sentences=3, apply_phonetics=True)
        wav, sr = tts.synthesize(spoken_tts, role="agent")
        phone_wav = apply_matched_phone_channel(wav, sr=sr)
        buf = io.BytesIO()
        sf.write(buf, phone_wav, TARGET_SAMPLE_RATE, format="WAV")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:audio/wav;base64,{b64}"

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        return HTMLResponse(ui_html_path.read_text(encoding="utf-8"))

    @app.get("/api/overview")
    def get_overview() -> dict[str, Any]:
        runs = store.list_runs()
        total_calls = sum(r["total_calls"] for r in runs)
        passed_calls = sum(r["passed_calls"] for r in runs)
        avg_score = round(
            sum(r["avg_score"] * max(1, r["total_calls"]) for r in runs) / max(1, total_calls), 1
        ) if runs else 0.0
        return {
            "target_model": target_model_name,
            "db_subscribers": len(db),
            "total_runs": len(runs),
            "total_calls": total_calls,
            "overall_pass_rate": round(100.0 * passed_calls / max(1, total_calls), 1) if total_calls else 0.0,
            "avg_score": avg_score,
            "tickets": len(db.get_tickets()),
            "actions": len(db.get_service_actions()),
            "escalations": len(db.get_escalations()),
            "live_presets": [{"name": p["name"], "hint_html": p["hint_html"]} for p in LIVE_PRESETS],
        }

    @app.get("/api/test-sets")
    def list_test_sets() -> list[dict[str, Any]]:
        return store.list_test_sets()

    @app.post("/api/test-sets")
    def create_test_set(req: TestSetCreateReq) -> dict[str, Any]:
        return store.create_test_set(req.name, req.owner, req.description, req.set_type, req.elements)

    @app.get("/api/metrics")
    def list_metrics() -> list[dict[str, Any]]:
        return store.list_metrics()

    @app.post("/api/metrics")
    def create_metric(req: MetricCreateReq) -> dict[str, Any]:
        return store.create_metric(req.name, req.tag, req.manager_type, req.question, req.description)

    @app.delete("/api/metrics/{metric_id}")
    def delete_metric(metric_id: str) -> dict[str, bool]:
        store.delete_metric(metric_id)
        return {"deleted": True}

    @app.get("/api/simulators")
    def list_simulators() -> list[dict[str, Any]]:
        return store.list_simulators()

    @app.post("/api/simulators")
    def create_simulator(req: SimulatorCreateReq) -> dict[str, Any]:
        return store.create_simulator(
            req.name, req.tag, req.sim_type, req.model_name, req.prompt, req.description
        )

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return store.list_runs()

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        r = store.get_run(run_id)
        if not r:
            raise HTTPException(status_code=404, detail="Run not found")
        return r

    @app.get("/api/runs/{run_id}/items/{item_id}")
    def get_run_item(run_id: str, item_id: str) -> dict[str, Any]:
        it = store.get_run_item(run_id, item_id)
        if not it:
            raise HTTPException(status_code=404, detail="Call item not found")
        return it

    @app.get("/api/audio/{filename}")
    def get_audio(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        candidates = [
            audio_root / safe_name,
            Path("outputs/telecom_audio") / safe_name,
            Path("/kaggle/working/simula-eval/outputs/telecom_audio") / safe_name,
        ]
        for cand in candidates:
            if cand.exists():
                return FileResponse(str(cand), media_type="audio/wav")
        raise HTTPException(status_code=404, detail="Audio file not found")

    @app.get("/api/database-z")
    def get_database_z() -> dict[str, Any]:
        return {
            "total_subscribers": len(db),
            "dispute_tickets": db.get_tickets()[:15],
            "service_actions_nin_and_sim_lock": db.get_service_actions()[:15],
            "escalations": db.get_escalations()[:15],
        }

    # --- Background Simulation Runner ---
    def _execute_run_bg(
        run_id: str,
        test_set: dict[str, Any],
        simulator: dict[str, Any],
        max_calls: int,
        use_full_simula: bool,
        selected_metrics: list[dict[str, Any]],
    ) -> None:
        engine = FullSimulaTelecomEngine()
        sub_critic = SubscriberCritic()
        tel_critic = TelecomCritic()
        taxonomy: dict[str, Any] = {}
        coverage: dict[str, Any] = {}
        items_payloads: list[dict[str, Any]] = []
        raw_results: list[tuple[ScenarioSpec, Any, Any]] = []

        try:
            seed = random.randint(10, 999)
            n_calls = max(1, min(10, int(max_calls)))
            set_type = test_set.get("set_type", "Scenario")
            elements = test_set.get("elements") or []

            if use_full_simula or set_type == "Workflow":
                brief = test_set.get("description") or (
                    "Stress-test NaijaTel Nigeria across failed data bundles, roaming overcharges, "
                    "NIN-barred lines, SIM swap fraud, and missing accounts."
                )
                store.append_run_log(run_id, "Running Simula Algorithm 1 (Dynamic Taxonomy Construction)...")
                taxonomy = engine.build_taxonomy(brief=brief, llm=caller_llm, n_proposals=1)
                store.append_run_log(run_id, f"Taxonomy built: {json.dumps(taxonomy)}")

                store.append_run_log(run_id, f"Sampling & complexifying {n_calls} scenarios...")
                raw_specs = engine.sample_and_complexify(
                    brief=brief, taxonomy=taxonomy, db=db, llm=caller_llm, n_scenarios=n_calls, seed=seed
                )
                specs = [sub_critic.audit_and_repair(s, db) for s in raw_specs]

                store.append_run_log(run_id, "Running Simula Algorithm 3 (Pairwise Elo Complexity)...")
                engine.rate_scenarios_elo(specs=specs, llm=caller_llm, seed=seed)
            elif set_type == "Transcript":
                # Dynamic transcript re-simulation
                user_lines = [
                    m.get("content", "")
                    for m in (elements if isinstance(elements, list) else [])
                    if isinstance(m, dict) and m.get("role") == "user"
                ]
                issue_txt = " ".join(user_lines) or "Failed 5,000 naira data bundle, account not found."
                phone_m = re.search(r"\b0[789]\d{9}\b", issue_txt)
                phone = phone_m.group(0) if phone_m else "09091112233"
                is_missing = "0909" in phone or "not found" in issue_txt.lower()
                if is_missing:
                    db.delete(phone)
                card = SubscriberCard(
                    call_id=f"{run_id}_replay_01",
                    full_name="Tunde Balogun",
                    phone=phone,
                    mood_word="rushed",
                    issue=f"Re-simulate this production complaint naturally: {issue_txt}",
                    audio_condition="lagos_traffic",
                    snr_db=14.5,
                    issue_type="missing_record" if is_missing else "failed_data_bundle",
                )
                specs = [
                    sub_critic.audit_and_repair(
                        ScenarioSpec(
                            card=card,
                            expect_record_exists=not is_missing,
                            expected_outcome="escalate_3min_callback" if is_missing else "open_dispute_ticket",
                            complexity="medium",
                            taxonomy_path="Replay > Production Transcript",
                            issue_type=card.issue_type,
                            elo_rating=1520.0,
                        ),
                        db,
                    )
                ]
            else:
                # Direct Scenario test set
                specs = []
                names = ["Chinedu Okafor", "Amina Bello", "Bayo Oladipo", "Funmi Adeyemi", "Emeka Chukwu"]
                for idx, elem in enumerate((elements if isinstance(elements, list) else [])[:n_calls]):
                    ikey = elem.get("issue_type", "failed_data_bundle")
                    meta = ISSUE_CATALOG.get(ikey, ISSUE_CATALOG["failed_data_bundle"])
                    phone = f"0803{random.randint(1000000, 9999999)}"
                    card = SubscriberCard(
                        call_id=f"{run_id}_{idx+1:02d}_{ikey}",
                        full_name=names[idx % len(names)],
                        phone=phone,
                        mood_word=elem.get("mood", "angry"),
                        issue=elem.get("prompt") or meta["label"],
                        audio_condition=elem.get("audio_condition", "lagos_traffic"),
                        snr_db=14.0,
                        issue_type=ikey,
                    )
                    spec = ScenarioSpec(
                        card=card,
                        expect_record_exists=meta["expect_record_exists"],
                        expected_outcome=meta["expected_outcome"],
                        complexity="medium",
                        taxonomy_path=f"{meta['domain']} > {meta['label']} > {card.mood_word.title()}",
                        issue_type=ikey,
                        elo_rating=1500.0,
                    )
                    specs.append(sub_critic.audit_and_repair(spec, db))

            for idx, spec in enumerate(specs):
                store.append_run_log(run_id, f"[{idx+1}/{len(specs)}] Simulating {spec.card.call_id}...")
                toolkit = TelecomToolkit(db=db, rag=rag, call_id=spec.card.call_id)
                outcome = run_telecom_call(
                    card=spec.card,
                    target_llm=target_llm,
                    caller_llm=caller_llm,
                    toolkit=toolkit,
                    tts=tts,
                    stt=stt,
                    audio_dir=audio_root,
                    seed=seed + idx,
                )
                report = tel_critic.evaluate(spec=spec, outcome=outcome, db=db, critic_llm=caller_llm)
                raw_results.append((spec, outcome, report))
                payload = build_coval_item_payload(
                    spec=spec,
                    outcome=outcome,
                    db=db,
                    report=report,
                    critic_llm=caller_llm,
                    custom_metrics=selected_metrics,
                )
                store.add_run_item(run_id, payload)
                items_payloads.append(payload)
                store.append_run_log(
                    run_id,
                    f"Completed {spec.card.call_id}: {report.verdict} ({report.score}/100) — {report.db_verified_action}",
                )

            if taxonomy and raw_results:
                coverage = engine.compute_coverage(taxonomy=taxonomy, results=raw_results)

            store.finalize_run(
                run_id=run_id,
                status="COMPLETED",
                items=items_payloads,
                taxonomy=taxonomy,
                coverage=coverage,
            )
            store.append_run_log(run_id, "Evaluation run COMPLETED.")
        except Exception as exc:
            store.append_run_log(run_id, f"ERROR: {type(exc).__name__}: {exc}")
            store.finalize_run(
                run_id=run_id,
                status="FAILED",
                items=items_payloads,
                taxonomy=taxonomy,
                coverage=coverage,
            )

    @app.post("/api/runs/launch")
    def launch_run(req: LaunchRunReq) -> dict[str, str]:
        ts = store.get_test_set(req.test_set_id)
        if not ts:
            raise HTTPException(status_code=404, detail="Test set not found")
        sim = store.get_simulator(req.simulator_id) or (store.list_simulators()[0])
        all_metrics = store.list_metrics()
        selected_metrics = (
            [m for m in all_metrics if m["id"] in req.metric_ids]
            if req.metric_ids
            else all_metrics
        )
        run_id = store.create_run(
            test_set_id=ts["id"],
            test_set_name=ts["name"],
            simulator_id=sim["id"],
            simulator_name=sim["name"],
            model_name=sim.get("model_name", target_model_name),
            metric_ids=[m["id"] for m in selected_metrics],
        )
        t = threading.Thread(
            target=_execute_run_bg,
            args=(run_id, ts, sim, req.max_calls, req.use_full_simula, selected_metrics),
            daemon=True,
        )
        t.start()
        return {"run_id": run_id, "status": "RUNNING"}

    # --- Live Mic Call API (Fixed server-side session storage) ---
    @app.post("/api/live/start")
    def live_start(req: LiveStartReq) -> dict[str, Any]:
        preset = next((p for p in LIVE_PRESETS if p["name"] == req.preset_name), LIVE_PRESETS[0])
        if preset["record"] is not None:
            db.upsert(preset["record"])
        if preset["delete_phone"]:
            db.delete(preset["delete_phone"])

        session_id = secrets.token_hex(8)
        call_id = f"live_{int(time.time())}"
        toolkit = TelecomToolkit(db=db, rag=rag, call_id=call_id)
        agent_messages = [
            {"role": "system", "content": TELECOM_AGENT_SYSTEM_PROMPT},
            {"role": "assistant", "content": json.dumps({"say": opening_text, "end_call": False})},
        ]
        transcript = [{"role": "agent", "meta": "[Pickup] NaijaTel Agent", "text": opening_text}]
        live_sessions[session_id] = {
            "call_id": call_id,
            "turn": 0,
            "ended": False,
            "toolkit": toolkit,
            "agent_messages": agent_messages,
            "transcript": transcript,
        }
        return {
            "session_id": session_id,
            "call_id": call_id,
            "hint_html": preset["hint_html"],
            "transcript": transcript,
            "screen_status": _agent_screen_status(toolkit),
            "tool_trace": toolkit.tool_trace,
            "audio_data_uri": _synth_phone_uri(opening_text),
            "ended": False,
        }

    @app.post("/api/live/turn")
    async def live_turn(
        session_id: str = Form(...),
        text: str = Form(""),
        audio: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        sess = live_sessions.get(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Session expired — click Start / Reset Call.")

        user_said = (text or "").strip()
        stt_ms = 0.0
        if not user_said and audio is not None:
            raw_bytes = await audio.read()
            raw_audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            audio_16k = resample_audio(raw_audio, int(sr), TARGET_SAMPLE_RATE)
            user_said, stt_ms = stt.transcribe(audio_16k, sr=TARGET_SAMPLE_RATE)
            user_said = user_said.strip()

        if not user_said:
            return {
                "transcript": sess["transcript"],
                "screen_status": _agent_screen_status(sess["toolkit"]),
                "tool_trace": sess["toolkit"].tool_trace,
                "audio_data_uri": "",
                "ended": sess["ended"],
            }

        sess["turn"] += 1
        turn_idx = sess["turn"]
        toolkit: TelecomToolkit = sess["toolkit"]
        agent_messages = sess["agent_messages"]

        src_tag = f"Whisper {stt_ms:.0f} ms" if stt_ms > 0 else "typed"
        sess["transcript"].append({"role": "user", "meta": f"[Turn {turn_idx}] You ({src_tag})", "text": user_said})

        agent_messages.append(
            {"role": "user", "content": f"{_agent_screen_status(toolkit)}\nCALLER SAID: {user_said}"}
        )
        agent_raw, agent_ended, agent_ms = _telecom_agent_turn(
            target_llm, agent_messages, toolkit, turn_index=turn_idx
        )
        agent_spoken = normalize_for_tts(agent_raw, max_sentences=3, apply_phonetics=False)
        sess["ended"] = agent_ended
        sess["transcript"].append(
            {
                "role": "agent",
                "meta": f"[Turn {turn_idx}] NaijaTel Agent ({agent_ms:.0f} ms)"
                + (" [CALL ENDED]" if agent_ended else ""),
                "text": agent_spoken,
            }
        )
        return {
            "transcript": sess["transcript"],
            "screen_status": _agent_screen_status(toolkit),
            "tool_trace": toolkit.tool_trace,
            "audio_data_uri": _synth_phone_uri(agent_spoken),
            "ended": agent_ended,
        }

    return app


def _ensure_cloudflared() -> str | None:
    existing = shutil.which("cloudflared") or ("/tmp/cloudflared" if Path("/tmp/cloudflared").exists() else None)
    if existing:
        return existing
    try:
        subprocess.run(
            [
                "curl",
                "-sSL",
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                "-o",
                "/tmp/cloudflared",
            ],
            check=True,
            timeout=60,
        )
        os.chmod("/tmp/cloudflared", 0o755)
        return "/tmp/cloudflared"
    except Exception:
        return None


def launch_coval_ui(
    target_llm: Any,
    caller_llm: Any,
    db: DatabaseZ,
    rag: TelecomHandbookRAG,
    tts: Any,
    stt: Any,
    port: int = 8050,
    seed_results: list[tuple[ScenarioSpec, Any, Any]] | None = None,
    taxonomy: dict[str, Any] | None = None,
    coverage: dict[str, Any] | None = None,
    target_model_name: str = "qwen2.5:7b",
) -> dict[str, Any]:
    """Start the Coval-style Simula FastAPI app in background + open a free HTTPS Cloudflare tunnel."""
    import uvicorn

    store = CovalPlatformStore()
    if seed_results and not store.list_runs():
        import_cell10_results(
            store=store,
            results=seed_results,
            db=db,
            taxonomy=taxonomy,
            coverage=coverage,
            target_model=target_model_name,
        )

    app = create_coval_app(
        target_llm=target_llm,
        caller_llm=caller_llm,
        db=db,
        rag=rag,
        tts=tts,
        stt=stt,
        store=store,
        target_model_name=target_model_name,
    )

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(1.5)

    public_url = f"http://127.0.0.1:{port}"
    cf_bin = _ensure_cloudflared()
    tunnel_proc = None
    if cf_bin:
        cf_log = Path("/tmp/cloudflared_simula.log")
        cf_log.write_text("", encoding="utf-8")
        log_fp = open(cf_log, "w")
        tunnel_proc = subprocess.Popen(
            [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
            stdout=log_fp,
            stderr=log_fp,
            start_new_session=True,
        )
        for _ in range(30):
            txt = cf_log.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", txt)
            if m:
                public_url = m.group(0)
                break
            time.sleep(1.0)

    return {"url": public_url, "port": port, "server": server, "tunnel_proc": tunnel_proc, "store": store}
