"""Seedless Simula + Coval-Style FastAPI Server & Tunnel Launcher.

Zero hardcoded domains, personas, test sets, or telecom catalogs.
Works with ANY domain instruction y, ANY agent system prompt, Voice or Fast Text mode,
Denoising N-repeat reliability tests, and live browser mic testing.
"""

from __future__ import annotations

import base64
import io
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

from simula_eval.audio.chaos import TARGET_SAMPLE_RATE, resample_audio
from simula_eval.audio.voice_polish import apply_matched_phone_channel, normalize_for_tts
from simula_eval.coval_metrics import build_universal_item_payload
from simula_eval.coval_store import CovalPlatformStore
from simula_eval.llm import OpenAICompatClient
from simula_eval.runner.universal_loop import (
    _agent_turn,
    evaluate_with_double_critic,
    run_universal_simulation,
)
from simula_eval.simula_core import FactorTaxonomy, SimulaCoreEngine


class TaxonomyPreviewReq(BaseModel):
    instructions: str
    depth: int = 2
    n_factors: int = 4
    best_of_n: int = 2
    branch_width: int = 3
    sample_data: list[Any] | None = None


class TestSetCreateReq(BaseModel):
    name: str
    owner: str = "Operator"
    description: str = ""
    set_type: str = "Simula"  # Simula | Scenario | Transcript | Workflow
    instructions: str = ""
    simula_config: dict[str, Any] = {}
    taxonomies: list[dict[str, Any]] = []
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
    sim_type: str = "Voice Agent"
    model_name: str = "qwen2.5:7b"
    base_url: str = ""
    prompt: str
    description: str = ""


class LaunchRunReq(BaseModel):
    test_set_id: str
    simulator_id: str
    max_calls: int = 4
    mode: str = "voice"  # "voice" or "text"
    denoising_repeats: int = 1
    depth: int = 2
    n_factors: int = 3
    complexity_ratio: float = 0.5
    meta_prompts_per_mix: int = 3
    use_double_critic: bool = True
    metric_ids: list[str] = []


class LiveStartReq(BaseModel):
    simulator_id: str


def create_coval_app(
    target_llm: Any,
    caller_llm: Any,
    tts: Any | None = None,
    stt: Any | None = None,
    store: CovalPlatformStore | None = None,
    audio_dir: str | Path = "outputs/simula_audio",
    target_model_name: str = "qwen2.5:7b",
    default_ollama_base_url: str = "http://127.0.0.1:11434/v1",
) -> FastAPI:
    """Build the domain-agnostic FastAPI server backing the Simula + Coval UI."""
    app = FastAPI(title="SIMULA — Reasoning-Driven Simulation & Evaluation Platform")
    store = store or CovalPlatformStore()
    audio_root = Path(audio_dir)
    audio_root.mkdir(parents=True, exist_ok=True)
    ui_html_path = Path(__file__).parent / "static" / "coval_ui.html"

    live_sessions: dict[str, dict[str, Any]] = {}

    def _resolve_target_llm(sim: dict[str, Any]) -> Any:
        sim_model = (sim.get("model_name") or "").strip()
        sim_url = (sim.get("base_url") or "").strip()
        if not sim_model or (sim_model == target_model_name and not sim_url):
            return target_llm
        return OpenAICompatClient(
            base_url=sim_url or default_ollama_base_url,
            model=sim_model,
            api_key="ollama",
            timeout=180.0,
        )

    def _synth_phone_uri(text: str) -> str:
        if tts is None:
            return ""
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
        avg_score = (
            round(
                sum(r["avg_score"] * max(1, r["total_calls"]) for r in runs) / max(1, total_calls),
                1,
            )
            if runs
            else 0.0
        )
        return {
            "target_model": target_model_name,
            "voice_ready": (tts is not None and stt is not None),
            "total_test_sets": len(store.list_test_sets()),
            "total_simulators": len(store.list_simulators()),
            "total_metrics": len(store.list_metrics()),
            "total_runs": len(runs),
            "total_calls": total_calls,
            "overall_pass_rate": round(100.0 * passed_calls / max(1, total_calls), 1) if total_calls else 0.0,
            "avg_score": avg_score,
        }

    # --- Algorithm 1 Live Taxonomy Preview ---
    @app.post("/api/simula/preview-taxonomy")
    def preview_taxonomy(req: TaxonomyPreviewReq) -> dict[str, Any]:
        if not req.instructions.strip():
            raise HTTPException(status_code=400, detail="Provide plain-English instructions (y) first.")
        engine = SimulaCoreEngine(llm=caller_llm)
        taxonomies = engine.build_taxonomies(
            instructions=req.instructions.strip(),
            depth=req.depth,
            n_factors=req.n_factors,
            best_of_n=req.best_of_n,
            branch_width=req.branch_width,
            sample_data=req.sample_data,
        )
        return {"taxonomies": [t.to_dict() for t in taxonomies]}

    # --- Upload real .wav call recording to transcribe into a replayable test set ---
    @app.post("/api/transcribe-audio")
    async def transcribe_audio(audio: UploadFile = File(...)) -> dict[str, Any]:
        if stt is None:
            raise HTTPException(status_code=400, detail="STT backend is not initialized.")
        raw_bytes = await audio.read()
        raw_audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        audio_16k = resample_audio(raw_audio, int(sr), TARGET_SAMPLE_RATE)
        text, stt_ms = stt.transcribe(audio_16k, sr=TARGET_SAMPLE_RATE)
        return {"transcript": text.strip(), "stt_ms": round(stt_ms, 1)}

    # --- Test Sets ---
    @app.get("/api/test-sets")
    def list_test_sets() -> list[dict[str, Any]]:
        return store.list_test_sets()

    @app.post("/api/test-sets")
    def create_test_set(req: TestSetCreateReq) -> dict[str, Any]:
        return store.create_test_set(
            name=req.name,
            owner=req.owner,
            description=req.description,
            set_type=req.set_type,
            instructions=req.instructions,
            simula_config=req.simula_config,
            taxonomies=req.taxonomies,
            elements=req.elements,
        )

    @app.delete("/api/test-sets/{test_set_id}")
    def delete_test_set(test_set_id: str) -> dict[str, bool]:
        store.delete_test_set(test_set_id)
        return {"deleted": True}

    # --- Metrics ---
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

    # --- Simulators ---
    @app.get("/api/simulators")
    def list_simulators() -> list[dict[str, Any]]:
        return store.list_simulators()

    @app.post("/api/simulators")
    def create_simulator(req: SimulatorCreateReq) -> dict[str, Any]:
        if not req.prompt.strip():
            raise HTTPException(status_code=400, detail="A simulator requires an agent system prompt.")
        return store.create_simulator(
            name=req.name,
            tag=req.tag,
            sim_type=req.sim_type,
            model_name=req.model_name or target_model_name,
            base_url=req.base_url,
            prompt=req.prompt.strip(),
            description=req.description,
        )

    @app.delete("/api/simulators/{sim_id}")
    def delete_simulator(sim_id: str) -> dict[str, bool]:
        store.delete_simulator(sim_id)
        return {"deleted": True}

    # --- Runs ---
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
            raise HTTPException(status_code=404, detail="Item not found")
        return it

    @app.get("/api/audio/{filename}")
    def get_audio(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        for cand in (audio_root / safe_name, Path("outputs/simula_audio") / safe_name):
            if cand.exists():
                return FileResponse(str(cand), media_type="audio/wav")
        raise HTTPException(status_code=404, detail="Audio file not found")

    # --- Background Seedless Simulation Worker ---
    def _execute_run_bg(
        run_id: str,
        test_set: dict[str, Any],
        simulator: dict[str, Any],
        req: LaunchRunReq,
        selected_metrics: list[dict[str, Any]],
    ) -> None:
        taxonomies_dicts: list[dict[str, Any]] = []
        coverage: dict[str, Any] = {}
        elo_leaderboard: list[dict[str, Any]] = []
        items_payloads: list[dict[str, Any]] = []

        try:
            seed = random.randint(1, 9999)
            sim_llm = _resolve_target_llm(simulator)
            engine = SimulaCoreEngine(llm=caller_llm, logger=lambda m: store.append_run_log(run_id, m))

            set_type = test_set.get("set_type", "Simula")
            instructions = (
                test_set.get("instructions")
                or test_set.get("description")
                or f"Evaluate agent '{simulator['name']}' according to its system instructions."
            )
            elements = test_set.get("elements") or []
            n_calls = max(1, min(12, int(req.max_calls)))
            repeats = max(1, min(10, int(req.denoising_repeats)))

            # Build scenario list (either via pure Simula Algorithms 1-3 or direct user elements)
            eval_jobs: list[dict[str, Any]] = []

            if set_type in ("Simula", "Workflow") or not elements:
                saved_tax = test_set.get("taxonomies") or []
                if saved_tax:
                    taxonomies = [FactorTaxonomy.from_dict(t) for t in saved_tax]
                    store.append_run_log(run_id, f"Loaded {len(taxonomies)} saved factor taxonomies from test set.")
                else:
                    store.append_run_log(run_id, f"Running Simula Algorithm 1 (depth={req.depth}, factors={req.n_factors})...")
                    taxonomies = engine.build_taxonomies(
                        instructions=instructions,
                        depth=req.depth,
                        n_factors=req.n_factors,
                        best_of_n=2,
                        branch_width=3,
                        sample_data=elements if isinstance(elements, list) and elements else None,
                    )
                    store.update_test_set_taxonomies(test_set["id"], [t.to_dict() for t in taxonomies])

                taxonomies_dicts = [t.to_dict() for t in taxonomies]
                store.append_run_log(run_id, "Planning compatible sampling strategies (S)...")
                strategies = engine.build_sampling_strategies(instructions, taxonomies)

                store.append_run_log(
                    run_id,
                    f"Running Simula Algorithm 2: generating {n_calls} samples (c={req.complexity_ratio}, K={req.meta_prompts_per_mix}, double_critic={req.use_double_critic})...",
                )
                samples = engine.generate_samples(
                    instructions=instructions,
                    taxonomies=taxonomies,
                    n_samples=n_calls,
                    complexity_ratio=req.complexity_ratio,
                    meta_prompts_per_mix=req.meta_prompts_per_mix,
                    use_critic=True,
                    use_double_critic=req.use_double_critic,
                    strategies=strategies,
                    seed=seed,
                )

                store.append_run_log(run_id, "Running Simula Algorithm 3: Calibrated Batch Elo Complexity Scoring...")
                elo_leaderboard = engine.score_calibrated_complexity(
                    instructions=instructions, samples=samples, seed=seed
                )
                coverage = engine.compute_level_ratio_coverage(taxonomies, samples)
                store.append_run_log(
                    run_id,
                    f"Level Ratio Coverage computed: {coverage.get('overall_coverage_pct', 0)}% overall.",
                )

                for smp in samples:
                    eval_jobs.append(
                        {
                            "sample_id": smp.id,
                            "meta_prompt": smp.meta_prompt,
                            "data": smp.data,
                            "node_mix": smp.node_mix,
                            "complexified": smp.complexified,
                            "elo": smp.elo_complexity,
                            "tier": smp.complexity_tier,
                        }
                    )
            elif set_type == "Transcript":
                user_turns = [
                    str(m.get("content", ""))
                    for m in (elements if isinstance(elements, list) else [])
                    if isinstance(m, dict) and m.get("role") == "user"
                ]
                joined = " ".join(user_turns) or json.dumps(elements)[:600]
                eval_jobs.append(
                    {
                        "sample_id": f"{run_id}_replay",
                        "meta_prompt": f"Dynamically re-simulate this past conversation naturally: {joined}",
                        "data": {"title": f"Replay: {test_set['name']}", "user_goal": joined},
                        "node_mix": {},
                        "complexified": False,
                        "elo": 1500.0,
                        "tier": "medium",
                    }
                )
            else:
                for idx, elem in enumerate((elements if isinstance(elements, list) else [])[:n_calls]):
                    text_prompt = elem.get("prompt") if isinstance(elem, dict) else str(elem)
                    eval_jobs.append(
                        {
                            "sample_id": f"{run_id}_sc_{idx + 1}",
                            "meta_prompt": str(text_prompt),
                            "data": elem if isinstance(elem, dict) else {"title": f"Scenario {idx + 1}", "user_goal": str(elem)},
                            "node_mix": {},
                            "complexified": False,
                            "elo": 1500.0,
                            "tier": "medium",
                        }
                    )

            # Execute each job (with optional Denoising repeats N×)
            total_exec = len(eval_jobs) * repeats
            step_num = 0
            for j_idx, job in enumerate(eval_jobs):
                for rep_idx in range(1, repeats + 1):
                    step_num += 1
                    rep_tag = f"_r{rep_idx}" if repeats > 1 else ""
                    call_id = f"{run_id}_c{j_idx + 1:02d}{rep_tag}"
                    store.append_run_log(
                        run_id,
                        f"[{step_num}/{total_exec}] Running {req.mode.upper()} call {call_id} (Elo {job['elo']:.0f})...",
                    )
                    outcome = run_universal_simulation(
                        call_id=call_id,
                        meta_prompt=job["meta_prompt"],
                        sample_data=job["data"],
                        agent_system_prompt=simulator["prompt"],
                        target_llm=sim_llm,
                        caller_llm=caller_llm,
                        mode=req.mode,
                        tts=tts,
                        stt=stt,
                        audio_dir=audio_root,
                        seed=seed + step_num,
                    )
                    report = evaluate_with_double_critic(
                        instructions=instructions,
                        meta_prompt=job["meta_prompt"],
                        sample_data=job["data"],
                        outcome=outcome,
                        critic_llm=caller_llm,
                    )
                    payload = build_universal_item_payload(
                        sample_id=job["sample_id"],
                        meta_prompt=job["meta_prompt"],
                        sample_data=job["data"],
                        node_mix=job["node_mix"],
                        complexified=job["complexified"],
                        elo_complexity=job["elo"],
                        complexity_tier=job["tier"],
                        outcome=outcome,
                        report=report,
                        critic_llm=caller_llm,
                        custom_metrics=selected_metrics,
                    )
                    store.add_run_item(run_id, payload)
                    items_payloads.append(payload)
                    store.append_run_log(
                        run_id,
                        f"Finished {call_id}: {report.verdict} ({report.score}/100, {outcome.avg_agent_latency_ms:.0f} ms)",
                    )

            store.finalize_run(
                run_id=run_id,
                status="COMPLETED",
                items=items_payloads,
                taxonomies=taxonomies_dicts,
                coverage=coverage,
                elo_leaderboard=elo_leaderboard,
            )
            store.append_run_log(run_id, "Evaluation run COMPLETED.")
        except Exception as exc:
            store.append_run_log(run_id, f"ERROR: {type(exc).__name__}: {exc}")
            store.finalize_run(
                run_id=run_id,
                status="FAILED",
                items=items_payloads,
                taxonomies=taxonomies_dicts,
                coverage=coverage,
                elo_leaderboard=elo_leaderboard,
            )

    @app.post("/api/runs/launch")
    def launch_run(req: LaunchRunReq) -> dict[str, str]:
        ts = store.get_test_set(req.test_set_id)
        if not ts:
            raise HTTPException(status_code=404, detail="Test set not found. Create a Test Set first.")
        sim = store.get_simulator(req.simulator_id)
        if not sim:
            raise HTTPException(status_code=404, detail="Simulator not found. Create a Simulator first.")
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
            mode=req.mode,
            denoising_repeats=req.denoising_repeats,
        )
        t = threading.Thread(
            target=_execute_run_bg,
            args=(run_id, ts, sim, req, selected_metrics),
            daemon=True,
        )
        t.start()
        return {"run_id": run_id, "status": "RUNNING"}

    # --- Live Mic Call Testing (works with ANY user-defined Simulator) ---
    @app.post("/api/live/start")
    def live_start(req: LiveStartReq) -> dict[str, Any]:
        sim = store.get_simulator(req.simulator_id)
        if not sim:
            raise HTTPException(status_code=404, detail="Create a Simulator first to start a live call.")
        sim_llm = _resolve_target_llm(sim)
        session_id = secrets.token_hex(8)
        call_id = f"live_{int(time.time())}"

        agent_messages = [
            {"role": "system", "content": sim["prompt"]},
            {"role": "user", "content": "[CALL CONNECTED] Greet the caller in 1 short sentence."},
        ]
        opening, _end, open_ms = _agent_turn(sim_llm, agent_messages, tool_executor=None, turn_index=0)
        transcript = [{"role": "agent", "meta": f"[Pickup] {sim['name']} ({open_ms:.0f} ms)", "text": opening}]

        live_sessions[session_id] = {
            "call_id": call_id,
            "simulator": sim,
            "sim_llm": sim_llm,
            "turn": 0,
            "ended": False,
            "agent_messages": agent_messages,
            "transcript": transcript,
        }
        return {
            "session_id": session_id,
            "call_id": call_id,
            "simulator_name": sim["name"],
            "transcript": transcript,
            "audio_data_uri": _synth_phone_uri(opening),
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
            if stt is None:
                raise HTTPException(status_code=400, detail="STT backend unavailable; type your message instead.")
            raw_bytes = await audio.read()
            raw_audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            audio_16k = resample_audio(raw_audio, int(sr), TARGET_SAMPLE_RATE)
            user_said, stt_ms = stt.transcribe(audio_16k, sr=TARGET_SAMPLE_RATE)
            user_said = user_said.strip()

        if not user_said:
            return {"transcript": sess["transcript"], "audio_data_uri": "", "ended": sess["ended"]}

        sess["turn"] += 1
        turn_idx = sess["turn"]
        src_tag = f"Whisper {stt_ms:.0f} ms" if stt_ms > 0 else "typed"
        sess["transcript"].append({"role": "user", "meta": f"[Turn {turn_idx}] You ({src_tag})", "text": user_said})

        sess["agent_messages"].append({"role": "user", "content": user_said})
        reply, ended, agent_ms = _agent_turn(
            sess["sim_llm"], sess["agent_messages"], tool_executor=None, turn_index=turn_idx
        )
        sess["ended"] = ended
        sess["transcript"].append(
            {
                "role": "agent",
                "meta": f"[Turn {turn_idx}] {sess['simulator']['name']} ({agent_ms:.0f} ms)"
                + (" [ENDED]" if ended else ""),
                "text": reply,
            }
        )
        return {
            "transcript": sess["transcript"],
            "audio_data_uri": _synth_phone_uri(reply),
            "ended": ended,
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
    tts: Any | None = None,
    stt: Any | None = None,
    port: int = 8050,
    target_model_name: str = "qwen2.5:7b",
    db_path: str | Path = "outputs/simula_platform.sqlite",
    **_ignored_legacy_kwargs: Any,
) -> dict[str, Any]:
    """Start the pure seedless Simula + Coval FastAPI platform & open a free Cloudflare HTTPS tunnel."""
    import uvicorn

    store = CovalPlatformStore(db_path=db_path)
    app = create_coval_app(
        target_llm=target_llm,
        caller_llm=caller_llm,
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
