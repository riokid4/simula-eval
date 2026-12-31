"""End-to-end checkpointed Simula voice evaluation pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simula_eval.audio.stt import STTBackend
from simula_eval.audio.tts import TTSBackend
from simula_eval.models import EvalReport, ScenarioEvaluation, Taxonomy, VoiceScenario
from simula_eval.report import save_report
from simula_eval.runner.call_loop import run_voice_call
from simula_eval.runner.double_critic import evaluate_call_double_critic
from simula_eval.simula.complexity import score_scenario_complexity
from simula_eval.simula.coverage import compute_level_ratio_coverage
from simula_eval.simula.generator import generate_scenarios
from simula_eval.simula.taxonomy import build_taxonomies


def _compute_tier_stats(evaluations: list[ScenarioEvaluation]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for tier in ("easy", "medium", "hard"):
        subset = [e for e in evaluations if e.call.scenario.difficulty_tier == tier]
        passed = sum(1 for e in subset if e.verdict.passed)
        stats[tier] = {
            "total": len(subset),
            "passed": passed,
            "pass_rate": round(passed / len(subset), 3) if subset else 0.0,
        }
    return stats


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_full_pipeline(
    agent_name: str,
    agent_description: str,
    target_system_prompt: str,
    generator: Any,
    critic: Any,
    target_llm: Any,
    tts: TTSBackend,
    stt: STTBackend,
    audio_judge: Any | None = None,
    output_dir: str | Path = "outputs",
    taxonomy_depth: int = 2,
    max_factors: int = 4,
    max_children: int = 3,
    best_of_n: int = 2,
    target_scenarios: int = 6,
    complexify_ratio: float = 0.5,
    max_turns: int = 4,
    elo_batch_size: int = 5,
    elo_appearances: int = 3,
    seed_factors: list[str] | None = None,
    notes: list[str] | None = None,
) -> tuple[EvalReport, Path, Path]:
    """Run all 6 steps with JSON checkpoints after every stage."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Checkpoint 1: Taxonomy (Algorithm 1)
    tax_path = out / "taxonomy.json"
    if tax_path.exists():
        print(f"[1/4] Loaded cached taxonomy from {tax_path}", flush=True)
        taxonomies = [Taxonomy.from_dict(d) for d in json.loads(tax_path.read_text(encoding="utf-8"))]
    else:
        print("[1/4] Building Simula taxonomy (Algorithm 1)...", flush=True)
        taxonomies = build_taxonomies(
            generator=generator,
            critic=critic,
            agent_description=agent_description,
            depth=taxonomy_depth,
            best_of_n=best_of_n,
            max_factors=max_factors,
            max_children=max_children,
            seed_factors=seed_factors,
        )
        _write_json(tax_path, [t.to_dict() for t in taxonomies])
        print(f"[1/4] Saved taxonomy ({len(taxonomies)} factors) to {tax_path}", flush=True)

    # Checkpoint 2: Scenarios (Algorithm 2)
    scn_path = out / "scenarios.json"
    if scn_path.exists():
        print(f"[2/4] Loaded cached scenarios from {scn_path}", flush=True)
        scenarios = [VoiceScenario.from_dict(d) for d in json.loads(scn_path.read_text(encoding="utf-8"))]
    else:
        print(f"[2/4] Generating {target_scenarios} critic-filtered scenarios (Algorithm 2)...", flush=True)
        scenarios = generate_scenarios(
            generator=generator,
            critic=critic,
            agent_description=agent_description,
            taxonomies=taxonomies,
            target_count=target_scenarios,
            complexify_ratio=complexify_ratio,
            max_turns=max_turns,
        )
        _write_json(scn_path, [s.to_dict() for s in scenarios])
        print(f"[2/4] Saved {len(scenarios)} scenarios to {scn_path}", flush=True)

    # Checkpoint 3: Elo Difficulty Tiers (Algorithm 3)
    elo_path = out / "scenarios_elo.json"
    if elo_path.exists():
        print(f"[3/4] Loaded cached Elo ratings from {elo_path}", flush=True)
        scenarios = [VoiceScenario.from_dict(d) for d in json.loads(elo_path.read_text(encoding="utf-8"))]
    else:
        print("[3/4] Scoring complexity & computing Elo tiers (Algorithm 3)...", flush=True)
        scenarios = score_scenario_complexity(
            critic=critic,
            scenarios=scenarios,
            agent_description=agent_description,
            batch_size=elo_batch_size,
            appearances_per_item=elo_appearances,
        )
        _write_json(elo_path, [s.to_dict() for s in scenarios])
        print(f"[3/4] Saved Elo-rated scenarios to {elo_path}", flush=True)

    # Step 4 & 5: Real AI-to-AI voice calls + Double-Critic evaluation
    evaluations: list[ScenarioEvaluation] = []
    audio_dir = out / "audio"
    for idx, scn in enumerate(scenarios):
        print(
            f"[4/4] Call {idx + 1}/{len(scenarios)}: {scn.title} ({scn.difficulty_tier}, Elo {scn.elo_rating:.0f})...",
            flush=True,
        )
        call = run_voice_call(
            scenario=scn,
            target_system_prompt=target_system_prompt,
            target_llm=target_llm,
            caller_llm=generator,
            tts=tts,
            stt=stt,
            audio_dir=audio_dir,
            seed=100 + idx,
        )
        verdict = evaluate_call_double_critic(
            critic=critic,
            call=call,
            audio_judge=audio_judge,
        )
        ev = ScenarioEvaluation(call=call, verdict=verdict)
        evaluations.append(ev)
        _write_json(out / "call_logs.json", [e.to_dict() for e in evaluations])
        print(
            f"      -> {'PASS' if verdict.passed else 'FAIL'} | {call.audio_metrics.duration_sec:.1f}s | WER={call.audio_metrics.avg_stt_wer:.2f}",
            flush=True,
        )

    # Step 6: Coverage + Report
    coverage_by_depth, blind_spots = compute_level_ratio_coverage(taxonomies, scenarios)
    total = len(evaluations)
    passed = sum(1 for e in evaluations if e.verdict.passed)
    avg_lat = round(
        sum(e.call.audio_metrics.avg_agent_latency_ms for e in evaluations) / max(1, total), 1
    )
    avg_wer = round(
        sum(e.call.audio_metrics.avg_stt_wer for e in evaluations) / max(1, total), 3
    )

    report = EvalReport(
        agent_name=agent_name,
        agent_description=agent_description,
        generated_at=datetime.now(timezone.utc).isoformat(),
        generator_model=getattr(generator, "model", "unknown"),
        critic_model=getattr(critic, "model", "unknown"),
        target_model=getattr(target_llm, "model", "unknown"),
        total_scenarios=total,
        pass_rate=round(passed / max(1, total), 3),
        tier_pass_rates=_compute_tier_stats(evaluations),
        coverage_by_depth=coverage_by_depth,
        blind_spots=blind_spots,
        avg_agent_latency_ms=avg_lat,
        avg_stt_wer=avg_wer,
        evaluations=evaluations,
        notes=list(notes or []),
    )

    md_path, json_path = save_report(report, out)
    return report, md_path, json_path
