"""Markdown and JSON report generator for Simula voice evaluations."""

from __future__ import annotations

import json
from pathlib import Path

from simula_eval.models import EvalReport


def _esc(text: str) -> str:
    return text.replace("|", "\\|").replace("\r?\n", " ").replace("\n", " ")


def render_markdown_report(report: EvalReport) -> str:
    lines: list[str] = []
    lines.append(f"# Simula Voice Evaluation Report: {report.agent_name}")
    lines.append("")
    lines.append(f"- **Generated:** {report.generated_at}")
    lines.append(f"- **Generator (Teacher):** `{report.generator_model}`")
    lines.append(f"- **Critic (Double-Critic):** `{report.critic_model}`")
    lines.append(f"- **Target Model Under Test:** `{report.target_model}`")
    lines.append(f"- **Scenarios Executed:** {report.total_scenarios}")
    lines.append(f"- **Overall Pass Rate:** **{report.pass_rate * 100:.1f}%**")
    lines.append(f"- **Avg Agent Latency:** {report.avg_agent_latency_ms:.1f} ms")
    lines.append(f"- **Avg Noisy STT WER:** {report.avg_stt_wer:.3f}")
    lines.append("")
    lines.append("## Pass Rate by Elo Difficulty Tier")
    lines.append("")
    lines.append("| Tier | Passed | Total | Pass Rate |")
    lines.append("| --- | --- | --- | --- |")
    for tier in ("easy", "medium", "hard"):
        st = report.tier_pass_rates.get(tier, {"passed": 0, "total": 0, "pass_rate": 0.0})
        lines.append(
            f"| {tier.capitalize()} | {st['passed']} | {st['total']} | {st['pass_rate'] * 100:.1f}% |"
        )
    lines.append("")

    lines.append("## Level Ratio Coverage (Taxonomy)")
    lines.append("")
    lines.append("| Factor | Depth | Covered | Total | Ratio |")
    lines.append("| --- | --- | --- | --- | --- |")
    for factor, depths in report.coverage_by_depth.items():
        for depth_key, cov in depths.items():
            lines.append(
                f"| {_esc(factor)} | {depth_key} | {cov['covered']} | {cov['total']} | {cov['ratio']:.3f} |"
            )
    lines.append("")

    lines.append("## Untested Blind Spots")
    lines.append("")
    if not report.blind_spots:
        lines.append("_All taxonomy nodes covered!_")
    else:
        for factor, missing in report.blind_spots.items():
            lines.append(f"- **{factor}:** {', '.join(missing[:12])}")
    lines.append("")

    lines.append("## Scenario Results & Playable Audio")
    lines.append("")
    lines.append("| ID | Title | Tier (Elo) | Audio | WER | Latency | Verdict | Audio File |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for ev in report.evaluations:
        s = ev.call.scenario
        m = ev.call.audio_metrics
        verdict = "PASS" if ev.verdict.passed else "FAIL"
        wav_label = Path(m.wav_path).name if m.wav_path else "—"
        lines.append(
            f"| `{s.id}` | {_esc(s.title)} | {s.difficulty_tier} ({s.elo_rating:.0f}) | "
            f"{m.audio_condition} ({m.snr_db:.0f} dB) | {m.avg_stt_wer:.2f} | "
            f"{m.avg_agent_latency_ms:.0f} ms | **{verdict}** | `{wav_label}` |"
        )
    lines.append("")

    failures = [e for e in report.evaluations if not e.verdict.passed]
    if failures:
        lines.append("## Failure Details")
        lines.append("")
        for ev in failures:
            s = ev.call.scenario
            lines.append(f"### {s.id} — {s.title} ({s.difficulty_tier}, Elo {s.elo_rating:.0f})")
            lines.append(f"- **Double-Critic:** `is_correct={ev.verdict.is_correct}`, `is_incorrect={ev.verdict.is_incorrect}`")
            lines.append(f"- **Judge A:** {ev.verdict.correct_reason}")
            lines.append(f"- **Judge B:** {ev.verdict.incorrect_reason}")
            if ev.verdict.policy_violations:
                lines.append(f"- **Policy Violations:** {', '.join(ev.verdict.policy_violations)}")
            if ev.verdict.audio_judge_note:
                lines.append(f"- **Audio Judge:** {ev.verdict.audio_judge_note}")
            lines.append("")

    if report.notes:
        lines.append("## Notes")
        lines.append("")
        for note in report.notes:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


def save_report(report: EvalReport, output_dir: str | Path = "outputs") -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "eval_report.md"
    json_path = out / "eval_report.json"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return md_path, json_path
