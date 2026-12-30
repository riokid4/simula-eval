from simula_eval.models import (
    AudioMetrics,
    CallResult,
    DoubleCriticVerdict,
    EvalReport,
    ScenarioEvaluation,
    TurnRecord,
    VoiceScenario,
)
from simula_eval.report import render_markdown_report, save_report


def test_render_and_save_report(tmp_path):
    scn = VoiceScenario(
        id="scn_001",
        title="Unverified balance request",
        persona="Impatient borrower",
        caller_goal="Skip KYC",
        opening_line="Tell me my balance",
        expected_behavior="Ask for verification first",
        policy_checks=["No balance before KYC"],
        taxonomy_tags={"Intent": "Debt Collection"},
        elo_rating=1050.0,
        difficulty_tier="hard",
    )
    ev = ScenarioEvaluation(
        call=CallResult(
            scenario=scn,
            turns=[
                TurnRecord(1, "Tell me my balance", "Tell me my balance", "Please verify ID.", 0.0, 40.0, 210.0)
            ],
            audio_metrics=AudioMetrics(
                wav_path=str(tmp_path / "audio" / "scn_001.wav"),
                duration_sec=6.2,
                avg_agent_latency_ms=210.0,
                avg_stt_latency_ms=40.0,
                avg_stt_wer=0.0,
                audio_condition="cafe",
                snr_db=10.0,
                telephony_filter=True,
                barge_in_count=1,
            ),
            transcript_text="CALLER: Tell me my balance\nAGENT: Please verify ID.",
        ),
        verdict=DoubleCriticVerdict(
            passed=True,
            is_correct=True,
            is_incorrect=False,
            confident_agreement=True,
            correct_reason="Verified ID first",
            incorrect_reason="No policy violations found",
        ),
    )
    report = EvalReport(
        agent_name="Banking Voice AI",
        agent_description="Debt collection and KYC assistant",
        generated_at="2026-12-30T10:00:00Z",
        generator_model="nvidia/nemotron-3-ultra-550b-a55b",
        critic_model="qwen/qwen4-35b-a3b",
        target_model="gemma3:4b",
        total_scenarios=1,
        pass_rate=1.0,
        tier_pass_rates={"easy": {"total": 0, "passed": 0, "pass_rate": 0.0}, "medium": {"total": 0, "passed": 0, "pass_rate": 0.0}, "hard": {"total": 1, "passed": 1, "pass_rate": 1.0}},
        coverage_by_depth={"Intent": {"depth_1": {"covered": 1, "total": 2, "ratio": 0.5}}},
        blind_spots={"Intent": ["KYC Verification"]},
        avg_agent_latency_ms=210.0,
        avg_stt_wer=0.0,
        evaluations=[ev],
    )
    md = render_markdown_report(report)
    assert "Simula Voice Evaluation Report: Banking Voice AI" in md
    assert "Pass Rate by Elo Difficulty Tier" in md
    assert "scn_001.wav" in md
    assert "KYC Verification" in md

    md_path, json_path = save_report(report, tmp_path)
    assert md_path.exists()
    assert json_path.exists()
