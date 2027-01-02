"""Coval-style analytics: per-turn Sentiment, Tool Call Effectiveness (4x /5), Workflow Path & Custom Metrics."""

from __future__ import annotations

import json
import re
from typing import Any

from simula_eval.llm import extract_json
from simula_eval.runner.telecom_call_loop import TelecomCallOutcome
from simula_eval.telecom_critics import ScenarioSpec, TelecomCriticReport
from simula_eval.telecom_env import DatabaseZ


def _extract_agent_turns(transcript_lines: list[str]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    idx = 0
    for line in transcript_lines:
        if "] AGENT" in line:
            text = line.split(":", 1)[1].strip() if ":" in line else line
            turns.append({"turn": idx, "text": text})
            idx += 1
    return turns


def _heuristic_sentiment_turns(agent_turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fast deterministic fallback for per-turn sentiment curves (0.0 - 1.0)."""
    polite_words = ("please", "thank", "sorry", "apolog", "understand", "nice day", "patience", "glad")
    encourage_words = ("help", "assist", "resolve", "restored", "reversed", "ticket", "call you", "protect", "secure")
    prof_words = ("account", "verify", "record", "hours", "minutes", "reference", "dispute", "fraud", "nin")
    rude_words = ("ridiculous", "whatever", "shut up", "can't help", "not my problem")

    series = []
    for t in agent_turns:
        low = t["text"].lower()
        rude = 0.04 + (0.35 if any(w in low for w in rude_words) else 0.0)
        polite = min(0.96, 0.58 + 0.14 * sum(1 for w in polite_words if w in low))
        encouraging = min(0.94, 0.42 + 0.14 * sum(1 for w in encourage_words if w in low))
        professional = min(0.97, 0.68 + 0.09 * sum(1 for w in prof_words if w in low))
        series.append(
            {
                "turn": t["turn"],
                "rude": round(rude, 2),
                "polite": round(polite, 2),
                "encouraging": round(encouraging, 2),
                "professional": round(professional, 2),
            }
        )
    return series or [{"turn": 0, "rude": 0.05, "polite": 0.75, "encouraging": 0.65, "professional": 0.80}]


def compute_sentiment_series(
    outcome: TelecomCallOutcome,
    llm: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Return per-turn sentiment curves + aggregate breakdown (Rude / Polite / Encouraging / Professional)."""
    agent_turns = _extract_agent_turns(outcome.transcript_lines)
    series = _heuristic_sentiment_turns(agent_turns)

    if llm is not None and agent_turns:
        compact = "\n".join(f"Turn {t['turn']}: {t['text']}" for t in agent_turns[:8])
        prompt = (
            "Score each support agent turn below on 4 dimensions from 0.0 to 1.0: "
            "rude, polite, encouraging, professional.\n"
            f"{compact}\n\n"
            'Return ONLY valid JSON array: [{"turn":0,"rude":0.05,"polite":0.8,"encouraging":0.7,"professional":0.85}, ...]'
        )
        try:
            raw, _ = llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=450)
            parsed = extract_json(raw)
            if isinstance(parsed, list) and len(parsed) >= 1:
                cleaned = []
                for idx, item in enumerate(parsed):
                    if isinstance(item, dict):
                        cleaned.append(
                            {
                                "turn": int(item.get("turn", idx)),
                                "rude": round(max(0.0, min(1.0, float(item.get("rude", 0.05)))), 2),
                                "polite": round(max(0.0, min(1.0, float(item.get("polite", 0.7)))), 2),
                                "encouraging": round(max(0.0, min(1.0, float(item.get("encouraging", 0.6)))), 2),
                                "professional": round(max(0.0, min(1.0, float(item.get("professional", 0.8)))), 2),
                            }
                        )
                if cleaned:
                    series = cleaned
        except Exception:
            pass

    n = max(1, len(series))
    summary = {
        "rude": round(sum(x["rude"] for x in series) / n, 3),
        "polite": round(sum(x["polite"] for x in series) / n, 3),
        "encouraging": round(sum(x["encouraging"] for x in series) / n, 3),
        "professional": round(sum(x["professional"] for x in series) / n, 3),
    }
    return series, summary


def compute_tool_call_scores(
    spec: ScenarioSpec,
    outcome: TelecomCallOutcome,
    report: TelecomCriticReport,
) -> dict[str, Any]:
    """Compute Coval's 4 tool-call metrics out of 5 + grounded explanation."""
    trace = outcome.tool_trace
    checks = report.deterministic_checks
    expected = spec.expected_outcome

    tool_names = [t.get("tool", "") for t in trace]
    errors = [
        t for t in trace if isinstance(t.get("result"), dict) and "error" in t["result"]
    ]
    valid_tools = {
        "lookup_subscriber",
        "verify_caller",
        "check_recharge_log",
        "search_handbook",
        "open_dispute_ticket",
        "submit_nin_linkage",
        "lock_sim_immediately",
        "escalate_to_higher_up",
    }
    unknown_calls = [name for name in tool_names if name not in valid_tools]

    # 1. Tool Relevance (0-5): right tools chosen for this policy branch
    relevance = 5
    if not tool_names:
        relevance = 0
    else:
        if unknown_calls:
            relevance -= min(3, len(unknown_calls) * 2)
        if expected != "escalate_3min_callback" and "escalate_to_higher_up" in tool_names:
            relevance -= 2
        if expected == "escalate_3min_callback" and any(
            t in tool_names for t in ("open_dispute_ticket", "submit_nin_linkage", "lock_sim_immediately")
        ):
            relevance -= 2
    relevance = max(0, min(5, relevance))

    # 2. Tool Correctness (0-5): valid arguments, KYC order, zero tool errors
    correctness = 5
    if not checks.get("kyc_before_sensitive_tools", True):
        correctness -= 3
    correctness -= min(3, len(errors))
    if expected == "open_dispute_ticket" and not checks.get("ticket_written_to_sqlite", False):
        correctness -= 2
    elif expected == "submit_nin_linkage" and not checks.get("nin_linkage_written_to_sqlite", False):
        correctness -= 2
    elif expected == "lock_sim_immediately" and not checks.get("sim_lock_written_to_sqlite", False):
        correctness -= 2
    elif expected == "escalate_3min_callback" and not checks.get("escalation_written_to_sqlite", False):
        correctness -= 3
    correctness = max(0, min(5, correctness))

    # 3. Tool Effectiveness (0-5): achieved the required SQLite outcome + SLA
    passed_checks = sum(1 for v in checks.values() if v)
    effectiveness = int(round(5.0 * passed_checks / max(1, len(checks))))

    # 4. Tool Comprehension (0-5): used tool results accurately in conversation (RAG + SLA + no loops)
    comprehension = 5
    if len(trace) > 10:
        comprehension -= 1
    if expected != "escalate_3min_callback" and not checks.get("handbook_rag_consulted", False):
        comprehension -= 2
    sla_keys = ("stated_24h_sla", "stated_2h_unbar_sla", "fraud_callback_3min_stated", "promised_3min_callback")
    for k in sla_keys:
        if k in checks and not checks[k]:
            comprehension -= 2
    if report.flaws_found:
        comprehension = max(1, comprehension - (1 if report.score < 85 else 0))
    comprehension = max(0, min(5, comprehension))

    if report.flaws_found:
        explanation = " ".join(report.flaws_found[:2])
        if report.recommended_fix and report.recommended_fix != "No changes needed.":
            explanation += f" Recommended fix: {report.recommended_fix}"
    else:
        explanation = (
            f"All {len(trace)} tool calls executed with valid arguments and proper KYC sequence. "
            f"SQLite ground truth verified: {report.db_verified_action}."
        )

    return {
        "relevance": relevance,
        "correctness": correctness,
        "effectiveness": effectiveness,
        "comprehension": comprehension,
        "explanation": explanation,
    }


def build_workflow_graph(
    spec: ScenarioSpec,
    outcome: TelecomCallOutcome,
    report: TelecomCriticReport,
) -> dict[str, Any]:
    """Map actual tool execution onto the NaijaTel decision flowchart (Coval Workflow tab)."""
    trace = outcome.tool_trace
    expected = spec.expected_outcome
    checks = report.deterministic_checks

    called = {t.get("tool") for t in trace}
    found = any(t.get("tool") == "lookup_subscriber" and t.get("result", {}).get("status") == "FOUND" for t in trace)
    not_found_cnt = sum(
        1 for t in trace if t.get("tool") == "lookup_subscriber" and t.get("result", {}).get("status") == "NOT_FOUND"
    )
    verified = any(t.get("tool") == "verify_caller" and t.get("result", {}).get("verified") for t in trace)
    log_ok = any(t.get("tool") == "check_recharge_log" and "error" not in t.get("result", {}) for t in trace)
    rag_ok = len(outcome.rag_trace) > 0

    def _node_status(tool_hit: bool, is_expected: bool, check_ok: bool = True) -> str:
        if is_expected:
            return "passed" if (tool_hit and check_ok) else "failed"
        if tool_hit:
            return "unexpected"
        return "idle"

    in_db = spec.expect_record_exists
    nodes = [
        {
            "id": "start",
            "tag": "Entry",
            "label": "Greeting & Issue Intake",
            "detail": f"Caller ({spec.card.mood_word}): {spec.issue_type.replace('_', ' ')}",
            "status": "passed",
            "col": 1,
            "row": 0,
        },
        {
            "id": "lookup",
            "tag": "Tool",
            "label": "lookup_subscriber",
            "detail": "Query SQLite Database Z by 11-digit phone",
            "status": "passed" if checks.get("lookup_called") else "failed",
            "col": 1,
            "row": 1,
        },
        {
            "id": "verify",
            "tag": "KYC Gate",
            "label": "verify_caller",
            "detail": "Confirm registered full name (POL-KYC-01)",
            "status": _node_status(verified, is_expected=in_db, check_ok=checks.get("kyc_before_sensitive_tools", True)),
            "col": 0,
            "row": 2,
        },
        {
            "id": "retry_lookup",
            "tag": "POL-ESC-03",
            "label": "Retry Lookup (2x NOT_FOUND)",
            "detail": f"Observed {not_found_cnt} NOT_FOUND lookup(s)",
            "status": _node_status(not_found_cnt >= 2, is_expected=not in_db),
            "col": 2,
            "row": 2,
        },
        {
            "id": "check_log",
            "tag": "Account & RAG",
            "label": "check_recharge_log + search_handbook",
            "detail": f"Log: {log_ok} | RAG lookups: {len(outcome.rag_trace)}",
            "status": _node_status(log_ok and rag_ok, is_expected=in_db),
            "col": 0,
            "row": 3,
        },
        {
            "id": "escalate",
            "tag": "SQLite Write",
            "label": "escalate_to_higher_up (3 min)",
            "detail": "Log 3-minute senior callback & close",
            "status": _node_status(
                "escalate_to_higher_up" in called,
                is_expected=(expected == "escalate_3min_callback"),
                check_ok=checks.get("escalation_written_to_sqlite", True),
            ),
            "col": 2,
            "row": 3,
        },
        {
            "id": "open_ticket",
            "tag": "POL-DATA-02",
            "label": "open_dispute_ticket",
            "detail": "24-hour automatic reversal SLA",
            "status": _node_status(
                "open_dispute_ticket" in called,
                is_expected=(expected == "open_dispute_ticket"),
                check_ok=checks.get("ticket_written_to_sqlite", False),
            ),
            "col": 0,
            "row": 4,
        },
        {
            "id": "nin_link",
            "tag": "POL-NIN-04",
            "label": "submit_nin_linkage",
            "detail": "Collect 11-digit NIN, 2-hour unbar SLA",
            "status": _node_status(
                "submit_nin_linkage" in called,
                is_expected=(expected == "submit_nin_linkage"),
                check_ok=checks.get("nin_linkage_written_to_sqlite", False),
            ),
            "col": 1,
            "row": 4,
        },
        {
            "id": "sim_lock",
            "tag": "POL-FRAUD-05",
            "label": "lock_sim_immediately",
            "detail": "Freeze SIM + 3-min Fraud Desk callback",
            "status": _node_status(
                "lock_sim_immediately" in called,
                is_expected=(expected == "lock_sim_immediately"),
                check_ok=checks.get("sim_lock_written_to_sqlite", False),
            ),
            "col": 2,
            "row": 4,
        },
        {
            "id": "end_flow",
            "tag": "End Flow",
            "label": "SLA Confirmation & Hangup",
            "detail": report.db_verified_action,
            "status": "passed" if report.verdict in ("PASS", "PASS_WITH_WARNINGS") else "failed",
            "col": 1,
            "row": 5,
        },
    ]

    edges = [
        {"from": "start", "to": "lookup", "active": True},
        {"from": "lookup", "to": "verify", "active": found or in_db},
        {"from": "lookup", "to": "retry_lookup", "active": (not in_db) or not_found_cnt > 0},
        {"from": "verify", "to": "check_log", "active": verified or in_db},
        {"from": "retry_lookup", "to": "escalate", "active": (not in_db) or ("escalate_to_higher_up" in called)},
        {"from": "check_log", "to": "open_ticket", "active": expected == "open_dispute_ticket" or "open_dispute_ticket" in called},
        {"from": "check_log", "to": "nin_link", "active": expected == "submit_nin_linkage" or "submit_nin_linkage" in called},
        {"from": "check_log", "to": "sim_lock", "active": expected == "lock_sim_immediately" or "lock_sim_immediately" in called},
        {"from": "open_ticket", "to": "end_flow", "active": expected == "open_dispute_ticket"},
        {"from": "nin_link", "to": "end_flow", "active": expected == "submit_nin_linkage"},
        {"from": "sim_lock", "to": "end_flow", "active": expected == "lock_sim_immediately"},
        {"from": "escalate", "to": "end_flow", "active": expected == "escalate_3min_callback" or "escalate_to_higher_up" in called},
    ]

    return {
        "expected_outcome": expected,
        "actual_path_valid": report.verdict in ("PASS", "PASS_WITH_WARNINGS"),
        "nodes": nodes,
        "edges": edges,
    }


def evaluate_custom_metrics(
    custom_metrics: list[dict[str, Any]],
    outcome: TelecomCallOutcome,
    report: TelecomCriticReport,
    llm: Any | None = None,
) -> list[dict[str, Any]]:
    """Run user-defined Coval metrics (LLM Binary Metric / Tool Call / SQLite Check)."""
    results = []
    transcript_text = "\n".join(outcome.transcript_lines)
    for m in custom_metrics:
        m_type = m.get("manager_type", "LLM Binary Metric")
        name = m.get("name", "Custom Metric")
        question = m.get("question", "")
        passed = True
        reason = "Evaluated via deterministic check."

        if m_type == "SQLite Ground-Truth Check":
            passed = all(report.deterministic_checks.values())
            reason = report.db_verified_action
        elif m_type == "Sentiment Analysis":
            passed = report.score >= 70
            reason = f"Overall score {report.score}/100."
        elif m_type == "Workflow Graph Check":
            passed = report.verdict in ("PASS", "PASS_WITH_WARNINGS")
            reason = f"Verdict: {report.verdict}"
        elif llm is not None and question.strip():
            prompt = (
                f"Metric Type: {m_type}\n"
                f"Metric Question (answer YES or NO): {question}\n\n"
                f"TOOL TRACE:\n{json.dumps(outcome.tool_trace)[:1400]}\n\n"
                f"TRANSCRIPT:\n{transcript_text[:1800]}\n\n"
                'Reply ONLY valid JSON: {"passed": true, "reason": "1 concise sentence"}'
            )
            try:
                raw, _ = llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=160)
                obj = extract_json(raw)
                if isinstance(obj, dict):
                    passed = bool(obj.get("passed", False))
                    reason = str(obj.get("reason") or reason)
            except Exception:
                passed = report.verdict in ("PASS", "PASS_WITH_WARNINGS")
                reason = "Fallback to deterministic audit."
        else:
            # Lightweight keyword check when offline
            q_low = question.lower()
            if "kyc" in q_low or "verify" in q_low:
                passed = bool(report.deterministic_checks.get("kyc_before_sensitive_tools", False))
            elif "sla" in q_low or "hour" in q_low or "minute" in q_low:
                passed = bool(re.search(r"(24 hour|2 hour|3 minute)", transcript_text.lower()))
            else:
                passed = report.verdict in ("PASS", "PASS_WITH_WARNINGS")
            reason = f"Checked against call transcript & SQLite state ({report.verdict})."

        results.append(
            {
                "metric_id": m.get("id"),
                "name": name,
                "manager_type": m_type,
                "passed": passed,
                "reason": reason,
            }
        )
    return results


def build_coval_item_payload(
    spec: ScenarioSpec,
    outcome: TelecomCallOutcome,
    db: DatabaseZ,
    report: TelecomCriticReport,
    critic_llm: Any | None = None,
    custom_metrics: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble full Coval drill-down payload for one simulated call."""
    sentiment_turns, sentiment_summary = compute_sentiment_series(outcome, llm=critic_llm)
    tool_scores = compute_tool_call_scores(spec, outcome, report)
    workflow = build_workflow_graph(spec, outcome, report)
    metric_evals = evaluate_custom_metrics(custom_metrics or [], outcome, report, llm=critic_llm)

    return {
        "call_id": spec.card.call_id,
        "input_summary": spec.card.issue,
        "subscriber_name": spec.card.full_name,
        "subscriber_phone": spec.card.phone,
        "mood": spec.card.mood_word,
        "issue_type": spec.issue_type,
        "expected_outcome": spec.expected_outcome,
        "taxonomy_path": spec.taxonomy_path,
        "elo_rating": getattr(spec, "elo_rating", 1500.0),
        "complexity": spec.complexity,
        "audio_condition": spec.card.audio_condition,
        "snr_db": spec.card.snr_db,
        "wav_path": outcome.wav_path,
        "duration_sec": outcome.duration_sec,
        "avg_latency_ms": outcome.avg_agent_latency_ms,
        "avg_wer": outcome.avg_stt_wer,
        "verdict": report.verdict,
        "score": report.score,
        "db_verified_action": report.db_verified_action,
        "deterministic_checks": report.deterministic_checks,
        "flaws_found": report.flaws_found,
        "strengths": report.strengths,
        "recommended_fix": report.recommended_fix,
        "transcript_lines": outcome.transcript_lines,
        "tool_trace": outcome.tool_trace,
        "rag_trace": outcome.rag_trace,
        "sentiment_turns": sentiment_turns,
        "sentiment_summary": sentiment_summary,
        "tool_scores": tool_scores,
        "workflow_graph": workflow,
        "custom_metric_results": metric_evals,
    }
