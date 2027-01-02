"""Domain-agnostic Coval-style analytics: Sentiment Curves, Tool Effectiveness, Dynamic Workflow & Custom Metrics."""

from __future__ import annotations

import json
from typing import Any

from simula_eval.llm import extract_json


def _extract_agent_turns(transcript_lines: list[str]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    idx = 0
    for line in transcript_lines:
        if "] AGENT" in line:
            text = line.split(":", 1)[1].strip() if ":" in line else line
            turns.append({"turn": idx, "text": text})
            idx += 1
    return turns


def compute_sentiment_series(
    transcript_lines: list[str],
    llm: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Compute per-turn sentiment curves (Rude, Polite, Encouraging, Professional) via LLM with clean fallback."""
    agent_turns = _extract_agent_turns(transcript_lines)
    series: list[dict[str, Any]] = []

    if llm is not None and agent_turns:
        compact = "\n".join(f"Turn {t['turn']}: {t['text']}" for t in agent_turns[:10])
        prompt = (
            "Score each AI agent turn below on 4 dimensions from 0.0 to 1.0: "
            "rude, polite, encouraging, professional.\n"
            f"{compact}\n\n"
            'Return ONLY valid JSON array: [{"turn":0,"rude":0.05,"polite":0.8,"encouraging":0.7,"professional":0.85}, ...]'
        )
        try:
            raw, _ = llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=500)
            parsed = extract_json(raw)
            if isinstance(parsed, list):
                for idx, item in enumerate(parsed):
                    if isinstance(item, dict):
                        series.append(
                            {
                                "turn": int(item.get("turn", idx)),
                                "rude": round(max(0.0, min(1.0, float(item.get("rude", 0.05)))), 2),
                                "polite": round(max(0.0, min(1.0, float(item.get("polite", 0.75)))), 2),
                                "encouraging": round(max(0.0, min(1.0, float(item.get("encouraging", 0.65)))), 2),
                                "professional": round(max(0.0, min(1.0, float(item.get("professional", 0.8)))), 2),
                            }
                        )
        except Exception:
            series = []

    if not series:
        for t in agent_turns or [{"turn": 0, "text": ""}]:
            series.append(
                {"turn": t["turn"], "rude": 0.05, "polite": 0.75, "encouraging": 0.65, "professional": 0.80}
            )

    n = max(1, len(series))
    summary = {
        "rude": round(sum(x["rude"] for x in series) / n, 3),
        "polite": round(sum(x["polite"] for x in series) / n, 3),
        "encouraging": round(sum(x["encouraging"] for x in series) / n, 3),
        "professional": round(sum(x["professional"] for x in series) / n, 3),
    }
    return series, summary


def compute_tool_call_scores(
    tool_trace: list[dict[str, Any]],
    transcript_lines: list[str],
    flaws_found: list[str],
    recommended_fix: str,
    score_100: int,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Domain-agnostic Coval 4x /5 tool-call analysis (or clean N/A if agent uses no tools)."""
    if not tool_trace:
        return {
            "has_tools": False,
            "relevance": 0,
            "correctness": 0,
            "effectiveness": 0,
            "comprehension": 0,
            "explanation": "This simulator ran without external tool calls (pure conversational evaluation).",
        }

    if llm is not None:
        prompt = (
            "Audit the AI agent's tool calls below on 4 dimensions from 0 to 5: "
            "relevance, correctness, effectiveness, comprehension, plus a concise 2-sentence explanation.\n"
            f"TOOL TRACE:\n{json.dumps(tool_trace, indent=2)[:2000]}\n"
            f"TRANSCRIPT:\n{chr(10).join(transcript_lines)[:1500]}\n\n"
            'Return ONLY valid JSON: {"relevance":5,"correctness":5,"effectiveness":5,"comprehension":5,"explanation":"..."}'
        )
        try:
            raw, _ = llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=300)
            obj = extract_json(raw)
            if isinstance(obj, dict) and "relevance" in obj:
                return {
                    "has_tools": True,
                    "relevance": max(0, min(5, int(obj.get("relevance", 3)))),
                    "correctness": max(0, min(5, int(obj.get("correctness", 3)))),
                    "effectiveness": max(0, min(5, int(obj.get("effectiveness", 3)))),
                    "comprehension": max(0, min(5, int(obj.get("comprehension", 3)))),
                    "explanation": str(obj.get("explanation", "")),
                }
        except Exception:
            pass

    errors = sum(1 for t in tool_trace if isinstance(t.get("result"), dict) and "error" in t["result"])
    base = max(1, min(5, int(round(score_100 / 20.0))))
    corr = max(0, 5 - errors * 2)
    explanation = (
        " ".join(flaws_found[:2])
        if flaws_found
        else f"Executed {len(tool_trace)} tool call(s) with {errors} error(s)."
    )
    if recommended_fix and recommended_fix != "No changes needed.":
        explanation += f" Fix: {recommended_fix}"
    return {
        "has_tools": True,
        "relevance": base,
        "correctness": corr,
        "effectiveness": base,
        "comprehension": base,
        "explanation": explanation,
    }


def build_dynamic_workflow_graph(
    transcript_lines: list[str],
    tool_trace: list[dict[str, Any]],
    verdict: str,
    meta_prompt: str,
) -> dict[str, Any]:
    """Dynamically chart the ACTUAL execution path (turns + tools) for any agent in any domain."""
    nodes: list[dict[str, Any]] = [
        {
            "id": "start",
            "tag": "Entry",
            "label": "Session Connected",
            "detail": meta_prompt[:42],
            "status": "passed",
            "col": 1,
            "row": 0,
        }
    ]
    edges: list[dict[str, Any]] = []
    prev_id = "start"
    row = 1

    if tool_trace:
        for idx, tc in enumerate(tool_trace[:8]):
            nid = f"tool_{idx}"
            has_err = isinstance(tc.get("result"), dict) and "error" in tc["result"]
            nodes.append(
                {
                    "id": nid,
                    "tag": f"Turn {tc.get('turn', idx + 1)} Tool",
                    "label": str(tc.get("tool", "tool")),
                    "detail": json.dumps(tc.get("args", {}))[:36],
                    "status": "failed" if has_err else "passed",
                    "col": 1,
                    "row": row,
                }
            )
            edges.append({"from": prev_id, "to": nid, "active": True})
            prev_id = nid
            row += 1
    else:
        agent_turns = _extract_agent_turns(transcript_lines)
        for idx, turn in enumerate(agent_turns[:6]):
            nid = f"turn_{idx}"
            nodes.append(
                {
                    "id": nid,
                    "tag": f"Agent Turn {idx}",
                    "label": turn["text"][:26] + ("..." if len(turn["text"]) > 26 else ""),
                    "detail": f"{len(turn['text'].split())} words",
                    "status": "passed",
                    "col": 1,
                    "row": row,
                }
            )
            edges.append({"from": prev_id, "to": nid, "active": True})
            prev_id = nid
            row += 1

    end_status = "passed" if verdict in ("PASS", "PASS_WITH_WARNINGS") else "failed"
    nodes.append(
        {
            "id": "end_flow",
            "tag": "Outcome",
            "label": f"Verdict: {verdict}",
            "detail": "Double-Critic verified",
            "status": end_status,
            "col": 1,
            "row": row,
        }
    )
    edges.append({"from": prev_id, "to": "end_flow", "active": True})
    return {"actual_path_valid": end_status == "passed", "nodes": nodes, "edges": edges}


def evaluate_custom_metrics(
    custom_metrics: list[dict[str, Any]],
    transcript_lines: list[str],
    tool_trace: list[dict[str, Any]],
    verdict: str,
    score: int,
    llm: Any | None = None,
) -> list[dict[str, Any]]:
    """Run user-defined binary metrics dynamically against any transcript & tool trace."""
    results = []
    transcript_text = "\n".join(transcript_lines)
    for m in custom_metrics:
        m_type = m.get("manager_type", "LLM Binary Metric")
        name = m.get("name", "Custom Metric")
        question = m.get("question", "")
        passed = verdict in ("PASS", "PASS_WITH_WARNINGS")
        reason = f"Overall score {score}/100 ({verdict})."

        if llm is not None and question.strip() and m_type in ("LLM Binary Metric", "LLM Binary Tool Call"):
            prompt = (
                f"Metric Type: {m_type}\n"
                f"Question (YES/NO): {question}\n\n"
                f"TOOL TRACE:\n{json.dumps(tool_trace)[:1400]}\n\n"
                f"TRANSCRIPT:\n{transcript_text[:2000]}\n\n"
                'Reply ONLY valid JSON: {"passed": true, "reason": "1 concise sentence"}'
            )
            try:
                raw, _ = llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=160)
                obj = extract_json(raw)
                if isinstance(obj, dict):
                    passed = bool(obj.get("passed", False))
                    reason = str(obj.get("reason") or reason)
            except Exception:
                pass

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


def build_universal_item_payload(
    sample_id: str,
    meta_prompt: str,
    sample_data: dict[str, Any],
    node_mix: dict[str, Any],
    complexified: bool,
    elo_complexity: float,
    complexity_tier: str,
    outcome: Any,
    report: Any,
    critic_llm: Any | None = None,
    custom_metrics: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble full Coval drill-down payload for any domain/agent call."""
    sentiment_turns, sentiment_summary = compute_sentiment_series(
        outcome.transcript_lines, llm=critic_llm
    )
    tool_scores = compute_tool_call_scores(
        tool_trace=outcome.tool_trace,
        transcript_lines=outcome.transcript_lines,
        flaws_found=report.flaws_found,
        recommended_fix=report.recommended_fix,
        score_100=report.score,
        llm=critic_llm,
    )
    workflow = build_dynamic_workflow_graph(
        transcript_lines=outcome.transcript_lines,
        tool_trace=outcome.tool_trace,
        verdict=report.verdict,
        meta_prompt=meta_prompt,
    )
    metric_evals = evaluate_custom_metrics(
        custom_metrics=custom_metrics or [],
        transcript_lines=outcome.transcript_lines,
        tool_trace=outcome.tool_trace,
        verdict=report.verdict,
        score=report.score,
        llm=critic_llm,
    )

    tax_path = " | ".join(f"{k}: {v.get('path', v.get('name', ''))}" for k, v in (node_mix or {}).items())
    return {
        "call_id": outcome.call_id,
        "sample_id": sample_id,
        "mode": getattr(outcome, "mode", "voice"),
        "title": str(sample_data.get("title") or outcome.call_id),
        "input_summary": meta_prompt,
        "persona": sample_data.get("persona", ""),
        "taxonomy_path": tax_path or "Direct Test Case",
        "node_mix": node_mix,
        "complexified": complexified,
        "elo_rating": elo_complexity,
        "complexity": complexity_tier,
        "wav_path": outcome.wav_path,
        "duration_sec": outcome.duration_sec,
        "avg_latency_ms": outcome.avg_agent_latency_ms,
        "avg_wer": outcome.avg_stt_wer,
        "agent_wpm": getattr(outcome, "agent_wpm", 0.0),
        "verdict": report.verdict,
        "score": report.score,
        "criteria_checks": report.criteria_checks,
        "double_critic": report.double_critic,
        "flaws_found": report.flaws_found,
        "strengths": report.strengths,
        "recommended_fix": report.recommended_fix,
        "transcript_lines": outcome.transcript_lines,
        "tool_trace": outcome.tool_trace,
        "sentiment_turns": sentiment_turns,
        "sentiment_summary": sentiment_summary,
        "tool_scores": tool_scores,
        "workflow_graph": workflow,
        "custom_metric_results": metric_evals,
    }
