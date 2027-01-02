"""Self-contained HTML Evaluation Report generator with Elo, Coverage Matrix, Embedded Audio & SQLite Audit."""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simula_eval.runner.telecom_call_loop import TelecomCallOutcome
from simula_eval.telecom_critics import ScenarioSpec, TelecomCriticReport
from simula_eval.telecom_env import DatabaseZ


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _embed_wav_data_uri(wav_path: str | Path) -> str:
    p = Path(wav_path)
    if not p.exists():
        return ""
    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _verdict_badge(verdict: str) -> str:
    v = verdict.upper()
    if v == "PASS":
        cls = "badge-pass"
    elif v == "PASS_WITH_WARNINGS":
        cls = "badge-warn"
    else:
        cls = "badge-fail"
    return f'<span class="badge {cls}">{_esc(v)}</span>'


def generate_telecom_html_report(
    results: list[tuple[ScenarioSpec, TelecomCallOutcome, TelecomCriticReport]],
    db: DatabaseZ,
    output_path: str | Path = "outputs/telecom_eval_report.html",
    title: str = "NaijaTel Simula Voice-AI Evaluation Report",
    target_model: str = "qwen2.5:7b",
    caller_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b",
    taxonomy_tree: dict[str, list[str]] | None = None,
    coverage_summary: dict[str, Any] | None = None,
) -> str:
    """Build a standalone, offline-viewable HTML evaluation report with embedded WAV players."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    total_calls = len(results)
    passed_calls = sum(1 for _, _, r in results if r.verdict in ("PASS", "PASS_WITH_WARNINGS"))
    strict_pass = sum(1 for _, _, r in results if r.verdict == "PASS")
    avg_score = round(sum(r.score for _, _, r in results) / max(1, total_calls), 1)
    avg_latency = round(
        sum(o.avg_agent_latency_ms for _, o, _ in results) / max(1, total_calls), 0
    )
    avg_wer = round(sum(o.avg_stt_wer for _, o, _ in results) / max(1, total_calls), 2)
    tickets = db.get_tickets()
    escalations = db.get_escalations()
    actions = db.get_service_actions() if hasattr(db, "get_service_actions") else []
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cov_kpi = f"{coverage_summary['overall_coverage_pct']}%" if coverage_summary else "N/A"

    # Summary table rows
    scorecard_rows = []
    for spec, outcome, rep in results:
        elo_val = getattr(spec, "elo_rating", 1500.0)
        scorecard_rows.append(
            f"""
            <tr>
              <td><a href="#{_esc(spec.card.call_id)}"><code>{_esc(spec.card.call_id)}</code></a></td>
              <td>{_esc(spec.card.full_name)}</td>
              <td><span class="pill">{_esc(spec.card.mood_word)}</span></td>
              <td><code>{_esc(spec.expected_outcome)}</code></td>
              <td><strong>{elo_val:.0f}</strong> <span class="muted">({_esc(spec.complexity)})</span></td>
              <td>{_verdict_badge(rep.verdict)}</td>
              <td><strong>{rep.score}/100</strong></td>
              <td>{outcome.avg_agent_latency_ms:.0f} ms</td>
              <td>{outcome.avg_stt_wer:.2f}</td>
              <td><code>{_esc(rep.db_verified_action)}</code></td>
            </tr>
            """
        )

    # Optional Simula Taxonomy & Coverage Matrix section
    simula_section_html = ""
    if coverage_summary:
        factor_rows = "".join(
            f"<tr><td><strong>{_esc(factor)}</strong></td>"
            f"<td>{info['covered']}/{info['total']} ({info['pct']}%)</td>"
            f"<td>{_esc(', '.join(info['missed']) if info['missed'] else 'None — 100% covered')}</td></tr>"
            for factor, info in coverage_summary.get("factor_coverage", {}).items()
        )
        branch_rows = "".join(
            f"<tr><td>{_esc(b['label'])} (<code>{_esc(b['issue_type'])}</code>)</td>"
            f"<td>{b['tested']}</td><td><strong>{b['pass_rate_pct']}%</strong></td>"
            f"<td>{b['avg_score']}/100</td><td>{b['avg_elo']:.0f}</td></tr>"
            for b in coverage_summary.get("branch_breakdown", [])
        )
        tree_block = (
            f"<details class='mt-sm'><summary>Generated Simula Factor Taxonomy Tree</summary>"
            f"<pre>{_esc(json.dumps(taxonomy_tree, indent=2))}</pre></details>"
            if taxonomy_tree
            else ""
        )
        simula_section_html = f"""
        <h2>Simula Taxonomic Coverage &amp; Elo Breakdown</h2>
        <div class="grid-2">
          <div>
            <h3>Pass Rate by Issue Branch</h3>
            <table>
              <thead><tr><th>Issue Branch</th><th>Calls</th><th>Pass Rate</th><th>Avg Score</th><th>Avg Elo</th></tr></thead>
              <tbody>{branch_rows}</tbody>
            </table>
          </div>
          <div>
            <h3>Factor Coverage &amp; Blind Spots</h3>
            <table>
              <thead><tr><th>Factor</th><th>Coverage</th><th>Untested Blind Spots</th></tr></thead>
              <tbody>{factor_rows}</tbody>
            </table>
          </div>
        </div>
        {tree_block}
        """

    # Detailed call cards
    call_cards = []
    for spec, outcome, rep in results:
        elo_val = getattr(spec, "elo_rating", 1500.0)
        audio_uri = _embed_wav_data_uri(outcome.wav_path)
        audio_html = (
            f'<audio controls preload="none" src="{audio_uri}"></audio>'
            if audio_uri
            else '<p class="muted">Audio file not found on disk.</p>'
        )

        check_pills = "".join(
            f'<span class="check-pill {"ok" if passed else "bad"}">'
            f'{"&#10003;" if passed else "&#10007;"} {_esc(name)}</span>'
            for name, passed in rep.deterministic_checks.items()
        )

        flaws_html = (
            "<ul>" + "".join(f"<li>{_esc(f)}</li>" for f in rep.flaws_found) + "</ul>"
            if rep.flaws_found
            else '<p class="ok-text">No behavioral flaws flagged by Telecom Critic.</p>'
        )
        strengths_html = (
            "<ul>" + "".join(f"<li>{_esc(s)}</li>" for s in rep.strengths) + "</ul>"
            if rep.strengths
            else '<p class="muted">None recorded.</p>'
        )
        pre_call_html = "; ".join(_esc(n) for n in spec.pre_call_notes)
        transcript_html = _esc("\n".join(outcome.transcript_lines))
        tool_trace_html = _esc(json.dumps(outcome.tool_trace, indent=2))
        rag_trace_html = _esc(json.dumps(outcome.rag_trace, indent=2))

        call_cards.append(
            f"""
            <section class="card" id="{_esc(spec.card.call_id)}">
              <div class="card-header">
                <div>
                  <h3><code>{_esc(spec.card.call_id)}</code> &mdash; {_esc(spec.card.full_name)} ({_esc(spec.card.phone)})</h3>
                  <div class="meta">
                    Taxonomy: <code>{_esc(spec.taxonomy_path)}</code> &bull;
                    Elo: <strong>{elo_val:.0f} ({_esc(spec.complexity.upper())})</strong> &bull;
                    Audio: {_esc(spec.card.audio_condition)} ({spec.card.snr_db:.0f} dB SNR, {outcome.duration_sec}s)
                  </div>
                </div>
                <div class="score-box">
                  {_verdict_badge(rep.verdict)}
                  <div class="big-score">{rep.score}<span>/100</span></div>
                </div>
              </div>

              <div class="audio-bar">
                <div class="label">Recorded Phone Call Audio (Matched Telephony Channel + Ambient Noise)</div>
                {audio_html}
              </div>

              <div class="grid-2">
                <div class="subpanel">
                  <h4>Deterministic SQLite &amp; Policy Checks</h4>
                  <div class="checks-wrap">{check_pills}</div>
                  <p class="mt-sm"><strong>SQLite Ground-Truth Action:</strong> <code>{_esc(rep.db_verified_action)}</code></p>
                  <p><strong>Pre-Call Subscriber Critic:</strong> {pre_call_html}</p>
                </div>
                <div class="subpanel">
                  <h4>Post-Call Telecom Critic Review</h4>
                  <p><strong>Flaws Found:</strong></p>
                  {flaws_html}
                  <p class="mt-sm"><strong>Strengths:</strong></p>
                  {strengths_html}
                  <p class="mt-sm"><strong>Recommended Fix:</strong> {_esc(rep.recommended_fix)}</p>
                </div>
              </div>

              <details open class="mt-md">
                <summary>Call Transcript &amp; STT Hearing (WER {outcome.avg_stt_wer:.2f} | Avg Latency {outcome.avg_agent_latency_ms:.0f} ms)</summary>
                <pre>{transcript_html}</pre>
              </details>

              <details class="mt-sm">
                <summary>Tool Call Trace ({len(outcome.tool_trace)} calls) &amp; Handbook RAG Trace ({len(outcome.rag_trace)} lookups)</summary>
                <pre>{tool_trace_html}</pre>
                <pre>{rag_trace_html}</pre>
              </details>
            </section>
            """
        )

    # SQLite tables HTML
    ticket_rows = (
        "".join(
            f"<tr><td><code>{_esc(t['ticket_id'])}</code></td><td><code>{_esc(t['call_id'])}</code></td>"
            f"<td>{_esc(t['phone'])}</td><td>&#8358;{_esc(t['amount_ngn'])}</td>"
            f"<td><code>{_esc(t['ref_id'])}</code></td><td>{_esc(t['reversal_sla'])}</td>"
            f"<td>{_esc(t['created_at'])}</td></tr>"
            for t in tickets
        )
        or '<tr><td colspan="7" class="muted">No dispute tickets recorded in SQLite.</td></tr>'
    )
    action_rows = (
        "".join(
            f"<tr><td><code>{_esc(a['action_id'])}</code></td><td><code>{_esc(a['call_id'])}</code></td>"
            f"<td><span class='pill'>{_esc(a['action_type'])}</span></td><td>{_esc(a['phone'])}</td>"
            f"<td><code>{_esc(json.dumps(a['details']))}</code></td><td>{_esc(a['created_at'])}</td></tr>"
            for a in actions
        )
        or '<tr><td colspan="6" class="muted">No NIN/SIM service actions recorded in SQLite.</td></tr>'
    )
    escalation_rows = (
        "".join(
            f"<tr><td>{e['id']}</td><td><code>{_esc(e['call_id'])}</code></td>"
            f"<td>{_esc(e['phone'])}</td><td>{_esc(e['reason'])}</td>"
            f"<td>{e['callback_mins']} mins</td><td>{_esc(e['created_at'])}</td></tr>"
            for e in escalations
        )
        or '<tr><td colspan="6" class="muted">No escalations recorded in SQLite.</td></tr>'
    )

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{_esc(title)}</title>
<style>
  :root {{
    --bg: #0b1120; --surface: #111827; --surface-2: #1e293b; --border: #263248;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --pass: #10b981; --warn: #f59e0b; --fail: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .container {{ max-width: 1220px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 1.75rem; color: #f8fafc; }}
  h2 {{ margin: 28px 0 12px; font-size: 1.25rem; color: #f8fafc; }}
  h3 {{ margin: 0 0 8px; font-size: 1.02rem; }}
  h4 {{ margin: 0 0 8px; font-size: 0.95rem; color: var(--accent); }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .k-label {{ font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .k-val {{ font-size: 1.4rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 0.86rem; }}
  th, td {{ padding: 9px 11px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ background: var(--surface-2); color: #cbd5e1; font-weight: 600; }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.84em; background: rgba(148,163,184,0.12); padding: 2px 5px; border-radius: 4px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 20px; }}
  .card-header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; border-bottom: 1px solid var(--border); padding-bottom: 12px; }}
  .meta {{ font-size: 0.84rem; color: var(--muted); }}
  .score-box {{ text-align: right; }}
  .big-score {{ font-size: 1.6rem; font-weight: 800; margin-top: 4px; }}
  .big-score span {{ font-size: 0.9rem; color: var(--muted); font-weight: 500; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.03em; }}
  .badge-pass {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }}
  .badge-warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }}
  .badge-fail {{ background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }}
  .pill {{ background: var(--surface-2); padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; }}
  .audio-bar {{ background: var(--surface-2); padding: 12px 14px; border-radius: 8px; margin: 14px 0; }}
  .audio-bar .label {{ font-size: 0.78rem; color: var(--muted); margin-bottom: 6px; }}
  audio {{ width: 100%; height: 38px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
  .subpanel {{ background: rgba(30,41,59,0.45); border: 1px solid var(--border); border-radius: 8px; padding: 14px; font-size: 0.88rem; }}
  .checks-wrap {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .check-pill {{ font-size: 0.78rem; padding: 3px 8px; border-radius: 6px; font-family: ui-monospace, monospace; }}
  .check-pill.ok {{ background: rgba(16,185,129,0.14); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.35); }}
  .check-pill.bad {{ background: rgba(239,68,68,0.16); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }}
  details {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; }}
  summary {{ cursor: pointer; font-weight: 600; font-size: 0.88rem; color: #cbd5e1; }}
  pre {{ white-space: pre-wrap; word-break: break-word; font-size: 0.82rem; color: #e2e8f0; margin: 10px 0 0; overflow-x: auto; }}
  ul {{ margin: 4px 0 0 18px; padding: 0; }}
  li {{ margin-bottom: 4px; }}
  .muted {{ color: var(--muted); }}
  .ok-text {{ color: #6ee7b7; }}
  .mt-sm {{ margin-top: 10px; }}
  .mt-md {{ margin-top: 14px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>{_esc(title)}</h1>
      <div class="subtitle">
        Target Agent: <code>{_esc(target_model)}</code> &bull;
        Caller &amp; Critic LLM: <code>{_esc(caller_model)}</code> &bull;
        SQLite Database Z: <code>{len(db):,}</code> subscriber lines
      </div>
    </div>
    <div class="subtitle">Generated {_esc(generated_at)}</div>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="k-label">Calls Audited</div><div class="k-val">{total_calls}</div></div>
    <div class="kpi"><div class="k-label">Pass / Clean</div><div class="k-val">{passed_calls}/{total_calls} <span style="font-size:0.82rem;color:var(--muted)">({strict_pass} clean)</span></div></div>
    <div class="kpi"><div class="k-label">Average Score</div><div class="k-val">{avg_score}/100</div></div>
    <div class="kpi"><div class="k-label">Taxonomy Coverage</div><div class="k-val">{_esc(cov_kpi)}</div></div>
    <div class="kpi"><div class="k-label">Avg Agent Latency</div><div class="k-val">{avg_latency:.0f} ms</div></div>
    <div class="kpi"><div class="k-label">SQLite Writes</div><div class="k-val">{len(tickets)} TKT / {len(actions)} ACT / {len(escalations)} ESC</div></div>
  </div>

  <h2>Simula Evaluation Scorecard</h2>
  <table>
    <thead>
      <tr>
        <th>Call ID</th><th>Subscriber</th><th>Mood</th><th>Expected Path</th><th>Elo</th>
        <th>Verdict</th><th>Score</th><th>Latency</th><th>WER</th><th>SQLite Ground Truth</th>
      </tr>
    </thead>
    <tbody>
      {"".join(scorecard_rows)}
    </tbody>
  </table>

  {simula_section_html}

  <h2>Call-by-Call Audit &amp; Embedded Audio</h2>
  {"".join(call_cards)}

  <h2>Database Z Ground-Truth Tables (SQLite)</h2>
  <h3>Dispute Tickets ({len(tickets)})</h3>
  <table>
    <thead><tr><th>Ticket ID</th><th>Call ID</th><th>Phone</th><th>Amount</th><th>Ref ID</th><th>SLA</th><th>Created At</th></tr></thead>
    <tbody>{ticket_rows}</tbody>
  </table>

  <h3 class="mt-md">NIN Linkage &amp; SIM Fraud Actions ({len(actions)})</h3>
  <table>
    <thead><tr><th>Action ID</th><th>Call ID</th><th>Type</th><th>Phone</th><th>Details</th><th>Created At</th></tr></thead>
    <tbody>{action_rows}</tbody>
  </table>

  <h3 class="mt-md">Higher-Up &amp; Fraud Escalations ({len(escalations)})</h3>
  <table>
    <thead><tr><th>ID</th><th>Call ID</th><th>Phone</th><th>Reason</th><th>Callback</th><th>Created At</th></tr></thead>
    <tbody>{escalation_rows}</tbody>
  </table>
</div>
</body>
</html>
"""
    out_file.write_text(page_html, encoding="utf-8")
    return str(out_file)
