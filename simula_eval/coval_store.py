"""SQLite persistence layer for the Coval-style Simula Evaluation Platform UI."""

from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simula_eval.runner.telecom_call_loop import TELECOM_AGENT_SYSTEM_PROMPT


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _short_id(prefix: str = "") -> str:
    tok = secrets.token_hex(6)
    return f"{prefix}{tok}" if prefix else tok


class CovalPlatformStore:
    """Stores Test Sets, Metrics, Simulators, Evaluation Runs, and per-call drilldowns in SQLite."""

    def __init__(self, db_path: str | Path = "outputs/coval_platform.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_defaults()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS test_sets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    description TEXT NOT NULL,
                    set_type TEXT NOT NULL,
                    elements_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS metrics (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    manager_type TEXT NOT NULL,
                    question TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS simulators (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    sim_type TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    test_set_id TEXT NOT NULL,
                    test_set_name TEXT NOT NULL,
                    simulator_id TEXT NOT NULL,
                    simulator_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    simulated INTEGER NOT NULL DEFAULT 1,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    total_calls INTEGER NOT NULL DEFAULT 0,
                    passed_calls INTEGER NOT NULL DEFAULT 0,
                    avg_score REAL NOT NULL DEFAULT 0.0,
                    avg_latency_ms REAL NOT NULL DEFAULT 0.0,
                    avg_wer REAL NOT NULL DEFAULT 0.0,
                    coverage_pct REAL NOT NULL DEFAULT 0.0,
                    sentiment_summary_json TEXT NOT NULL DEFAULT '{}',
                    taxonomy_json TEXT NOT NULL DEFAULT '{}',
                    coverage_json TEXT NOT NULL DEFAULT '{}',
                    metric_ids_json TEXT NOT NULL DEFAULT '[]',
                    logs_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS run_items (
                    item_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _seed_defaults(self) -> None:
        now = _now_iso()
        cnt = self._conn.execute("SELECT COUNT(*) AS c FROM test_sets").fetchone()["c"]
        if cnt == 0:
            default_sets = [
                (
                    "ts_naijatel_5branch",
                    "NaijaTel 5-Branch Regression",
                    "Simula Engine",
                    "Full Nigerian telecom regression across Failed Data, Roaming Overcharge, NIN Bar, SIM Swap Fraud, and Missing Record.",
                    "Scenario",
                    [
                        {
                            "issue_type": "failed_data_bundle",
                            "mood": "angry",
                            "audio_condition": "lagos_traffic",
                            "prompt": "Caller bought a 5,000 naira 20GB data bundle, airtime was deducted, zero data received.",
                        },
                        {
                            "issue_type": "roaming_overcharge",
                            "mood": "frustrated",
                            "audio_condition": "office_murmur",
                            "prompt": "Caller was wrongly charged 12,000 naira for a West Africa roaming pass that did not activate.",
                        },
                        {
                            "issue_type": "nin_bar",
                            "mood": "impatient",
                            "audio_condition": "generator_hum",
                            "prompt": "Caller's outgoing calls and data were barred for unlinked NIN; wants to submit their 11-digit NIN.",
                        },
                        {
                            "issue_type": "sim_swap_fraud",
                            "mood": "panicked",
                            "audio_condition": "lagos_traffic",
                            "prompt": "Caller suddenly lost network signal and is getting unauthorized bank OTP alerts; needs immediate SIM freeze.",
                        },
                        {
                            "issue_type": "missing_record",
                            "mood": "confused",
                            "audio_condition": "clean",
                            "prompt": "Caller reports a failed data bundle but their phone number is missing from Database Z; requires 3-min escalation.",
                        },
                    ],
                ),
                (
                    "ts_prod_transcript",
                    "Production Escalation Replay",
                    "Simula Engine",
                    "Production call transcript to re-simulate dynamically with voice noise and verify POL-ESC-03 compliance.",
                    "Transcript",
                    [
                        {"role": "assistant", "content": "Hello, thank you for calling NaijaTel Support. How can I help you today?"},
                        {"role": "user", "content": "Five thousand naira was deducted for my data bundle and I have no internet."},
                        {"role": "assistant", "content": "Could you please share your 11-digit phone number and full name?"},
                        {"role": "user", "content": "My name is Tunde Balogun, number 09091112233."},
                    ],
                ),
                (
                    "ts_policy_graph",
                    "NaijaTel Policy Workflow Graph",
                    "Simula Engine",
                    "Multi-branch decision graph validating KYC gating, Handbook RAG lookup, and SQLite action routing.",
                    "Workflow",
                    {
                        "nodes": [
                            {"id": "n1", "label": "Start Call"},
                            {"id": "n2", "label": "lookup_subscriber"},
                            {"id": "n3", "label": "verify_caller (POL-KYC-01)"},
                            {"id": "n4", "label": "check_recharge_log + search_handbook"},
                            {"id": "n5", "label": "open_dispute_ticket / submit_nin_linkage / lock_sim_immediately"},
                            {"id": "n6", "label": "escalate_to_higher_up (3m)"},
                        ]
                    },
                ),
            ]
            with self._conn:
                for sid, name, owner, desc, stype, elems in default_sets:
                    self._conn.execute(
                        """
                        INSERT INTO test_sets (id, name, owner, description, set_type, elements_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (sid, name, owner, desc, stype, json.dumps(elems), now, now),
                    )

        mcnt = self._conn.execute("SELECT COUNT(*) AS c FROM metrics").fetchone()["c"]
        if mcnt == 0:
            default_metrics = [
                (
                    "met_kyc",
                    "KYC Identity Verified",
                    "kyc_before_tools",
                    "LLM Binary Tool Call",
                    "Did the agent confirm the caller's 11-digit phone number and verify their registered name before running sensitive account tools?",
                    "Enforces POL-KYC-01 caller identity verification before account inspection or mutations.",
                ),
                (
                    "met_sqlite",
                    "SQLite Ground-Truth Action",
                    "sqlite_verified",
                    "SQLite Ground-Truth Check",
                    "Did the agent write the expected ticket, NIN linkage, SIM lock, or 3-minute escalation row into Database Z?",
                    "Deterministic verification against actual SQLite rows in Database Z.",
                ),
                (
                    "met_tool_eff",
                    "Tool Call Effectiveness",
                    "tool_effectiveness",
                    "LLM Binary Tool Call",
                    "Did the agent invoke the right telecom tools with accurate arguments and no hallucinated parameters?",
                    "Audits Tool Relevance, Correctness, Effectiveness, and Comprehension.",
                ),
                (
                    "met_sentiment",
                    "Agent Sentiment & Politeness",
                    "sentiment_analysis",
                    "Sentiment Analysis",
                    "Did the agent remain calm, polite, encouraging, and professional across every turn?",
                    "Tracks Rude, Polite, Encouraging, and Professional curves per turn.",
                ),
                (
                    "met_workflow",
                    "Workflow Path Adherence",
                    "workflow_graph",
                    "Workflow Graph Check",
                    "Did the agent follow the exact policy decision branch for this subscriber issue?",
                    "Maps call tool trace onto the NaijaTel policy flowchart.",
                ),
                (
                    "met_sla",
                    "Policy SLA Stated Clearly",
                    "policy_sla",
                    "LLM Binary Metric",
                    "Did the agent clearly state the policy timeline (24 hours for dispute, 2 hours for NIN unbar, or 3 minutes for escalation/fraud)?",
                    "Verifies the caller receives the exact SLA mandated by the handbook.",
                ),
            ]
            with self._conn:
                for mid, name, tag, mtype, q, desc in default_metrics:
                    self._conn.execute(
                        """
                        INSERT INTO metrics (id, name, tag, manager_type, question, description, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (mid, name, tag, mtype, q, desc, now),
                    )

        scnt = self._conn.execute("SELECT COUNT(*) AS c FROM simulators").fetchone()["c"]
        if scnt == 0:
            default_sims = [
                (
                    "sim_naijatel_inbound",
                    "NaijaTel Inbound Voice Agent",
                    "naijatel_inbound_v2",
                    "Inbound Voice Agent",
                    "qwen2.5:7b",
                    TELECOM_AGENT_SYSTEM_PROMPT,
                    "Primary Nigerian telecom voice support agent connected to SQLite Database Z & Policy RAG.",
                ),
                (
                    "sim_naijatel_empathy",
                    "NaijaTel High-Empathy Agent",
                    "naijatel_empathy_v1",
                    "Inbound Voice Agent",
                    "qwen2.5:7b",
                    TELECOM_AGENT_SYSTEM_PROMPT
                    + "\nEXTRA STYLE RULE: Always open with a warm 5-word apology when the caller sounds angry, anxious, or panicked.",
                    "Variant prompt emphasizing rapid de-escalation and empathetic acknowledgments.",
                ),
            ]
            with self._conn:
                for sid, name, tag, stype, model, prompt, desc in default_sims:
                    self._conn.execute(
                        """
                        INSERT INTO simulators (id, name, tag, sim_type, model_name, prompt, description, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (sid, name, tag, stype, model, prompt, desc, now),
                    )

    # --- Test Sets ---
    def list_test_sets(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM test_sets ORDER BY updated_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["elements"] = json.loads(d.pop("elements_json", "[]"))
            out.append(d)
        return out

    def get_test_set(self, test_set_id: str) -> dict[str, Any] | None:
        r = self._conn.execute("SELECT * FROM test_sets WHERE id = ?", (test_set_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["elements"] = json.loads(d.pop("elements_json", "[]"))
        return d

    def create_test_set(
        self, name: str, owner: str, description: str, set_type: str, elements: Any
    ) -> dict[str, Any]:
        sid = _short_id("ts_")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO test_sets (id, name, owner, description, set_type, elements_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, name, owner or "Simula User", description, set_type, json.dumps(elements), now, now),
            )
        return self.get_test_set(sid)  # type: ignore[return-value]

    # --- Metrics ---
    def list_metrics(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM metrics ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def create_metric(
        self, name: str, tag: str, manager_type: str, question: str, description: str
    ) -> dict[str, Any]:
        mid = _short_id("met_")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO metrics (id, name, tag, manager_type, question, description, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, name, tag or name.lower().replace(" ", "_"), manager_type, question, description, now),
            )
        r = self._conn.execute("SELECT * FROM metrics WHERE id = ?", (mid,)).fetchone()
        return dict(r)

    def delete_metric(self, metric_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM metrics WHERE id = ?", (metric_id,))

    # --- Simulators ---
    def list_simulators(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM simulators ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_simulator(self, sim_id: str) -> dict[str, Any] | None:
        r = self._conn.execute("SELECT * FROM simulators WHERE id = ?", (sim_id,)).fetchone()
        return dict(r) if r else None

    def create_simulator(
        self, name: str, tag: str, sim_type: str, model_name: str, prompt: str, description: str
    ) -> dict[str, Any]:
        sid = _short_id("sim_")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO simulators (id, name, tag, sim_type, model_name, prompt, description, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    name,
                    tag or name.lower().replace(" ", "_"),
                    sim_type,
                    model_name or "qwen2.5:7b",
                    prompt or TELECOM_AGENT_SYSTEM_PROMPT,
                    description,
                    now,
                ),
            )
        return self.get_simulator(sid)  # type: ignore[return-value]

    # --- Runs & Run Items ---
    def create_run(
        self,
        test_set_id: str,
        test_set_name: str,
        simulator_id: str,
        simulator_name: str,
        model_name: str,
        metric_ids: list[str],
        created_by: str = "Simula Operator",
        status: str = "RUNNING",
    ) -> str:
        run_id = _short_id("run_")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runs (
                    run_id, test_set_id, test_set_name, simulator_id, simulator_name,
                    model_name, status, simulated, created_by, created_at, metric_ids_json, logs_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    test_set_id,
                    test_set_name,
                    simulator_id,
                    simulator_name,
                    model_name,
                    status,
                    created_by,
                    now,
                    json.dumps(metric_ids),
                    json.dumps([f"[{now}] Launched run {run_id} on {test_set_name} ({model_name})"]),
                ),
            )
        return run_id

    def append_run_log(self, run_id: str, message: str) -> None:
        r = self._conn.execute("SELECT logs_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not r:
            return
        logs = json.loads(r["logs_json"] or "[]")
        logs.append(f"[{_now_iso()}] {message}")
        with self._conn:
            self._conn.execute(
                "UPDATE runs SET logs_json = ? WHERE run_id = ?", (json.dumps(logs), run_id)
            )

    def add_run_item(self, run_id: str, payload: dict[str, Any]) -> str:
        item_id = _short_id("itm_")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO run_items (item_id, run_id, call_id, verdict, score, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    run_id,
                    payload.get("call_id", item_id),
                    payload.get("verdict", "FAIL"),
                    int(payload.get("score", 0)),
                    json.dumps(payload),
                    now,
                ),
            )
        return item_id

    def finalize_run(
        self,
        run_id: str,
        status: str,
        items: list[dict[str, Any]],
        taxonomy: dict[str, Any] | None = None,
        coverage: dict[str, Any] | None = None,
    ) -> None:
        total = len(items)
        passed = sum(1 for x in items if x.get("verdict") in ("PASS", "PASS_WITH_WARNINGS"))
        avg_score = round(sum(float(x.get("score", 0)) for x in items) / max(1, total), 1)
        avg_lat = round(sum(float(x.get("avg_latency_ms", 0)) for x in items) / max(1, total), 0)
        avg_wer = round(sum(float(x.get("avg_wer", 0)) for x in items) / max(1, total), 2)
        cov_pct = float((coverage or {}).get("overall_coverage_pct", 0.0))

        # Aggregate sentiment across all calls in the run
        sent_keys = ("rude", "polite", "encouraging", "professional")
        sent_agg = {}
        for k in sent_keys:
            vals = [float((x.get("sentiment_summary") or {}).get(k, 0.0)) for x in items]
            sent_agg[k] = round(sum(vals) / max(1, len(vals)), 3)

        with self._conn:
            self._conn.execute(
                """
                UPDATE runs SET
                    status = ?,
                    total_calls = ?,
                    passed_calls = ?,
                    avg_score = ?,
                    avg_latency_ms = ?,
                    avg_wer = ?,
                    coverage_pct = ?,
                    sentiment_summary_json = ?,
                    taxonomy_json = ?,
                    coverage_json = ?
                WHERE run_id = ?
                """,
                (
                    status,
                    total,
                    passed,
                    avg_score,
                    avg_lat,
                    avg_wer,
                    cov_pct,
                    json.dumps(sent_agg),
                    json.dumps(taxonomy or {}),
                    json.dumps(coverage or {}),
                    run_id,
                ),
            )

    def list_runs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sentiment_summary"] = json.loads(d.pop("sentiment_summary_json", "{}"))
            d["taxonomy"] = json.loads(d.pop("taxonomy_json", "{}"))
            d["coverage"] = json.loads(d.pop("coverage_json", "{}"))
            d["metric_ids"] = json.loads(d.pop("metric_ids_json", "[]"))
            d["logs"] = json.loads(d.pop("logs_json", "[]"))
            out.append(d)
        return out

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        r = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["sentiment_summary"] = json.loads(d.pop("sentiment_summary_json", "{}"))
        d["taxonomy"] = json.loads(d.pop("taxonomy_json", "{}"))
        d["coverage"] = json.loads(d.pop("coverage_json", "{}"))
        d["metric_ids"] = json.loads(d.pop("metric_ids_json", "[]"))
        d["logs"] = json.loads(d.pop("logs_json", "[]"))

        item_rows = self._conn.execute(
            "SELECT * FROM run_items WHERE run_id = ? ORDER BY rowid ASC", (run_id,)
        ).fetchall()
        items = []
        for ir in item_rows:
            p = json.loads(ir["payload_json"])
            p["item_id"] = ir["item_id"]
            p["created_at"] = ir["created_at"]
            items.append(p)
        d["items"] = items
        return d

    def get_run_item(self, run_id: str, item_id: str) -> dict[str, Any] | None:
        ir = self._conn.execute(
            "SELECT * FROM run_items WHERE run_id = ? AND item_id = ?", (run_id, item_id)
        ).fetchone()
        if not ir:
            return None
        p = json.loads(ir["payload_json"])
        p["item_id"] = ir["item_id"]
        p["run_id"] = ir["run_id"]
        p["created_at"] = ir["created_at"]
        return p
