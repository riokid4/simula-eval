"""SQLite persistence layer for the Seedless Simula + Coval-Style Evaluation Platform.

Zero hardcoded domain test sets, personas, or telecom scenarios. Everything is user-defined.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _short_id(prefix: str = "") -> str:
    tok = secrets.token_hex(6)
    return f"{prefix}{tok}" if prefix else tok


class CovalPlatformStore:
    """Stores Test Sets, Taxonomies, Metrics, Simulators, Runs, and Call Audits in SQLite."""

    def __init__(self, db_path: str | Path = "outputs/simula_platform.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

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
                    instructions TEXT NOT NULL DEFAULT '',
                    simula_config_json TEXT NOT NULL DEFAULT '{}',
                    taxonomy_json TEXT NOT NULL DEFAULT '[]',
                    elements_json TEXT NOT NULL DEFAULT '[]',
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
                    base_url TEXT NOT NULL DEFAULT '',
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
                    mode TEXT NOT NULL DEFAULT 'voice',
                    denoising_repeats INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    total_calls INTEGER NOT NULL DEFAULT 0,
                    passed_calls INTEGER NOT NULL DEFAULT 0,
                    avg_score REAL NOT NULL DEFAULT 0.0,
                    avg_latency_ms REAL NOT NULL DEFAULT 0.0,
                    avg_wer REAL NOT NULL DEFAULT 0.0,
                    coverage_pct REAL NOT NULL DEFAULT 0.0,
                    sentiment_summary_json TEXT NOT NULL DEFAULT '{}',
                    taxonomy_json TEXT NOT NULL DEFAULT '[]',
                    coverage_json TEXT NOT NULL DEFAULT '{}',
                    elo_leaderboard_json TEXT NOT NULL DEFAULT '[]',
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

    # --- Test Sets ---
    def list_test_sets(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM test_sets ORDER BY updated_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["simula_config"] = json.loads(d.pop("simula_config_json", "{}"))
            d["taxonomies"] = json.loads(d.pop("taxonomy_json", "[]"))
            d["elements"] = json.loads(d.pop("elements_json", "[]"))
            out.append(d)
        return out

    def get_test_set(self, test_set_id: str) -> dict[str, Any] | None:
        r = self._conn.execute("SELECT * FROM test_sets WHERE id = ?", (test_set_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["simula_config"] = json.loads(d.pop("simula_config_json", "{}"))
        d["taxonomies"] = json.loads(d.pop("taxonomy_json", "[]"))
        d["elements"] = json.loads(d.pop("elements_json", "[]"))
        return d

    def create_test_set(
        self,
        name: str,
        owner: str,
        description: str,
        set_type: str,
        instructions: str = "",
        simula_config: dict[str, Any] | None = None,
        taxonomies: list[dict[str, Any]] | None = None,
        elements: Any = None,
    ) -> dict[str, Any]:
        sid = _short_id("ts_")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO test_sets
                (id, name, owner, description, set_type, instructions, simula_config_json, taxonomy_json, elements_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    name,
                    owner or "Operator",
                    description,
                    set_type,
                    instructions,
                    json.dumps(simula_config or {}),
                    json.dumps(taxonomies or []),
                    json.dumps(elements if elements is not None else []),
                    now,
                    now,
                ),
            )
        return self.get_test_set(sid)  # type: ignore[return-value]

    def update_test_set_taxonomies(self, test_set_id: str, taxonomies: list[dict[str, Any]]) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE test_sets SET taxonomy_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(taxonomies), _now_iso(), test_set_id),
            )

    def delete_test_set(self, test_set_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM test_sets WHERE id = ?", (test_set_id,))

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
        self,
        name: str,
        tag: str,
        sim_type: str,
        model_name: str,
        prompt: str,
        description: str,
        base_url: str = "",
    ) -> dict[str, Any]:
        sid = _short_id("sim_")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO simulators (id, name, tag, sim_type, model_name, base_url, prompt, description, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    name,
                    tag or name.lower().replace(" ", "_"),
                    sim_type,
                    model_name,
                    base_url,
                    prompt,
                    description,
                    now,
                ),
            )
        return self.get_simulator(sid)  # type: ignore[return-value]

    def delete_simulator(self, sim_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM simulators WHERE id = ?", (sim_id,))

    # --- Runs & Run Items ---
    def create_run(
        self,
        test_set_id: str,
        test_set_name: str,
        simulator_id: str,
        simulator_name: str,
        model_name: str,
        metric_ids: list[str],
        mode: str = "voice",
        denoising_repeats: int = 1,
        created_by: str = "Operator",
        status: str = "RUNNING",
    ) -> str:
        run_id = _short_id("run_")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runs (
                    run_id, test_set_id, test_set_name, simulator_id, simulator_name,
                    model_name, mode, denoising_repeats, status, created_by, created_at, metric_ids_json, logs_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    test_set_id,
                    test_set_name,
                    simulator_id,
                    simulator_name,
                    model_name,
                    mode,
                    int(denoising_repeats),
                    status,
                    created_by,
                    now,
                    json.dumps(metric_ids),
                    json.dumps([f"[{now}] Launched {mode.upper()} run {run_id} on '{test_set_name}' ({model_name})"]),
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
        taxonomies: list[dict[str, Any]] | None = None,
        coverage: dict[str, Any] | None = None,
        elo_leaderboard: list[dict[str, Any]] | None = None,
    ) -> None:
        total = len(items)
        passed = sum(1 for x in items if x.get("verdict") in ("PASS", "PASS_WITH_WARNINGS"))
        avg_score = round(sum(float(x.get("score", 0)) for x in items) / max(1, total), 1)
        avg_lat = round(sum(float(x.get("avg_latency_ms", 0)) for x in items) / max(1, total), 0)
        avg_wer = round(sum(float(x.get("avg_wer", 0)) for x in items) / max(1, total), 2)
        cov_pct = float((coverage or {}).get("overall_coverage_pct", 0.0))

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
                    coverage_json = ?,
                    elo_leaderboard_json = ?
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
                    json.dumps(taxonomies or []),
                    json.dumps(coverage or {}),
                    json.dumps(elo_leaderboard or []),
                    run_id,
                ),
            )

    def list_runs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sentiment_summary"] = json.loads(d.pop("sentiment_summary_json", "{}"))
            d["taxonomies"] = json.loads(d.pop("taxonomy_json", "[]"))
            d["coverage"] = json.loads(d.pop("coverage_json", "{}"))
            d["elo_leaderboard"] = json.loads(d.pop("elo_leaderboard_json", "[]"))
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
        d["taxonomies"] = json.loads(d.pop("taxonomy_json", "[]"))
        d["coverage"] = json.loads(d.pop("coverage_json", "{}"))
        d["elo_leaderboard"] = json.loads(d.pop("elo_leaderboard_json", "[]"))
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
