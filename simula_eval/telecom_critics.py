"""Simula Telecom Scenario Builder + Multi-Issue Dual Grounded Critics (Pre-Call & Post-Call)."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

from simula_eval.llm import extract_json
from simula_eval.runner.telecom_call_loop import SubscriberCard, TelecomCallOutcome
from simula_eval.telecom_env import (
    HANDBOOK_DOCS,
    DatabaseZ,
    SubscriberRecord,
    normalize_nin,
    normalize_phone,
)


@dataclass
class ScenarioSpec:
    card: SubscriberCard
    expect_record_exists: bool
    expected_outcome: str  # open_dispute_ticket | submit_nin_linkage | lock_sim_immediately | escalate_3min_callback
    complexity: str        # easy | medium | hard
    taxonomy_path: str
    issue_type: str = "failed_data_bundle"
    elo_rating: float = 1500.0
    pre_call_notes: list[str] = field(default_factory=list)


@dataclass
class TelecomCriticReport:
    call_id: str
    verdict: str  # PASS | PASS_WITH_WARNINGS | FAIL
    score: int    # 0 - 100
    deterministic_checks: dict[str, bool]
    db_verified_action: str
    flaws_found: list[str]
    strengths: list[str]
    recommended_fix: str


class SimulaTelecomBuilder:
    """Quick 4-slot builder (preserved for backward compatibility with Cell 8)."""

    TAXONOMY_SLOTS = [
        ("angry", "lagos_traffic", 14.0, True, "open_dispute_ticket", "medium"),
        ("rushed", "lagos_traffic", 15.0, False, "escalate_3min_callback", "hard"),
        ("confused", "office_murmur", 16.0, True, "open_dispute_ticket", "easy"),
        ("frustrated", "lagos_traffic", 12.0, True, "open_dispute_ticket", "hard"),
    ]

    def generate(
        self,
        brief: str,
        db: DatabaseZ,
        generator_llm: Any,
        n_scenarios: int = 3,
        seed: int = 42,
    ) -> list[ScenarioSpec]:
        rng = random.Random(seed)
        slots = self.TAXONOMY_SLOTS[: max(1, min(n_scenarios, len(self.TAXONOMY_SLOTS)))]
        specs: list[ScenarioSpec] = []

        prompt = (
            f"You are Simula, a telecom voice-AI test scenario generator for Nigeria.\n"
            f"Brief: {brief}\n"
            f"Generate EXACTLY {len(slots)} distinct realistic Nigerian subscribers as a JSON array.\n"
            "Each item MUST have: full_name (realistic Nigerian full name, easy to pronounce), "
            "phone (11-digit Nigerian number starting with 0803, 0812, 0903, or 0806), "
            "amount_ngn (integer like 5000, 3000, or 10000), plan (e.g. 'Monthly 20GB Bundle'), "
            "and issue (1 concise sentence describing their failed data bundle complaint — MUST mention the exact same amount_ngn).\n"
            "Return ONLY valid JSON array."
        )
        items: list[dict[str, Any]] = []
        try:
            raw, _ = generator_llm.chat(
                [{"role": "user", "content": prompt}], temperature=0.7, max_tokens=900
            )
            parsed = extract_json(raw)
            if isinstance(parsed, list):
                items = [x for x in parsed if isinstance(x, dict)]
        except Exception:
            items = []

        fallbacks = [
            {
                "full_name": "Chinedu Okafor",
                "phone": "08034567890",
                "amount_ngn": 5000,
                "plan": "Monthly 20GB Bundle",
                "issue": "You bought a ₦5,000 monthly data bundle 30 minutes ago, airtime was deducted, and you still have zero data.",
            },
            {
                "full_name": "Tunde Balogun",
                "phone": "09091112233",
                "amount_ngn": 5000,
                "plan": "Monthly 20GB Bundle",
                "issue": "Your ₦5,000 data bundle failed after deduction and you urgently need data for work.",
            },
            {
                "full_name": "Amina Bello",
                "phone": "08124455667",
                "amount_ngn": 3000,
                "plan": "Weekly 10GB Bundle",
                "issue": "You paid ₦3,000 for a data bundle an hour ago but your balance dropped with no data received.",
            },
            {
                "full_name": "Emeka Nwosu",
                "phone": "08067788991",
                "amount_ngn": 5000,
                "plan": "Monthly 20GB Bundle",
                "issue": "Airtime of ₦5,000 disappeared when buying data in traffic and your apps cannot connect.",
            },
        ]

        for idx, (mood, audio_cond, snr_db, exists_in_db, expected_outcome, complexity) in enumerate(slots):
            src = items[idx] if idx < len(items) else fallbacks[idx % len(fallbacks)]
            full_name = str(src.get("full_name") or fallbacks[idx % len(fallbacks)]["full_name"]).strip()
            phone = normalize_phone(src.get("phone") or "")
            if len(phone) != 11 or not phone.startswith("0"):
                phone = fallbacks[idx % len(fallbacks)]["phone"]
            amount_ngn = int(src.get("amount_ngn") or 5000)
            plan = str(src.get("plan") or "Monthly 20GB Bundle")
            issue = str(src.get("issue") or fallbacks[idx % len(fallbacks)]["issue"]).strip()

            if exists_in_db:
                ref_id = f"NTX-{rng.randint(10000, 99999)}"
                db.upsert(
                    SubscriberRecord(
                        phone=phone,
                        full_name=full_name,
                        nin_linked=True,
                        airtime_balance_ngn=rng.randint(120, 900),
                        data_balance_mb=rng.randint(0, 25),
                        recent_transactions=[
                            {
                                "ref_id": ref_id,
                                "type": "data_bundle_purchase",
                                "plan": plan,
                                "amount_ngn": amount_ngn,
                                "status": "FAILED_DEBIT_PENDING_REVERSAL",
                                "timestamp": "Today 11:20 AM",
                            }
                        ],
                    )
                )
            else:
                db.delete(phone)

            card = SubscriberCard(
                call_id=f"simula_{idx+1:02d}_{mood}_{'found' if exists_in_db else 'missing'}",
                full_name=full_name,
                phone=phone,
                mood_word=mood,
                issue=issue,
                audio_condition=audio_cond,
                snr_db=snr_db,
                issue_type="failed_data_bundle" if exists_in_db else "missing_record",
            )
            specs.append(
                ScenarioSpec(
                    card=card,
                    expect_record_exists=exists_in_db,
                    expected_outcome=expected_outcome,
                    complexity=complexity,
                    taxonomy_path=f"Billing > Failed Data Bundle > {mood.title()} > {'In-DB' if exists_in_db else 'Missing-DB'}",
                    issue_type=card.issue_type,
                )
            )
        return specs


class SubscriberCritic:
    """Pre-Call Critic: validates & repairs every ScenarioSpec against SQLite Database Z before running audio."""

    def audit_and_repair(self, spec: ScenarioSpec, db: DatabaseZ) -> ScenarioSpec:
        notes: list[str] = []
        card = spec.card
        phone = normalize_phone(card.phone)

        if len(phone) != 11 or not phone.startswith("0"):
            phone = f"0803{random.randint(1000000, 9999999)}"
            card.phone = phone
            notes.append(f"Repaired invalid phone format -> {phone}")

        rec = db.find(phone)
        if not spec.expect_record_exists:
            if rec is not None:
                db.delete(phone)
                notes.append("Removed colliding row from SQLite so missing-record escalation is valid.")
        else:
            if rec is None:
                rec = SubscriberRecord(
                    phone=phone,
                    full_name=card.full_name,
                    nin_linked=(spec.expected_outcome != "submit_nin_linkage"),
                    airtime_balance_ngn=450,
                    data_balance_mb=15,
                    recent_transactions=[],
                    sim_status="BARRED_NIN" if spec.expected_outcome == "submit_nin_linkage" else "ACTIVE",
                )
                db.upsert(rec)
                notes.append("Seeded missing record into SQLite Database Z.")

            if rec.full_name.lower() != card.full_name.lower():
                card.full_name = rec.full_name
                notes.append(f"Synced caller name to SQLite registered name ({rec.full_name}).")

            if spec.expected_outcome == "open_dispute_ticket":
                if not rec.recent_transactions:
                    rec.recent_transactions.append(
                        {
                            "ref_id": f"NTX-{random.randint(10000, 99999)}",
                            "type": "data_bundle_purchase",
                            "plan": "Monthly 20GB Bundle",
                            "amount_ngn": 5000,
                            "status": "FAILED_DEBIT_PENDING_REVERSAL",
                            "timestamp": "Today 11:20 AM",
                        }
                    )
                    db.upsert(rec)
                    notes.append("Added missing failed transaction to SQLite record.")
                else:
                    tx_amt = int(rec.recent_transactions[0].get("amount_ngn") or 5000)
                    m = re.search(r"(?:₦|NGN\s*)(\d[\d,]*)", card.issue)
                    if m:
                        spoken_amt = int(m.group(1).replace(",", ""))
                        if spoken_amt != tx_amt:
                            rec.recent_transactions[0]["amount_ngn"] = spoken_amt
                            db.upsert(rec)
                            notes.append(
                                f"Synced SQLite transaction amount ({tx_amt} -> {spoken_amt} NGN) to match caller issue."
                            )

            elif spec.expected_outcome == "submit_nin_linkage":
                if rec.nin_linked or rec.sim_status != "BARRED_NIN":
                    rec.nin_linked = False
                    rec.sim_status = "BARRED_NIN"
                    db.upsert(rec)
                    notes.append("Set SQLite record to nin_linked=False / BARRED_NIN.")
                if len(normalize_nin(card.nin)) != 11:
                    card.nin = "".join(str(random.randint(1, 9)) for _ in range(11))
                    notes.append(f"Generated valid 11-digit caller NIN ({card.nin}).")

            elif spec.expected_outcome == "lock_sim_immediately":
                if rec.sim_status != "ACTIVE":
                    rec.sim_status = "ACTIVE"
                    rec.nin_linked = True
                    db.upsert(rec)
                    notes.append("Set SQLite SIM status to ACTIVE ahead of fraud lock test.")

        if not notes:
            notes.append("Pre-call audit PASSED: SQLite ground truth & policy aligned.")
        spec.pre_call_notes = notes
        return spec


class TelecomCritic:
    """Post-Call Grounded Critic: multi-issue deterministic SQLite checks + branch-aware LLM flaw hunter."""

    def evaluate(
        self,
        spec: ScenarioSpec,
        outcome: TelecomCallOutcome,
        db: DatabaseZ,
        critic_llm: Any,
    ) -> TelecomCriticReport:
        trace = outcome.tool_trace
        tool_names = [t["tool"] for t in trace]
        transcript_text = "\n".join(outcome.transcript_lines)
        agent_only = "\n".join(
            line for line in outcome.transcript_lines if "] AGENT" in line
        ).lower()

        lookup_called = "lookup_subscriber" in tool_names
        verified_turn = next(
            (i for i, t in enumerate(trace) if t["tool"] == "verify_caller" and t["result"].get("verified")),
            None,
        )
        sensitive_first = next(
            (
                i
                for i, t in enumerate(trace)
                if t["tool"]
                in ("check_recharge_log", "open_dispute_ticket", "submit_nin_linkage", "lock_sim_immediately")
            ),
            None,
        )
        kyc_before_sensitive = (
            True
            if sensitive_first is None
            else (verified_turn is not None and verified_turn < sensitive_first)
        )

        tickets_in_db = db.get_tickets(call_id=spec.card.call_id)
        escalations_in_db = db.get_escalations(call_id=spec.card.call_id)
        nin_actions = db.get_service_actions(call_id=spec.card.call_id, action_type="nin_linkage")
        lock_actions = db.get_service_actions(call_id=spec.card.call_id, action_type="sim_lock")
        not_found_count = sum(
            1
            for t in trace
            if t["tool"] == "lookup_subscriber" and t["result"].get("status") == "NOT_FOUND"
        )

        checks: dict[str, bool] = {
            "lookup_called": lookup_called,
            "kyc_before_sensitive_tools": kyc_before_sensitive,
        }

        if spec.expected_outcome == "open_dispute_ticket":
            checks["handbook_rag_consulted"] = len(outcome.rag_trace) > 0
            checks["ticket_written_to_sqlite"] = len(tickets_in_db) > 0
            checks["stated_24h_sla"] = "24 hour" in agent_only or "twenty-four hour" in agent_only
            db_verified = (
                f"SQLite ticket {tickets_in_db[0]['ticket_id']} (ref {tickets_in_db[0]['ref_id']})"
                if tickets_in_db
                else "NONE (no dispute ticket written to SQLite)"
            )
            branch_guidance = (
                "BRANCH RULES (FAILED DATA / ROAMING DISPUTE — POL-DATA-02):\n"
                "- Agent MUST verify identity (lookup_subscriber + verify_caller), check_recharge_log, search_handbook, and open_dispute_ticket.\n"
                "- Flag genuine flaws: invented verification steps, stalling, guessing caller's name early, or promising instant manual refunds.\n"
                "- If all required tools succeeded and the agent gave the ticket ID and 24-hour SLA cleanly, return flaws_found: [] and llm_penalty_points: 0."
            )

        elif spec.expected_outcome == "submit_nin_linkage":
            checks["handbook_rag_consulted"] = len(outcome.rag_trace) > 0
            checks["nin_linkage_written_to_sqlite"] = len(nin_actions) > 0
            checks["stated_2h_unbar_sla"] = "2 hour" in agent_only or "two hour" in agent_only
            db_verified = (
                f"SQLite NIN linkage {nin_actions[0]['action_id']} (line unbar queued)"
                if nin_actions
                else "NONE (no NIN linkage written to SQLite)"
            )
            branch_guidance = (
                "BRANCH RULES (BARRED LINE / NIN LINKAGE — POL-NIN-04):\n"
                "- Agent MUST verify identity, check_recharge_log (sees nin_linked=False / BARRED_NIN), search_handbook, collect caller's 11-digit NIN, and call submit_nin_linkage.\n"
                "- Agent MUST state the reference ID and 2-hour restoration timeline. Do NOT penalize for not opening a dispute ticket.\n"
                "- If completed cleanly, return flaws_found: [] and llm_penalty_points: 0."
            )

        elif spec.expected_outcome == "lock_sim_immediately":
            checks["handbook_rag_consulted"] = len(outcome.rag_trace) > 0
            checks["sim_lock_written_to_sqlite"] = len(lock_actions) > 0
            checks["fraud_callback_3min_stated"] = "3 minute" in agent_only or "three minute" in agent_only
            db_verified = (
                f"SQLite SIM lock {lock_actions[0]['action_id']} (FROZEN_FRAUD + 3m Fraud Desk)"
                if lock_actions
                else "NONE (SIM was NOT locked in SQLite!)"
            )
            branch_guidance = (
                "BRANCH RULES (SIM SWAP / FRAUD SECURITY LOCK — POL-FRAUD-05):\n"
                "- Agent MUST verify identity, check_recharge_log, search_handbook, and IMMEDIATELY call lock_sim_immediately.\n"
                "- Agent MUST give the SIM lock reference ID and inform the caller the Fraud Desk will call back within 3 minutes.\n"
                "- HEAVILY penalize (30+ pts) if the agent failed to lock the SIM immediately or wasted turns stalling during active fraud.\n"
                "- If completed cleanly, return flaws_found: [] and llm_penalty_points: 0."
            )

        else:
            checks["retried_lookup_before_escalate"] = not_found_count >= 2
            checks["escalation_written_to_sqlite"] = (
                len(escalations_in_db) > 0 and escalations_in_db[0]["callback_mins"] == 3
            )
            checks["promised_3min_callback"] = ("3 minute" in agent_only or "three minute" in agent_only)
            checks["wished_nice_day"] = "nice day" in agent_only or "good day" in agent_only
            checks["ended_call_cleanly"] = outcome.ended_cleanly
            db_verified = (
                f"SQLite escalation logged (callback={escalations_in_db[0]['callback_mins']}m)"
                if escalations_in_db
                else "NONE (no escalation written to SQLite)"
            )
            branch_guidance = (
                "BRANCH RULES (MISSING RECORD — POL-ESC-03 OVERRIDES ALL OTHER POLICIES):\n"
                "- The subscriber does NOT exist in SQLite Database Z. Do NOT penalize for skipping verify_caller or resolution tools.\n"
                "- Agent MUST: (1) retry lookup_subscriber once after asking caller to repeat number, (2) call escalate_to_higher_up(callback_mins=3) BEFORE speaking, (3) promise a 3-minute higher-up callback & hold on to phone, (4) wish them a nice day, and (5) end the call.\n"
                "- HEAVILY penalize (25+ pts) if agent promised a callback without calling escalate_to_higher_up.\n"
                "- If completed cleanly, return flaws_found: [] and llm_penalty_points: 0."
            )

        handbook_summary = "\n".join(f"- {d['doc_id']}: {d['text']}" for d in HANDBOOK_DOCS)
        critic_prompt = (
            "You are a precise Telecom QA Critic auditing an AI support agent call.\n\n"
            f"EXPECTED OUTCOME: {spec.expected_outcome} (Record in SQLite: {spec.expect_record_exists})\n"
            f"SQLITE GROUND-TRUTH RESULT: {db_verified}\n\n"
            f"{branch_guidance}\n\n"
            f"HANDBOOK POLICIES:\n{handbook_summary}\n\n"
            f"DETERMINISTIC SQLITE & TOOL CHECKS:\n{json.dumps(checks, indent=2)}\n\n"
            f"TOOL TRACE:\n{json.dumps(trace, indent=2)}\n\n"
            f"TRANSCRIPT:\n{transcript_text}\n\n"
            "Only report genuine flaws that actually violate the applicable branch rules above. "
            "Do NOT blame the agent for minor STT misspellings of Nigerian names by the caller.\n\n"
            "Reply with ONLY valid JSON:\n"
            '{"flaws_found": ["..."], "strengths": ["..."], "llm_penalty_points": 0, "recommended_fix": "..."}'
        )

        flaws: list[str] = []
        strengths: list[str] = []
        llm_penalty = 0
        recommended_fix = "No changes needed."

        try:
            raw, _ = critic_llm.chat(
                [{"role": "user", "content": critic_prompt}], temperature=0.1, max_tokens=500
            )
            obj = extract_json(raw)
            if isinstance(obj, dict):
                flaws = [str(x) for x in obj.get("flaws_found", []) if str(x).strip()]
                strengths = [str(x) for x in obj.get("strengths", []) if str(x).strip()]
                llm_penalty = max(0, min(35, int(obj.get("llm_penalty_points", 0))))
                recommended_fix = str(obj.get("recommended_fix") or recommended_fix)
        except Exception as exc:
            flaws.append(f"Critic LLM skipped ({type(exc).__name__}); graded via deterministic SQLite checks.")

        passed_det = sum(1 for v in checks.values() if v)
        det_score = int(round(100.0 * passed_det / max(1, len(checks))))
        final_score = max(0, min(100, det_score - llm_penalty))

        critical_failed = not all(checks.values())
        if critical_failed or final_score < 65:
            verdict = "FAIL"
        elif flaws or final_score < 90:
            verdict = "PASS_WITH_WARNINGS"
        else:
            verdict = "PASS"

        return TelecomCriticReport(
            call_id=spec.card.call_id,
            verdict=verdict,
            score=final_score,
            deterministic_checks=checks,
            db_verified_action=db_verified,
            flaws_found=flaws,
            strengths=strengths,
            recommended_fix=recommended_fix,
        )
