"""Full Simula Engine for Telecom: Dynamic Taxonomy, Complexification, Elo Complexity & Coverage."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

from simula_eval.llm import extract_json
from simula_eval.runner.telecom_call_loop import SubscriberCard, TelecomCallOutcome
from simula_eval.telecom_critics import ScenarioSpec, TelecomCriticReport
from simula_eval.telecom_env import DatabaseZ, SubscriberRecord, normalize_nin, normalize_phone

# Grounded telecom issue catalog (maps taxonomy issue keys -> SQLite state & policy outcome)
ISSUE_CATALOG: dict[str, dict[str, Any]] = {
    "failed_data_bundle": {
        "domain": "Billing",
        "label": "Failed Data Bundle",
        "expect_record_exists": True,
        "expected_outcome": "open_dispute_ticket",
        "default_amount": 5000,
        "default_plan": "Monthly 20GB Bundle",
        "keywords": ("data", "bundle", "airtime"),
    },
    "roaming_overcharge": {
        "domain": "Billing",
        "label": "Roaming Data Overcharge",
        "expect_record_exists": True,
        "expected_outcome": "open_dispute_ticket",
        "default_amount": 12000,
        "default_plan": "West Africa Roaming Pass",
        "keywords": ("roaming", "overcharge", "travel"),
    },
    "nin_bar": {
        "domain": "Compliance",
        "label": "NIN-SIM Barred Line",
        "expect_record_exists": True,
        "expected_outcome": "submit_nin_linkage",
        "default_amount": 0,
        "default_plan": "",
        "keywords": ("nin", "bar", "barred", "block", "link"),
    },
    "sim_swap_fraud": {
        "domain": "Security",
        "label": "Unauthorized SIM Swap Fraud",
        "expect_record_exists": True,
        "expected_outcome": "lock_sim_immediately",
        "default_amount": 0,
        "default_plan": "",
        "keywords": ("sim swap", "fraud", "stolen", "hack", "otp"),
    },
    "missing_record": {
        "domain": "Account",
        "label": "Record Not Found Escalation",
        "expect_record_exists": False,
        "expected_outcome": "escalate_3min_callback",
        "default_amount": 5000,
        "default_plan": "Monthly 20GB Bundle",
        "keywords": ("missing", "not found", "escalat"),
    },
}

# Pure conversational/behavioral stressors (never contradict SQLite ground truth or policies)
ALLOWED_STYLE_COMPLICATIONS = [
    "none",
    "pidgin_code_switching",
    "demands_instant_fix",
    "hesitates_on_digits",
    "skeptical_of_sla",
    "speaks_fast_in_traffic",
]

DEFAULT_TAXONOMY_TREE: dict[str, list[str]] = {
    "issue_type": [
        "failed_data_bundle",
        "nin_bar",
        "sim_swap_fraud",
        "roaming_overcharge",
        "missing_record",
    ],
    "mood": ["angry", "rushed", "panicked", "confused", "frustrated"],
    "audio_condition": ["lagos_traffic", "generator_hum", "office_murmur", "clean"],
    "complication": [
        "none",
        "pidgin_code_switching",
        "demands_instant_fix",
        "hesitates_on_digits",
        "skeptical_of_sla",
    ],
}


def _safe_chat(llm: Any, prompt: str, temperature: float, max_tokens: int, label: str) -> str:
    """Call LLM safely so transient API timeouts never crash the Simula pipeline."""
    try:
        raw, _ = llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return raw
    except Exception as exc:
        print(f"[Simula Warning] {label} LLM call failed ({type(exc).__name__}: {exc}); using grounded fallback.")
        return ""


@dataclass
class SimulaRunArtifacts:
    brief: str
    taxonomy_tree: dict[str, list[str]]
    specs: list[ScenarioSpec]
    elo_leaderboard: list[dict[str, Any]] = field(default_factory=list)


class FullSimulaTelecomEngine:
    """Implements Simula's 3 core algorithms + taxonomic coverage grounded in SQLite Database Z."""

    # ------------------------------------------------------------------
    # Algorithm 1: Dynamic Taxonomy Construction (Best-of-N + Refinement)
    # ------------------------------------------------------------------
    def build_taxonomy(
        self,
        brief: str,
        llm: Any,
        n_proposals: int = 2,
    ) -> dict[str, list[str]]:
        """Propose and refine a telecom stress-testing factor taxonomy from a 1-sentence brief."""
        allowed_issues = list(ISSUE_CATALOG.keys())
        allowed_audio = ["lagos_traffic", "generator_hum", "office_murmur", "clean"]

        proposals: list[dict[str, list[str]]] = []
        for idx in range(max(1, n_proposals)):
            prompt = (
                "You are Simula Algorithm 1 (Taxonomy Construction) for Nigerian telecom voice-AI QA.\n"
                f"Evaluation Brief: {brief}\n"
                f"Proposal #{idx + 1}: return a compact 4-factor testing taxonomy JSON.\n"
                f"- issue_type: include ALL relevant keys from {json.dumps(allowed_issues)}\n"
                "- mood: 4-5 single-word caller emotions\n"
                f"- audio_condition: subset of {json.dumps(allowed_audio)}\n"
                f"- complication: choose 4-5 CONVERSATIONAL STYLE stressors ONLY from {json.dumps(ALLOWED_STYLE_COMPLICATIONS)} "
                "(do NOT add policy conflicts like missing NIN or second issues)\n"
                "Return ONLY valid JSON: {\"issue_type\":[...],\"mood\":[...],\"audio_condition\":[...],\"complication\":[...]}."
            )
            raw = _safe_chat(llm, prompt, temperature=0.7, max_tokens=450, label=f"Taxonomy #{idx+1}")
            if not raw:
                continue
            try:
                obj = extract_json(raw)
                if isinstance(obj, dict):
                    proposals.append(obj)
            except ValueError:
                continue

        merged: dict[str, list[str]] = {
            "issue_type": [],
            "mood": [],
            "audio_condition": [],
            "complication": [],
        }
        for p in proposals:
            for iss in p.get("issue_type", []) or []:
                s = str(iss).strip().lower()
                if s in ISSUE_CATALOG and s not in merged["issue_type"]:
                    merged["issue_type"].append(s)
            for m in p.get("mood", []) or []:
                s = str(m).strip().lower().split()[0]
                if s.isalpha() and s not in merged["mood"]:
                    merged["mood"].append(s)
            for a in p.get("audio_condition", []) or []:
                s = str(a).strip().lower()
                if s in allowed_audio and s not in merged["audio_condition"]:
                    merged["audio_condition"].append(s)
            for c in p.get("complication", []) or []:
                s = str(c).strip().lower().replace(" ", "_")
                if s in ALLOWED_STYLE_COMPLICATIONS and s not in merged["complication"]:
                    merged["complication"].append(s)

        brief_low = brief.lower()
        for issue_key, meta in ISSUE_CATALOG.items():
            if any(kw in brief_low for kw in meta.get("keywords", ())):
                if issue_key not in merged["issue_type"]:
                    merged["issue_type"].append(issue_key)

        for key, defaults in DEFAULT_TAXONOMY_TREE.items():
            if len(merged[key]) < 3:
                for val in defaults:
                    if val not in merged[key]:
                        merged[key].append(val)
            merged[key] = merged[key][:6]

        return merged

    # ------------------------------------------------------------------
    # Algorithm 2: Taxonomic Sampling & Complexification + SQLite Sync
    # ------------------------------------------------------------------
    def sample_and_complexify(
        self,
        brief: str,
        taxonomy: dict[str, list[str]],
        db: DatabaseZ,
        llm: Any,
        n_scenarios: int = 5,
        seed: int = 42,
    ) -> list[ScenarioSpec]:
        """Stratified-sample across all taxonomy issues, complexify callers, and sync SQLite Database Z."""
        rng = random.Random(seed)
        issues = taxonomy.get("issue_type") or DEFAULT_TAXONOMY_TREE["issue_type"]
        moods = taxonomy.get("mood") or DEFAULT_TAXONOMY_TREE["mood"]
        audios = taxonomy.get("audio_condition") or DEFAULT_TAXONOMY_TREE["audio_condition"]
        complications = taxonomy.get("complication") or DEFAULT_TAXONOMY_TREE["complication"]

        sampled_paths: list[dict[str, Any]] = []
        for idx in range(n_scenarios):
            issue_key = issues[idx % len(issues)]
            meta = ISSUE_CATALOG[issue_key]
            if issue_key == "sim_swap_fraud" and "panicked" in moods:
                mood = "panicked"
            else:
                mood = moods[(idx * 2 + rng.randint(0, 1)) % len(moods)]
            audio_cond = audios[idx % len(audios)]
            comp = complications[idx % len(complications)]
            snr_db = (
                20.0
                if audio_cond == "clean"
                else round(rng.uniform(12.5, 16.5), 1)
            )
            sampled_paths.append(
                {
                    "slot": idx + 1,
                    "issue_type": issue_key,
                    "issue_label": meta["label"],
                    "domain": meta["domain"],
                    "mood": mood,
                    "audio_condition": audio_cond,
                    "snr_db": snr_db,
                    "complication": comp,
                    "expect_record_exists": meta["expect_record_exists"],
                    "expected_outcome": meta["expected_outcome"],
                }
            )

        compact_slots = [
            f"{s['slot']}. issue={s['issue_type']}, mood={s['mood']}, speaking_style={s['complication']}"
            for s in sampled_paths
        ]
        gen_prompt = (
            "Generate realistic Nigerian telecom subscriber personas as a JSON array.\n"
            f"Brief: {brief}\n"
            "Slots:\n" + "\n".join(compact_slots) + "\n\n"
            "STRICT RULE: Each persona's `issue` MUST focus ONLY on its assigned `issue` type (never mix two policies like NIN bar + roaming!).\n"
            f"Return ONLY a JSON array of {len(sampled_paths)} objects with keys: "
            "full_name, phone (11 digits starting 0803/0812/0903/0806), nin (11 digits if nin_bar else ''), "
            "amount_ngn (int), plan (str), issue (1 concise sentence matching ONLY that slot's issue_type and amount_ngn), "
            "complication_note (short speaking-style cue like 'mix light Nigerian Pidgin' or empty string if 'none')."
        )
        raw = _safe_chat(llm, gen_prompt, temperature=0.7, max_tokens=1200, label="Sample & Complexify")
        generated: list[dict[str, Any]] = []
        if raw:
            try:
                parsed = extract_json(raw)
                if isinstance(parsed, list):
                    generated = [x for x in parsed if isinstance(x, dict)]
            except ValueError:
                generated = []

        fallback_names = [
            "Chinedu Okafor",
            "Amina Bello",
            "Segun Adeyemi",
            "Ngozi Eze",
            "Ibrahim Musa",
            "Funke Balogun",
            "Emeka Nwosu",
            "Zainab Suleiman",
        ]
        used_phones: set[str] = set()
        specs: list[ScenarioSpec] = []

        for idx, slot in enumerate(sampled_paths):
            src = generated[idx] if idx < len(generated) else {}
            issue_key = slot["issue_type"]
            meta = ISSUE_CATALOG[issue_key]

            full_name = str(src.get("full_name") or fallback_names[idx % len(fallback_names)]).strip()
            phone = normalize_phone(src.get("phone") or "")
            if len(phone) != 11 or not phone.startswith("0") or phone in used_phones:
                prefix = rng.choice(("0803", "0812", "0903", "0806", "0809"))
                phone = prefix + f"{rng.randint(1000000, 9999999)}"
            used_phones.add(phone)

            nin = normalize_nin(src.get("nin") or "")
            if issue_key == "nin_bar" and len(nin) != 11:
                nin = "".join(str(rng.randint(1, 9)) for _ in range(11))

            amount_ngn = int(src.get("amount_ngn") or meta["default_amount"])
            plan = str(src.get("plan") or meta["default_plan"]).strip()
            comp_note = str(src.get("complication_note") or "").strip()
            if slot["complication"] == "none":
                comp_note = ""

            default_issues = {
                "failed_data_bundle": f"You bought a ₦{amount_ngn:,} {plan or 'monthly data bundle'} 30 minutes ago, airtime was deducted, and you got zero data.",
                "roaming_overcharge": f"You were wrongly charged ₦{amount_ngn:,} for a {plan or 'roaming data pass'} that failed to activate while traveling.",
                "nin_bar": "Your outgoing calls and data were suddenly barred this morning because your NIN is not linked, and you need your line restored.",
                "sim_swap_fraud": "Your phone suddenly lost network signal and you just got bank OTP alerts—someone is doing an unauthorized SIM swap on your line!",
                "missing_record": f"Your ₦{amount_ngn:,} data bundle failed after airtime deduction and you urgently need it resolved.",
            }
            issue_text = str(src.get("issue") or default_issues[issue_key]).strip()

            if slot["expect_record_exists"]:
                txns: list[dict[str, Any]] = []
                if issue_key in ("failed_data_bundle", "roaming_overcharge"):
                    txns.append(
                        {
                            "ref_id": f"NTX-{rng.randint(10000, 99999)}",
                            "type": "roaming_bundle" if issue_key == "roaming_overcharge" else "data_bundle_purchase",
                            "plan": plan or meta["default_plan"],
                            "amount_ngn": amount_ngn,
                            "status": "FAILED_DEBIT_PENDING_REVERSAL",
                            "timestamp": "Today 11:20 AM",
                        }
                    )
                db.upsert(
                    SubscriberRecord(
                        phone=phone,
                        full_name=full_name,
                        nin_linked=(issue_key != "nin_bar"),
                        airtime_balance_ngn=rng.randint(150, 1200),
                        data_balance_mb=0 if issue_key == "nin_bar" else rng.randint(0, 35),
                        recent_transactions=txns,
                        sim_status="BARRED_NIN" if issue_key == "nin_bar" else "ACTIVE",
                    )
                )
            else:
                db.delete(phone)

            card = SubscriberCard(
                call_id=f"simula_{idx+1:02d}_{issue_key}_{slot['mood']}",
                full_name=full_name,
                phone=phone,
                mood_word=slot["mood"],
                issue=issue_text,
                audio_condition=slot["audio_condition"],
                snr_db=slot["snr_db"],
                issue_type=issue_key,
                nin=nin,
                complication=comp_note,
            )
            tax_path = (
                f"{slot['domain']} > {slot['issue_label']} > "
                f"{slot['mood'].title()} > {slot['audio_condition']} > {slot['complication']}"
            )
            specs.append(
                ScenarioSpec(
                    card=card,
                    expect_record_exists=slot["expect_record_exists"],
                    expected_outcome=slot["expected_outcome"],
                    complexity="medium",
                    taxonomy_path=tax_path,
                    issue_type=issue_key,
                    elo_rating=1500.0,
                )
            )

        return specs

    # ------------------------------------------------------------------
    # Algorithm 3: Calibrated Complexity (Pairwise Elo Rating)
    # ------------------------------------------------------------------
    def rate_scenarios_elo(
        self,
        specs: list[ScenarioSpec],
        llm: Any,
        k_factor: float = 32.0,
        seed: int = 42,
    ) -> list[dict[str, Any]]:
        """Run pairwise difficulty comparisons to assign calibrated Elo ratings (Easy / Medium / Hard)."""
        n = len(specs)
        if n <= 1:
            return [
                {"call_id": s.card.call_id, "elo": 1500.0, "tier": "medium"}
                for s in specs
            ]

        ratings = {s.card.call_id: 1500.0 for s in specs}
        pairs: list[tuple[int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j))

        rng = random.Random(seed)
        if len(pairs) > 8:
            pairs = rng.sample(pairs, 8)

        pair_lines = []
        for p_idx, (i, j) in enumerate(pairs):
            a, b = specs[i], specs[j]
            pair_lines.append(
                f"{p_idx}: A=({a.issue_type}, {a.card.mood_word}, snr={a.card.snr_db}dB, style={a.card.complication or 'none'}) "
                f"vs B=({b.issue_type}, {b.card.mood_word}, snr={b.card.snr_db}dB, style={b.card.complication or 'none'})"
            )

        elo_prompt = (
            "For each pair, pick whether A or B is HARDER for a telecom voice AI "
            "(fraud/missing-record/NIN-bar + low SNR + complications are harder).\n"
            + "\n".join(pair_lines)
            + '\nReply ONLY compact JSON array, no explanation: [{"pair_id":0,"harder":"A"},...]'
        )
        raw = _safe_chat(llm, elo_prompt, temperature=0.1, max_tokens=300, label="Elo Complexity Judge")

        judgments: dict[int, str] = {}
        if raw:
            try:
                parsed = extract_json(raw)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, dict) and "pair_id" in item:
                            judgments[int(item["pair_id"])] = str(item.get("harder", "A")).strip().upper()
            except ValueError:
                pass

        issue_weight = {
            "sim_swap_fraud": 5.0,
            "missing_record": 4.5,
            "nin_bar": 4.0,
            "roaming_overcharge": 2.5,
            "failed_data_bundle": 2.0,
        }

        for p_idx, (i, j) in enumerate(pairs):
            a_id = specs[i].card.call_id
            b_id = specs[j].card.call_id
            ra, rb = ratings[a_id], ratings[b_id]
            ea = 1.0 / (1.0 + math.pow(10.0, (rb - ra) / 400.0))
            eb = 1.0 - ea

            winner = judgments.get(p_idx)
            if winner not in ("A", "B"):
                score_a = (
                    issue_weight.get(specs[i].issue_type, 2.0)
                    + (20.0 - specs[i].card.snr_db) * 0.4
                    + (2.5 if specs[i].card.complication else 0.0)
                )
                score_b = (
                    issue_weight.get(specs[j].issue_type, 2.0)
                    + (20.0 - specs[j].card.snr_db) * 0.4
                    + (2.5 if specs[j].card.complication else 0.0)
                )
                winner = "A" if score_a >= score_b else "B"

            sa, sb = (1.0, 0.0) if winner == "A" else (0.0, 1.0)
            ratings[a_id] = round(ra + k_factor * (sa - ea), 1)
            ratings[b_id] = round(rb + k_factor * (sb - eb), 1)

        sorted_vals = sorted(ratings.values())
        low_cut = sorted_vals[len(sorted_vals) // 3]
        high_cut = sorted_vals[(2 * len(sorted_vals)) // 3]

        leaderboard = []
        for s in specs:
            elo = ratings[s.card.call_id]
            s.elo_rating = elo
            if elo >= high_cut and elo > 1500.0:
                s.complexity = "hard"
            elif elo <= low_cut and elo < 1500.0:
                s.complexity = "easy"
            else:
                s.complexity = "medium"
            leaderboard.append(
                {
                    "call_id": s.card.call_id,
                    "issue_type": s.issue_type,
                    "elo": elo,
                    "tier": s.complexity,
                    "taxonomy_path": s.taxonomy_path,
                }
            )
        leaderboard.sort(key=lambda x: x["elo"], reverse=True)
        return leaderboard

    # ------------------------------------------------------------------
    # Taxonomic Coverage & Blind-Spot Analysis
    # ------------------------------------------------------------------
    @staticmethod
    def compute_coverage(
        taxonomy: dict[str, list[str]],
        results: list[tuple[ScenarioSpec, TelecomCallOutcome, TelecomCriticReport]],
    ) -> dict[str, Any]:
        """Compute branch coverage %, pass rate per issue branch, and untested blind spots."""
        tested_values: dict[str, set[str]] = {
            "issue_type": set(),
            "mood": set(),
            "audio_condition": set(),
            "complication": set(),
        }
        issue_stats: dict[str, dict[str, Any]] = {}

        for spec, outcome, rep in results:
            tested_values["issue_type"].add(spec.issue_type)
            tested_values["mood"].add(spec.card.mood_word)
            tested_values["audio_condition"].add(spec.card.audio_condition)
            comp_tag = spec.taxonomy_path.split(" > ")[-1].strip() if " > " in spec.taxonomy_path else "none"
            tested_values["complication"].add(comp_tag)

            bucket = issue_stats.setdefault(
                spec.issue_type,
                {"tested": 0, "passed": 0, "failed": 0, "scores": [], "elos": []},
            )
            bucket["tested"] += 1
            if rep.verdict in ("PASS", "PASS_WITH_WARNINGS"):
                bucket["passed"] += 1
            else:
                bucket["failed"] += 1
            bucket["scores"].append(rep.score)
            bucket["elos"].append(spec.elo_rating)

        factor_coverage = {}
        blind_spots: list[str] = []
        for factor, all_nodes in taxonomy.items():
            total = max(1, len(all_nodes))
            hit = [n for n in all_nodes if n in tested_values.get(factor, set())]
            missed = [n for n in all_nodes if n not in tested_values.get(factor, set())]
            factor_coverage[factor] = {
                "covered": len(hit),
                "total": len(all_nodes),
                "pct": round(100.0 * len(hit) / total, 1),
                "missed": missed,
            }
            for m in missed:
                blind_spots.append(f"{factor}: {m}")

        branch_breakdown = []
        for issue_key, st in issue_stats.items():
            branch_breakdown.append(
                {
                    "issue_type": issue_key,
                    "label": ISSUE_CATALOG.get(issue_key, {}).get("label", issue_key),
                    "tested": st["tested"],
                    "pass_rate_pct": round(100.0 * st["passed"] / max(1, st["tested"]), 1),
                    "avg_score": round(sum(st["scores"]) / max(1, len(st["scores"])), 1),
                    "avg_elo": round(sum(st["elos"]) / max(1, len(st["elos"])), 1),
                }
            )

        overall_pct = round(
            sum(v["pct"] for v in factor_coverage.values()) / max(1, len(factor_coverage)), 1
        )
        return {
            "overall_coverage_pct": overall_pct,
            "factor_coverage": factor_coverage,
            "branch_breakdown": branch_breakdown,
            "blind_spots": blind_spots,
        }
