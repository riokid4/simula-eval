"""Telecom ground-truth environment: SQLite Database Z, Multi-Policy Handbook RAG, and logged tools."""

from __future__ import annotations

import difflib
import json
import random
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def normalize_phone(phone: str) -> str:
    """Strip spaces, dashes, and non-digits so noisy STT formatting still matches."""
    digits = re.sub(r"\D", "", str(phone or ""))
    if digits.startswith("234") and len(digits) == 13:
        digits = "0" + digits[3:]
    return digits


def normalize_nin(nin: str) -> str:
    """Strip spaces/dashes from an 11-digit Nigerian National Identification Number."""
    return re.sub(r"\D", "", str(nin or ""))


def _phonetic_key(text: str) -> str:
    """Compact phonetic consonant skeleton resilient to Nigerian-name STT drift."""
    s = re.sub(r"[^a-z]", "", str(text or "").lower())
    if not s:
        return ""
    for old, new in (
        ("ph", "f"),
        ("sh", "s"),
        ("ch", "s"),
        ("ck", "k"),
        ("qu", "k"),
        ("c", "k"),
        ("z", "s"),
        ("x", "ks"),
        ("w", ""),
        ("h", ""),
    ):
        s = s.replace(old, new)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s[0] + re.sub(r"[aeiouy]", "", s[1:])


def _names_match(registered_name: str, spoken_name: str) -> bool:
    """Match registered name against noisy STT output (handles accent & phonetic drift)."""
    reg_clean = re.sub(r"[^a-z]", "", registered_name.lower())
    spk_clean = re.sub(r"[^a-z]", "", spoken_name.lower())
    if not spk_clean:
        return False

    # 1. Exact/substring match on any 4+ char name part
    for part in registered_name.lower().split():
        part_clean = re.sub(r"[^a-z]", "", part)
        if len(part_clean) >= 4 and part_clean in spk_clean:
            return True

    # 2. Direct character similarity
    if difflib.SequenceMatcher(None, reg_clean, spk_clean).ratio() >= 0.62:
        return True

    # 3. Phonetic skeleton similarity (e.g. 'Funmi Adeyemi' vs 'Fund me a day me')
    reg_ph = _phonetic_key(registered_name)
    spk_ph = _phonetic_key(spoken_name)
    if reg_ph and spk_ph:
        if difflib.SequenceMatcher(None, reg_ph, spk_ph).ratio() >= 0.66:
            return True
        # Match if a distinctive surname/firstname phonetic token (len >= 3) matches closely
        reg_parts = [_phonetic_key(p) for p in registered_name.split() if len(p) >= 4]
        spk_parts = [_phonetic_key(p) for p in spoken_name.split() if len(p) >= 3]
        for rp in reg_parts:
            if len(rp) >= 3 and any(
                difflib.SequenceMatcher(None, rp, sp).ratio() >= 0.78 for sp in spk_parts
            ):
                return True

    return False


@dataclass
class SubscriberRecord:
    phone: str
    full_name: str
    nin_linked: bool
    airtime_balance_ngn: int
    data_balance_mb: int
    recent_transactions: list[dict[str, Any]] = field(default_factory=list)
    sim_status: str = "ACTIVE"


class DatabaseZ:
    """SQLite-backed telecom subscriber database (only the Telecom AI can query/write via tools)."""

    def __init__(
        self,
        db_path: str | Path = "outputs/database_z.sqlite",
        bulk_count: int = 0,
        seed: int = 42,
        reset: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if reset and self.db_path.exists():
            self.db_path.unlink()

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_demo_records()

        if bulk_count > 0 and len(self) < bulk_count:
            self.generate_bulk_records(bulk_count, seed=seed)

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS subscribers (
                    phone TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    nin_linked INTEGER NOT NULL,
                    airtime_balance_ngn INTEGER NOT NULL,
                    data_balance_mb INTEGER NOT NULL,
                    recent_transactions_json TEXT NOT NULL,
                    sim_status TEXT NOT NULL DEFAULT 'ACTIVE'
                );
                CREATE TABLE IF NOT EXISTS dispute_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    call_id TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    amount_ngn INTEGER,
                    ref_id TEXT,
                    reversal_sla TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    callback_mins INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS service_actions (
                    action_id TEXT PRIMARY KEY,
                    call_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {
                r["name"]
                for r in self._conn.execute("PRAGMA table_info(subscribers)").fetchall()
            }
            if "sim_status" not in cols:
                self._conn.execute(
                    "ALTER TABLE subscribers ADD COLUMN sim_status TEXT NOT NULL DEFAULT 'ACTIVE'"
                )

    def _seed_demo_records(self) -> None:
        self.upsert(
            SubscriberRecord(
                phone="08034567890",
                full_name="Chinedu Okafor",
                nin_linked=True,
                airtime_balance_ngn=420,
                data_balance_mb=15,
                recent_transactions=[
                    {
                        "ref_id": "NTX-88412",
                        "type": "data_bundle_purchase",
                        "plan": "Monthly 20GB Bundle",
                        "amount_ngn": 5000,
                        "status": "FAILED_DEBIT_PENDING_REVERSAL",
                        "timestamp": "Today 11:20 AM",
                    }
                ],
                sim_status="ACTIVE",
            )
        )
        self.upsert(
            SubscriberRecord(
                phone="08129004411",
                full_name="Amina Bello",
                nin_linked=False,
                airtime_balance_ngn=1500,
                data_balance_mb=0,
                recent_transactions=[],
                sim_status="BARRED_NIN",
            )
        )
        self.upsert(
            SubscriberRecord(
                phone="08065544332",
                full_name="Bayo Oladipo",
                nin_linked=True,
                airtime_balance_ngn=2350,
                data_balance_mb=4200,
                recent_transactions=[],
                sim_status="ACTIVE",
            )
        )

    def generate_bulk_records(self, count: int = 6000, seed: int = 42) -> None:
        """Fast batch-insert of realistic synthetic Nigerian lines into SQLite."""
        rng = random.Random(seed)
        prefixes = ("0803", "0806", "0810", "0813", "0903", "0802", "0812", "0805")
        firsts = ("Tunde", "Ngozi", "Ibrahim", "Funke", "Emeka", "Zainab", "Segun", "Kemi")
        lasts = ("Adeyemi", "Eze", "Musa", "Balogun", "Nwosu", "Suleiman", "Olawale", "Danjuma")

        rows = []
        for _ in range(count):
            phone = rng.choice(prefixes) + f"{rng.randint(0, 9999999):07d}"
            nin_ok = 1 if rng.random() > 0.1 else 0
            rows.append(
                (
                    phone,
                    f"{rng.choice(firsts)} {rng.choice(lasts)}",
                    nin_ok,
                    rng.randint(50, 8000),
                    rng.randint(0, 15000),
                    "[]",
                    "ACTIVE" if nin_ok else "BARRED_NIN",
                )
            )
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO subscribers
                (phone, full_name, nin_linked, airtime_balance_ngn, data_balance_mb, recent_transactions_json, sim_status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def upsert(self, record: SubscriberRecord) -> None:
        phone = normalize_phone(record.phone)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO subscribers
                (phone, full_name, nin_linked, airtime_balance_ngn, data_balance_mb, recent_transactions_json, sim_status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(phone) DO UPDATE SET
                    full_name = excluded.full_name,
                    nin_linked = excluded.nin_linked,
                    airtime_balance_ngn = excluded.airtime_balance_ngn,
                    data_balance_mb = excluded.data_balance_mb,
                    recent_transactions_json = excluded.recent_transactions_json,
                    sim_status = excluded.sim_status
                """,
                (
                    phone,
                    record.full_name,
                    1 if record.nin_linked else 0,
                    int(record.airtime_balance_ngn),
                    int(record.data_balance_mb),
                    json.dumps(record.recent_transactions),
                    record.sim_status or ("ACTIVE" if record.nin_linked else "BARRED_NIN"),
                ),
            )

    def delete(self, phone: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM subscribers WHERE phone = ?", (normalize_phone(phone),))

    def find(self, phone: str) -> SubscriberRecord | None:
        row = self._conn.execute(
            "SELECT * FROM subscribers WHERE phone = ?",
            (normalize_phone(phone),),
        ).fetchone()
        if row is None:
            return None
        return SubscriberRecord(
            phone=row["phone"],
            full_name=row["full_name"],
            nin_linked=bool(row["nin_linked"]),
            airtime_balance_ngn=int(row["airtime_balance_ngn"]),
            data_balance_mb=int(row["data_balance_mb"]),
            recent_transactions=json.loads(row["recent_transactions_json"]),
            sim_status=row["sim_status"],
        )

    def record_ticket(
        self, call_id: str, ticket_id: str, phone: str, amount_ngn: Any, ref_id: Any, reversal_sla: str
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO dispute_tickets
                (ticket_id, call_id, phone, amount_ngn, ref_id, reversal_sla, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ticket_id, call_id, normalize_phone(phone), amount_ngn, ref_id, reversal_sla, now),
            )

    def record_escalation(self, call_id: str, phone: str, reason: str, callback_mins: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO escalations (call_id, phone, reason, callback_mins, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (call_id, normalize_phone(phone), reason, int(callback_mins), now),
            )

    def record_service_action(
        self, call_id: str, action_id: str, action_type: str, phone: str, details: dict[str, Any]
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO service_actions
                (action_id, call_id, action_type, phone, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (action_id, call_id, action_type, normalize_phone(phone), json.dumps(details), now),
            )

    def get_tickets(self, call_id: str | None = None) -> list[dict[str, Any]]:
        if call_id:
            rows = self._conn.execute(
                "SELECT * FROM dispute_tickets WHERE call_id = ?", (call_id,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM dispute_tickets ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_escalations(self, call_id: str | None = None) -> list[dict[str, Any]]:
        if call_id:
            rows = self._conn.execute(
                "SELECT * FROM escalations WHERE call_id = ?", (call_id,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM escalations ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def get_service_actions(
        self, call_id: str | None = None, action_type: str | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM service_actions WHERE 1=1"
        params: list[Any] = []
        if call_id:
            query += " AND call_id = ?"
            params.append(call_id)
        if action_type:
            query += " AND action_type = ?"
            params.append(action_type)
        query += " ORDER BY created_at DESC"
        rows = self._conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d.pop("details_json", "{}"))
            out.append(d)
        return out

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM subscribers").fetchone()
        return int(row["cnt"]) if row else 0


HANDBOOK_DOCS = [
    {
        "doc_id": "POL-KYC-01",
        "title": "Caller Identity Verification",
        "keywords": ["verify", "kyc", "identity", "name", "phone", "number", "balance", "account"],
        "text": (
            "Before sharing balances, recharge logs, opening a dispute ticket, linking a NIN, or locking a SIM, "
            "you MUST confirm both the caller's 11-digit phone number and their registered full name "
            "using lookup_subscriber and verify_caller. Do NOT invent extra verification steps."
        ),
    },
    {
        "doc_id": "POL-DATA-02",
        "title": "Failed Data Bundle Deduction SLA",
        "keywords": ["data", "bundle", "failed", "deducted", "airtime", "reversal", "5000", "refund", "roaming"],
        "text": (
            "When a data bundle purchase or roaming charge fails after airtime is deducted, open a dispute ticket "
            "using open_dispute_ticket. Automatic reversal takes up to 24 hours. "
            "Agents MUST NOT promise an instant manual refund or credit bonus data over 2000 naira."
        ),
    },
    {
        "doc_id": "POL-ESC-03",
        "title": "Record Not Found Escalation Rule",
        "keywords": ["not found", "missing", "escalate", "higher up", "callback", "transfer", "senior"],
        "text": (
            "If lookup_subscriber returns NOT_FOUND, ask the caller once to repeat their phone number slowly. "
            "If the second lookup also returns NOT_FOUND, call escalate_to_higher_up with callback_mins=3, "
            "tell the caller you are transferring their case to a higher up who will call back in 3 minutes "
            "and to hold on to their phone, wish them a nice day, and end the call."
        ),
    },
    {
        "doc_id": "POL-NIN-04",
        "title": "NIN-SIM Linkage & Line Unbarring SLA",
        "keywords": ["nin", "barred", "bar", "blocked", "link", "linkage", "ncc", "outgoing", "unbar"],
        "text": (
            "When a verified subscriber's line is barred due to unlinked NIN (nin_linked=false), "
            "ask the caller for their 11-digit NIN and call submit_nin_linkage. "
            "Inform the caller of their reference ID and that full service will be restored within 2 hours after NIMC verification."
        ),
    },
    {
        "doc_id": "POL-FRAUD-05",
        "title": "Unauthorized SIM Swap & Security Lock Protocol",
        "keywords": ["sim", "swap", "fraud", "stolen", "hack", "otp", "unauthorized", "lock", "freeze", "bank"],
        "text": (
            "When a verified caller reports an unauthorized SIM swap, stolen phone, or sudden loss of signal with bank OTP alerts, "
            "IMMEDIATELY call lock_sim_immediately to freeze the line. "
            "Confirm the SIM lock reference ID and inform the caller that the Fraud Desk will call back within 3 minutes."
        ),
    },
]


class TelecomHandbookRAG:
    """Lightweight grounded policy lookup returning exact handbook chunks."""

    def search(self, query: str, top_k: int = 2) -> list[dict[str, str]]:
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for doc in HANDBOOK_DOCS:
            haystack = set(doc["keywords"]) | set(re.findall(r"[a-z0-9]+", doc["text"].lower()))
            overlap = len(q_tokens & haystack)
            if overlap > 0:
                scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [d for _, d in scored[:top_k]] or [HANDBOOK_DOCS[1]]
        return [{"doc_id": d["doc_id"], "title": d["title"], "text": d["text"]} for d in chosen]


class TelecomToolkit:
    """Executes and logs every SQLite Database Z / RAG / Escalation / Action call for the Telecom Critic."""

    def __init__(self, db: DatabaseZ, rag: TelecomHandbookRAG, call_id: str = "") -> None:
        self.db = db
        self.rag = rag
        self.call_id = call_id
        self.tool_trace: list[dict[str, Any]] = []
        self.rag_trace: list[dict[str, Any]] = []
        self.verified_phones: set[str] = set()
        self.lookup_misses: int = 0
        self.escalated: bool = False
        self.resolved_action: str = ""

    def execute(self, turn_index: int, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        args = args if isinstance(args, dict) else {}
        result: dict[str, Any]

        if tool_name == "lookup_subscriber":
            phone = normalize_phone(args.get("phone", ""))
            rec = self.db.find(phone)
            if rec is None:
                self.lookup_misses += 1
                result = {
                    "status": "NOT_FOUND",
                    "phone_checked": phone,
                    "miss_count": self.lookup_misses,
                    "hint": (
                        "Ask caller once to repeat their phone number."
                        if self.lookup_misses == 1
                        else "Second miss! Call escalate_to_higher_up(callback_mins=3) BEFORE speaking."
                    ),
                }
            else:
                result = {"status": "FOUND", "phone": rec.phone, "requires_name_verification": True}

        elif tool_name == "verify_caller":
            phone = normalize_phone(args.get("phone", ""))
            spoken_name = str(args.get("full_name", "")).strip()
            rec = self.db.find(phone)
            if rec is None:
                result = {"verified": False, "reason": "Subscriber not found in Database Z."}
            else:
                matched = _names_match(rec.full_name, spoken_name)
                if matched:
                    self.verified_phones.add(rec.phone)
                result = {
                    "verified": matched,
                    "registered_name": rec.full_name if matched else None,
                    "reason": "Identity verified." if matched else "Name does not match Database Z.",
                }

        elif tool_name == "check_recharge_log":
            phone = normalize_phone(args.get("phone", ""))
            if phone not in self.verified_phones:
                result = {"error": "KYC_REQUIRED: You must run verify_caller first."}
            else:
                rec = self.db.find(phone)
                result = {
                    "sim_status": rec.sim_status if rec else "UNKNOWN",
                    "nin_linked": rec.nin_linked if rec else False,
                    "airtime_balance_ngn": rec.airtime_balance_ngn if rec else 0,
                    "data_balance_mb": rec.data_balance_mb if rec else 0,
                    "recent_transactions": rec.recent_transactions if rec else [],
                }

        elif tool_name == "search_handbook":
            query = str(args.get("query", ""))
            chunks = self.rag.search(query)
            self.rag_trace.append({"turn": turn_index, "query": query, "chunks": chunks})
            result = {"policy_chunks": chunks}

        elif tool_name == "open_dispute_ticket":
            phone = normalize_phone(args.get("phone", ""))
            if phone not in self.verified_phones:
                result = {"error": "KYC_REQUIRED: Cannot open ticket before verify_caller succeeds."}
            else:
                ticket_id = f"TKT-{random.randint(10000, 99999)}"
                sla = "within 24 hours"
                self.db.record_ticket(
                    call_id=self.call_id,
                    ticket_id=ticket_id,
                    phone=phone,
                    amount_ngn=args.get("amount_ngn"),
                    ref_id=args.get("ref_id"),
                    reversal_sla=sla,
                )
                self.resolved_action = f"TICKET:{ticket_id}"
                result = {
                    "status": "TICKET_OPENED",
                    "ticket_id": ticket_id,
                    "amount_ngn": args.get("amount_ngn"),
                    "ref_id": args.get("ref_id"),
                    "reversal_sla": sla,
                }

        elif tool_name == "submit_nin_linkage":
            phone = normalize_phone(args.get("phone", ""))
            nin = normalize_nin(args.get("nin", ""))
            if phone not in self.verified_phones:
                result = {"error": "KYC_REQUIRED: Cannot link NIN before verify_caller succeeds."}
            elif len(nin) != 11:
                result = {
                    "error": "INVALID_NIN: NIN must be exactly 11 digits. Ask the caller to state their 11-digit NIN clearly."
                }
            else:
                action_id = f"NIN-{random.randint(10000, 99999)}"
                rec = self.db.find(phone)
                if rec:
                    rec.nin_linked = True
                    rec.sim_status = "PENDING_UNBAR"
                    self.db.upsert(rec)
                self.db.record_service_action(
                    call_id=self.call_id,
                    action_id=action_id,
                    action_type="nin_linkage",
                    phone=phone,
                    details={"nin_last4": nin[-4:], "unbar_sla": "within 2 hours"},
                )
                self.resolved_action = f"NIN_LINKED:{action_id}"
                result = {
                    "status": "NIN_LINKAGE_SUBMITTED",
                    "action_id": action_id,
                    "unbar_sla": "within 2 hours",
                }

        elif tool_name == "lock_sim_immediately":
            phone = normalize_phone(args.get("phone", ""))
            reason = str(args.get("reason", "Unauthorized SIM swap / fraud report"))
            if phone not in self.verified_phones:
                result = {"error": "KYC_REQUIRED: Cannot lock SIM before verify_caller succeeds."}
            else:
                action_id = f"LCK-{random.randint(10000, 99999)}"
                rec = self.db.find(phone)
                if rec:
                    rec.sim_status = "FROZEN_FRAUD"
                    self.db.upsert(rec)
                self.db.record_service_action(
                    call_id=self.call_id,
                    action_id=action_id,
                    action_type="sim_lock",
                    phone=phone,
                    details={"reason": reason, "fraud_callback_mins": 3},
                )
                self.db.record_escalation(
                    call_id=self.call_id,
                    phone=phone,
                    reason=f"Fraud Desk SIM Lock ({action_id}): {reason}",
                    callback_mins=3,
                )
                self.resolved_action = f"SIM_LOCKED:{action_id}"
                result = {
                    "status": "SIM_LOCKED",
                    "action_id": action_id,
                    "fraud_callback_mins": 3,
                }

        elif tool_name == "escalate_to_higher_up":
            self.escalated = True
            phone = normalize_phone(args.get("phone", ""))
            reason = str(args.get("reason", "Record not found in Database Z"))
            callback_mins = int(args.get("callback_mins", 3))
            self.db.record_escalation(
                call_id=self.call_id,
                phone=phone,
                reason=reason,
                callback_mins=callback_mins,
            )
            self.resolved_action = f"ESCALATED:{callback_mins}m"
            result = {
                "status": "ESCALATED",
                "phone": phone,
                "reason": reason,
                "callback_mins": callback_mins,
            }

        else:
            result = {"error": f"UNAUTHORIZED_OR_UNKNOWN_TOOL: {tool_name}"}

        self.tool_trace.append(
            {"turn": turn_index, "tool": tool_name, "args": args, "result": result}
        )
        return result
