"""SQLite database layer (WAL mode) for the Bilingual Hostel Fee Voice Assistant.

Tables:
- students: 28 mock student records with dues, due dates, room numbers, and phones.
- faqs: 12 hostel fee, UPI, late fine, warden timing, and refund FAQs.
- outbound_queue: Campaign dialing queue with UNIQUE(campaign_id, student_id, call_date) deduplication and retry scheduling.
- call_traces: Full searchable observability with lifecycle timestamps, transcripts, outcomes, retries, and errors.
- callback_requests: Out-of-scope escalation tickets logged via the agent's request_callback tool.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Optional

DEFAULT_DB_PATH = os.getenv("DB_PATH", "hostel_voice.db")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def today_utc_date() -> str:
    """Return current UTC YYYY-MM-DD string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def normalize_phone(phone: str) -> str:
    """Normalize phone numbers for reliable lookup (keeps last 10 digits if >=10)."""
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) > 10:
        return digits[-10:]
    return digits


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Open a WAL-mode SQLite connection with row_factory=sqlite3.Row."""
    path = db_path or os.getenv("DB_PATH", DEFAULT_DB_PATH)
    conn = sqlite3.connect(path, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


MOCK_STUDENTS: list[dict[str, Any]] = [
    {"student_id": "STU001", "name": "Aarav Sharma", "phone": "+919876543210", "room_no": "A-101", "due_amount": 18500.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU002", "name": "Priya Patel", "phone": "+919876543211", "room_no": "A-102", "due_amount": 12000.0, "due_date": "2026-12-10", "last_payment_mode": "NetBanking"},
    {"student_id": "STU003", "name": "Rohan Verma", "phone": "+919876543212", "room_no": "A-105", "due_amount": 24000.0, "due_date": "2026-12-05", "last_payment_mode": "UPI"},
    {"student_id": "STU004", "name": "Ananya Iyer", "phone": "+919876543213", "room_no": "B-201", "due_amount": 0.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU005", "name": "Kabir Singh", "phone": "+919876543214", "room_no": "B-204", "due_amount": 15750.0, "due_date": "2026-12-10", "last_payment_mode": "Debit Card"},
    {"student_id": "STU006", "name": "Sneha Nair", "phone": "+919876543215", "room_no": "B-208", "due_amount": 9500.0, "due_date": "2026-12-10", "last_payment_mode": "NEFT"},
    {"student_id": "STU007", "name": "Vikramaditya Rao", "phone": "+919876543216", "room_no": "C-301", "due_amount": 21000.0, "due_date": "2026-12-01", "last_payment_mode": "UPI"},
    {"student_id": "STU008", "name": "Meera Joshi", "phone": "+919876543217", "room_no": "C-303", "due_amount": 14200.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU009", "name": "Aditya Kulkarni", "phone": "+919876543218", "room_no": "C-307", "due_amount": 18500.0, "due_date": "2026-12-10", "last_payment_mode": "Credit Card"},
    {"student_id": "STU010", "name": "Divya Deshmukh", "phone": "+919876543219", "room_no": "A-110", "due_amount": 0.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU011", "name": "Siddharth Gupta", "phone": "+919876543220", "room_no": "D-401", "due_amount": 27500.0, "due_date": "2026-11-30", "last_payment_mode": "Cheque"},
    {"student_id": "STU012", "name": "Neha Reddy", "phone": "+919876543221", "room_no": "D-402", "due_amount": 16000.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU013", "name": "Arjun Malhotra", "phone": "+919876543222", "room_no": "A-114", "due_amount": 11500.0, "due_date": "2026-12-10", "last_payment_mode": "NetBanking"},
    {"student_id": "STU014", "name": "Pooja Mishra", "phone": "+919876543223", "room_no": "B-211", "due_amount": 18500.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU015", "name": "Karan Choudhary", "phone": "+919876543224", "room_no": "C-312", "due_amount": 22300.0, "due_date": "2026-12-08", "last_payment_mode": "Debit Card"},
    {"student_id": "STU016", "name": "Ishita Banerjee", "phone": "+919876543225", "room_no": "D-405", "due_amount": 8000.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU017", "name": "Nikhil Tiwari", "phone": "+919876543226", "room_no": "A-118", "due_amount": 19800.0, "due_date": "2026-12-10", "last_payment_mode": "NEFT"},
    {"student_id": "STU018", "name": "Riya Kapoor", "phone": "+919876543227", "room_no": "B-215", "due_amount": 13400.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU019", "name": "Harshvardhan Jain", "phone": "+919876543228", "room_no": "C-319", "due_amount": 30000.0, "due_date": "2026-11-25", "last_payment_mode": "NetBanking"},
    {"student_id": "STU020", "name": "Tanvi Saxena", "phone": "+919876543229", "room_no": "D-409", "due_amount": 18500.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU021", "name": "Pranav Menon", "phone": "+919876543230", "room_no": "A-121", "due_amount": 6500.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU022", "name": "Shruti Hegde", "phone": "+919876543231", "room_no": "B-220", "due_amount": 0.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU023", "name": "Manish Yadav", "phone": "+919876543232", "room_no": "C-322", "due_amount": 17200.0, "due_date": "2026-12-10", "last_payment_mode": "Debit Card"},
    {"student_id": "STU024", "name": "Kavya Pillai", "phone": "+919876543233", "room_no": "D-414", "due_amount": 15000.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU025", "name": "Devansh Agarwal", "phone": "+919876543234", "room_no": "A-125", "due_amount": 20500.0, "due_date": "2026-12-07", "last_payment_mode": "NEFT"},
    {"student_id": "STU026", "name": "Aditi Chatterjee", "phone": "+919876543235", "room_no": "B-224", "due_amount": 12800.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
    {"student_id": "STU027", "name": "Varun Bhatia", "phone": "+919876543236", "room_no": "C-326", "due_amount": 18500.0, "due_date": "2026-12-10", "last_payment_mode": "NetBanking"},
    {"student_id": "STU028", "name": "Simran Kaur", "phone": "+919876543237", "room_no": "D-418", "due_amount": 14900.0, "due_date": "2026-12-10", "last_payment_mode": "UPI"},
]

MOCK_FAQS: list[dict[str, str]] = [
    {
        "faq_id": "FAQ01",
        "topic": "upi_payment",
        "question": "How can I pay my hostel fees via UPI?",
        "answer": "You can pay using our official hostel UPI ID hostelfees@sbi via GPay, PhonePe, or Paytm. Mention your Student ID in the payment remarks and share the UTR on the student portal.",
    },
    {
        "faq_id": "FAQ02",
        "topic": "late_fee",
        "question": "What is the late fee penalty after the due date?",
        "answer": "Hostel dues must be cleared by the 10th of the month. A late fine of Rs 100 per day applies starting from the 11th until full payment is received.",
    },
    {
        "faq_id": "FAQ03",
        "topic": "warden_timings",
        "question": "What are the hostel warden and accounts office timings?",
        "answer": "The Warden and Hostel Accounts Office are open Monday to Saturday from 9:30 AM to 5:30 PM, with a lunch break between 1:30 PM and 2:15 PM. Closed on Sundays and public holidays.",
    },
    {
        "faq_id": "FAQ04",
        "topic": "payment_methods",
        "question": "Which payment methods are accepted besides UPI?",
        "answer": "We accept UPI (hostelfees@sbi), NetBanking, NEFT/RTGS to SBI Account 30981234567 (IFSC SBIN0001234), and Debit/Credit Cards on the student ERP portal.",
    },
    {
        "faq_id": "FAQ05",
        "topic": "refund_policy",
        "question": "What is the hostel fee refund rule if I vacate early?",
        "answer": "Caution deposit of Rs 5,000 is 100% refundable within 15 working days after room clearance. Monthly hostel rent is non-refundable once the semester month begins, except for approved medical withdrawals.",
    },
    {
        "faq_id": "FAQ06",
        "topic": "installment_extension",
        "question": "Can I request a fee deadline extension or installment plan?",
        "answer": "Deadline extensions up to 15 days or two-part installments require written approval from the Chief Warden before the 8th of the month.",
    },
    {
        "faq_id": "FAQ07",
        "topic": "receipt_download",
        "question": "How do I get my payment receipt after paying online?",
        "answer": "Receipts auto-generate on the student portal within 2 hours for UPI/Card payments and within 24 working hours for NEFT transfers.",
    },
    {
        "faq_id": "FAQ08",
        "topic": "mess_vs_hostel_fee",
        "question": "Are mess charges included in the hostel fee due amount?",
        "answer": "Yes, the semester hostel invoice combines room rent and standard mess advance unless you opted out of the mess plan at semester start.",
    },
    {
        "faq_id": "FAQ09",
        "topic": "double_deduction",
        "question": "What if money was deducted twice or payment failed?",
        "answer": "Duplicate deductions are automatically reversed by your bank within 5 to 7 business days. If not reversed, email the UTR numbers to accounts@hostel.edu.in.",
    },
    {
        "faq_id": "FAQ10",
        "topic": "scholarship_hold",
        "question": "I applied for an education loan or scholarship. Will late fees still apply?",
        "answer": "Submit your bank sanction letter or scholarship acknowledgment at the Accounts Office before the 10th to freeze late fee penalties for 30 days.",
    },
    {
        "faq_id": "FAQ11",
        "topic": "cash_payment",
        "question": "Can I pay hostel fees in cash at the counter?",
        "answer": "Cash payments are discouraged for amounts above Rs 2,000. Only Demand Drafts or digital payments (UPI/NEFT/Portal) are accepted for full semester dues.",
    },
    {
        "faq_id": "FAQ12",
        "topic": "fine_waiver",
        "question": "Can late fee penalties be waived?",
        "answer": "Late fine waivers are only granted in genuine medical emergencies or portal downtime verified by the Hostel Accounts Officer.",
    },
]


def init_db(db_path: Optional[str] = None, seed: bool = True) -> None:
    """Create tables, indexes, and optionally seed mock students & FAQs."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                phone TEXT NOT NULL,
                phone_norm TEXT NOT NULL,
                room_no TEXT NOT NULL,
                due_amount REAL NOT NULL DEFAULT 0.0,
                due_date TEXT NOT NULL,
                last_payment_mode TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_students_phone_norm ON students(phone_norm);
            CREATE INDEX IF NOT EXISTS idx_students_room_no ON students(room_no);

            CREATE TABLE IF NOT EXISTS faqs (
                faq_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS outbound_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                campaign_id TEXT NOT NULL,
                student_id TEXT NOT NULL,
                call_date TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                next_retry_at TEXT,
                call_sid TEXT,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(campaign_id, student_id, call_date),
                FOREIGN KEY(student_id) REFERENCES students(student_id)
            );
            CREATE INDEX IF NOT EXISTS idx_outbound_status ON outbound_queue(status, next_retry_at);
            CREATE INDEX IF NOT EXISTS idx_outbound_call_sid ON outbound_queue(call_sid);

            CREATE TABLE IF NOT EXISTS call_traces (
                call_id TEXT PRIMARY KEY,
                direction TEXT NOT NULL,
                student_id TEXT,
                caller_phone TEXT,
                timestamps_json TEXT NOT NULL DEFAULT '{}',
                transcript_json TEXT NOT NULL DEFAULT '[]',
                outcome TEXT NOT NULL DEFAULT 'in_progress',
                retries INTEGER NOT NULL DEFAULT 0,
                errors TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_traces_direction ON call_traces(direction);
            CREATE INDEX IF NOT EXISTS idx_traces_student ON call_traces(student_id);
            CREATE INDEX IF NOT EXISTS idx_traces_outcome ON call_traces(outcome);

            CREATE TABLE IF NOT EXISTS callback_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT NOT NULL,
                student_id TEXT,
                caller_phone TEXT,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL
            );
            """
        )

        if seed:
            for s in MOCK_STUDENTS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO students
                    (student_id, name, phone, phone_norm, room_no, due_amount, due_date, last_payment_mode)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        s["student_id"],
                        s["name"],
                        s["phone"],
                        normalize_phone(s["phone"]),
                        s["room_no"],
                        s["due_amount"],
                        s["due_date"],
                        s["last_payment_mode"],
                    ),
                )
            for f in MOCK_FAQS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO faqs (faq_id, topic, question, answer)
                    VALUES (?, ?, ?, ?)
                    """,
                    (f["faq_id"], f["topic"], f["question"], f["answer"]),
                )


# ---------------------------------------------------------------------------
# Student & FAQ Queries
# ---------------------------------------------------------------------------

def get_student_by_id(student_id: str, db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE UPPER(student_id) = UPPER(?)",
            (student_id.strip(),),
        ).fetchone()
        return dict(row) if row else None


def get_student_by_phone(phone: str, db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    norm = normalize_phone(phone)
    if not norm:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE phone_norm = ?",
            (norm,),
        ).fetchone()
        return dict(row) if row else None


def get_student_by_room(room_no: str, db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    cleaned = re.sub(r"\s+", "", (room_no or "")).upper()
    if not cleaned:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE REPLACE(UPPER(room_no), ' ', '') = ?",
            (cleaned,),
        ).fetchone()
        return dict(row) if row else None


def list_students(limit: int = 100, db_path: Optional[str] = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM students ORDER BY student_id LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def list_faqs(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM faqs ORDER BY faq_id").fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Outbound Queue & Retry Scheduling
# ---------------------------------------------------------------------------

def enqueue_outbound_calls(
    campaign_id: str,
    student_ids: list[str],
    call_date: Optional[str] = None,
    max_attempts: int = 3,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Insert campaign tasks using INSERT OR IGNORE for strict deduplication."""
    c_date = call_date or today_utc_date()
    now = utc_now_iso()
    enqueued: list[dict[str, Any]] = []
    skipped_duplicates: list[str] = []
    missing_students: list[str] = []

    with get_connection(db_path) as conn:
        for sid in student_ids:
            sid_clean = sid.strip().upper()
            student = conn.execute(
                "SELECT student_id, name, phone, room_no, due_amount, due_date FROM students WHERE UPPER(student_id) = ?",
                (sid_clean,),
            ).fetchone()
            if not student:
                missing_students.append(sid)
                continue

            cur = conn.execute(
                """
                INSERT OR IGNORE INTO outbound_queue
                (campaign_id, student_id, call_date, status, attempt_count, max_attempts, created_at, updated_at)
                VALUES (?, ?, ?, 'pending', 0, ?, ?, ?)
                """,
                (campaign_id, student["student_id"], c_date, max_attempts, now, now),
            )
            if cur.rowcount == 1:
                enqueued.append(
                    {
                        "queue_id": cur.lastrowid,
                        **dict(student),
                    }
                )
            else:
                skipped_duplicates.append(student["student_id"])

    return {
        "campaign_id": campaign_id,
        "call_date": c_date,
        "enqueued": enqueued,
        "skipped_duplicates": skipped_duplicates,
        "missing_students": missing_students,
    }


def mark_outbound_dialing(queue_id: int, call_sid: Optional[str] = None, db_path: Optional[str] = None) -> None:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE outbound_queue
            SET status = 'dialing',
                attempt_count = attempt_count + 1,
                call_sid = COALESCE(?, call_sid),
                next_retry_at = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (call_sid, now, queue_id),
        )


def update_outbound_call_status(
    call_sid: Optional[str] = None,
    queue_id: Optional[int] = None,
    call_status: str = "completed",
    error_message: Optional[str] = None,
    retry_delay_minutes: int = 15,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Handle Twilio status callbacks; schedules retries for busy/no-answer/failed."""
    status_lower = (call_status or "").lower().strip()
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()

    with get_connection(db_path) as conn:
        if queue_id is not None:
            row = conn.execute("SELECT * FROM outbound_queue WHERE id = ?", (queue_id,)).fetchone()
        elif call_sid:
            row = conn.execute("SELECT * FROM outbound_queue WHERE call_sid = ?", (call_sid,)).fetchone()
        else:
            return None

        if not row:
            return None

        row_dict = dict(row)
        attempts = row_dict["attempt_count"]
        max_attempts = row_dict["max_attempts"]

        retryable_statuses = {"busy", "no-answer", "failed", "canceled"}
        if status_lower in retryable_statuses:
            if attempts < max_attempts:
                new_status = "retry_scheduled"
                next_retry = (now_dt + timedelta(minutes=retry_delay_minutes)).isoformat()
            else:
                new_status = "failed_max_retries"
                next_retry = None
        elif status_lower in {"completed", "answered"}:
            new_status = "completed"
            next_retry = None
        elif status_lower in {"ringing", "queued", "initiated", "in-progress"}:
            new_status = "in-progress"
            next_retry = None
        else:
            new_status = status_lower or "unknown"
            next_retry = None

        conn.execute(
            """
            UPDATE outbound_queue
            SET status = ?,
                next_retry_at = ?,
                last_error = COALESCE(?, last_error),
                updated_at = ?
            WHERE id = ?
            """,
            (new_status, next_retry, error_message, now, row_dict["id"]),
        )
        updated = conn.execute("SELECT * FROM outbound_queue WHERE id = ?", (row_dict["id"],)).fetchone()
        return dict(updated) if updated else None


def get_due_retries(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Fetch outbound queue items ready for retry (next_retry_at <= now)."""
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT q.*, s.name, s.phone, s.room_no, s.due_amount, s.due_date
            FROM outbound_queue q
            JOIN students s ON q.student_id = s.student_id
            WHERE q.status = 'retry_scheduled'
              AND q.next_retry_at IS NOT NULL
              AND q.next_retry_at <= ?
              AND q.attempt_count < q.max_attempts
            ORDER BY q.next_retry_at ASC
            """,
            (now,),
        ).fetchall()
        return [dict(r) for r in rows]


def list_outbound_queue(campaign_id: Optional[str] = None, db_path: Optional[str] = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        if campaign_id:
            rows = conn.execute(
                "SELECT * FROM outbound_queue WHERE campaign_id = ? ORDER BY id DESC",
                (campaign_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM outbound_queue ORDER BY id DESC LIMIT 200").fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Call Traces & Callback Requests (Observability)
# ---------------------------------------------------------------------------

def upsert_call_trace(
    call_id: str,
    direction: str,
    student_id: Optional[str] = None,
    caller_phone: Optional[str] = None,
    timestamps: Optional[dict[str, Any]] = None,
    transcript: Optional[list[dict[str, Any]]] = None,
    outcome: str = "in_progress",
    retries: int = 0,
    errors: Optional[list[str]] = None,
    db_path: Optional[str] = None,
) -> None:
    now = utc_now_iso()
    ts_json = json.dumps(timestamps or {}, ensure_ascii=False)
    tr_json = json.dumps(transcript or [], ensure_ascii=False)
    err_json = json.dumps(errors or [], ensure_ascii=False)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO call_traces
            (call_id, direction, student_id, caller_phone, timestamps_json, transcript_json, outcome, retries, errors, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(call_id) DO UPDATE SET
                direction = excluded.direction,
                student_id = COALESCE(excluded.student_id, call_traces.student_id),
                caller_phone = COALESCE(excluded.caller_phone, call_traces.caller_phone),
                timestamps_json = excluded.timestamps_json,
                transcript_json = excluded.transcript_json,
                outcome = excluded.outcome,
                retries = excluded.retries,
                errors = excluded.errors,
                updated_at = excluded.updated_at
            """,
            (call_id, direction, student_id, caller_phone, ts_json, tr_json, outcome, retries, err_json, now, now),
        )


def search_call_traces(
    direction: Optional[str] = None,
    student_id: Optional[str] = None,
    outcome: Optional[str] = None,
    query: Optional[str] = None,
    limit: int = 50,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if direction:
        clauses.append("direction = ?")
        params.append(direction)
    if student_id:
        clauses.append("UPPER(student_id) = UPPER(?)")
        params.append(student_id)
    if outcome:
        clauses.append("outcome = ?")
        params.append(outcome)
    if query:
        clauses.append("(transcript_json LIKE ? OR errors LIKE ? OR call_id LIKE ?)")
        like = f"%{query}%"
        params.extend([like, like, like])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM call_traces {where} ORDER BY updated_at DESC LIMIT ?"
    params.append(limit)

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["timestamps"] = json.loads(item.pop("timestamps_json", "{}") or "{}")
            item["transcript"] = json.loads(item.pop("transcript_json", "[]") or "[]")
            item["errors"] = json.loads(item.pop("errors_json", item.get("errors", "[]")) or "[]")
            results.append(item)
        return results


def create_callback_request(
    call_id: str,
    reason: str,
    student_id: Optional[str] = None,
    caller_phone: Optional[str] = None,
    db_path: Optional[str] = None,
) -> int:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO callback_requests (call_id, student_id, caller_phone, reason, status, created_at)
            VALUES (?, ?, ?, ?, 'open', ?)
            """,
            (call_id, student_id, caller_phone, reason, now),
        )
        return int(cur.lastrowid)


def list_callback_requests(limit: int = 50, db_path: Optional[str] = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM callback_requests ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


if __name__ == "__main__":
    init_db()
    print(f"Initialized database at {DEFAULT_DB_PATH}")
    print(f"Students seeded: {len(list_students())}")
    print(f"FAQs seeded: {len(list_faqs())}")
