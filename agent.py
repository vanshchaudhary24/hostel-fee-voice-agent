"""LangGraph conversational brain and verification guardrails for Hostel Fee Assistant.

Features:
- Per-call LangGraph StateGraph with in-memory conversation history.
- Strict inbound verification gate: `due_amount` and financial details are NEVER injected
  into the LLM prompt until `is_verified == True` (verified via Room No. or Student ID).
- Bilingual (English / Hindi / Hinglish) phone-paced system prompt (<= 2 short sentences).
- `request_callback(reason)` tool for out-of-scope queries (Wi-Fi, mess food, plumbing, etc.).
"""

from __future__ import annotations

import logging
import os
import re
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from database import (
    create_callback_request,
    get_student_by_id,
    get_student_by_phone,
    get_student_by_room,
    list_faqs,
)

logger = logging.getLogger(__name__)


class AgentServiceError(RuntimeError):
    """Raised when the LLM backend fails or times out."""


class CallAgentState(TypedDict):
    call_id: str
    direction: str  # "inbound" | "outbound"
    caller_phone: str
    student_record: Optional[dict[str, Any]]
    is_verified: bool
    messages: Annotated[list[AnyMessage], add_messages]
    language: str  # "en" | "hi"
    callback_logged: Optional[str]
    last_reply: str


# ---------------------------------------------------------------------------
# Language & Verification Helpers
# ---------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_STUDENT_ID_RE = re.compile(r"\b(STU\s*-?\s*\d{3})\b", re.IGNORECASE)
_ROOM_NO_RE = re.compile(r"\b([A-D]\s*-?\s*\d{3})\b", re.IGNORECASE)


def detect_language(text: str, current: str = "en") -> str:
    """Detect whether the caller is speaking English or Hindi/Hinglish."""
    if not text:
        return current
    if _DEVANAGARI_RE.search(text):
        return "hi"
    hinglish_words = {
        "hai", "hain", "kya", "mera", "meri", "kitna", "kitni", "aap", "nahi",
        "karna", "kaise", "kab", "batao", "bataiye", "kripya", "haan", "ji",
        "rupaye", "paisa", "paise", "kamra", "hostel", "fee", "fees",
    }
    tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(tokens.intersection(hinglish_words)) >= 2:
        return "hi"
    if any(w in tokens for w in {"kya", "hai", "mera", "kitna", "kitni", "bataiye", "nahi"}):
        return "hi"
    return "en"


def _norm_token(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (val or "").upper())


def check_and_apply_verification(
    user_text: str,
    caller_phone: str,
    student_record: Optional[dict[str, Any]],
    is_verified: bool,
    db_path: Optional[str] = None,
) -> tuple[Optional[dict[str, Any]], bool]:
    """Verify caller identity using Room Number or Student ID before exposing dues."""
    if is_verified and student_record:
        return student_record, True

    id_match = _STUDENT_ID_RE.search(user_text or "")
    room_match = _ROOM_NO_RE.search(user_text or "")
    spoken_id = _norm_token(id_match.group(1)) if id_match else None
    spoken_room = _norm_token(room_match.group(1)) if room_match else None

    # Case 1: Caller phone already matched a student in DB -> verify with room_no OR student_id
    if student_record:
        expected_id = _norm_token(student_record["student_id"])
        expected_room = _norm_token(student_record["room_no"])
        if spoken_id and spoken_id == expected_id:
            return student_record, True
        if spoken_room and spoken_room == expected_room:
            return student_record, True
        return student_record, False

    # Case 2: Unknown caller phone -> require both Student ID and matching Room No.
    if spoken_id and spoken_room:
        candidate = get_student_by_id(spoken_id, db_path=db_path)
        if candidate and _norm_token(candidate["room_no"]) == spoken_room:
            return candidate, True

    # If they only provided one identifier from an unknown number, stash candidate unverified
    if spoken_id and not student_record:
        candidate = get_student_by_id(spoken_id, db_path=db_path)
        if candidate:
            return candidate, False
    if spoken_room and not student_record:
        candidate = get_student_by_room(spoken_room, db_path=db_path)
        if candidate:
            return candidate, False

    return student_record, False


def _format_faqs_for_prompt(db_path: Optional[str] = None) -> str:
    faqs = list_faqs(db_path=db_path)
    return "\n".join(f"- [{f['topic']}] {f['question']} -> {f['answer']}" for f in faqs)


def build_system_prompt(state: CallAgentState, db_path: Optional[str] = None) -> str:
    """Build strict bilingual system prompt. NEVER includes due_amount unless verified."""
    student = state.get("student_record")
    verified = bool(state.get("is_verified"))
    direction = state.get("direction", "inbound")
    faqs_text = _format_faqs_for_prompt(db_path=db_path)

    if verified and student:
        due = float(student["due_amount"])
        if due <= 0:
            due_summary = "Zero pending dues (all fees paid)."
        else:
            due_summary = f"Rs {due:,.0f} due by {student['due_date']}."
        student_block = (
            "VERIFIED STUDENT RECORD:\n"
            f"- Name: {student['name']}\n"
            f"- Student ID: {student['student_id']}\n"
            f"- Room No: {student['room_no']}\n"
            f"- Pending Dues: {due_summary}\n"
            f"- Last Payment Mode: {student['last_payment_mode']}\n"
        )
    else:
        known_hint = (
            f"Caller phone matched a record for {student['name']}, but identity is NOT verified yet."
            if student
            else "Caller phone did not match a known student yet."
        )
        student_block = (
            "VERIFICATION STATUS: UNVERIFIED.\n"
            f"{known_hint}\n"
            "STRICT SECURITY RULE: You do NOT have access to any student's due amount or payment details yet. "
            "If the caller asks about their dues, fees, or balance, politely refuse to share account details "
            "until they confirm their Room Number (e.g., A-101) or Student ID (e.g., STU001). "
            "You MAY answer general hostel fee FAQs (UPI ID, late fee rules, office timings) before verification."
        )

    return f"""You are a polite, helpful Hostel Fee Assistant speaking on a live phone call ({direction}).

LANGUAGE & PACING RULES:
1. Reply in the SAME language/mix the caller uses (English, Hindi, or Hinglish).
2. Keep EVERY response under 2 short sentences (maximum ~35 words). Never use markdown, bullet points, or emojis because your output is read aloud by Text-to-Speech.
3. Pronounce numbers clearly (e.g., "12,400 rupees" or "12,400 rupaye").

SCOPE & CALLBACK RULE:
- Answer ONLY hostel fee dues, due dates, payment methods, late fee penalties, receipts, refunds, and warden/accounts timings.
- For ANY out-of-scope issue (Wi-Fi repairs, mess food quality, plumbing, electricity, room change, laundry), politely say that you handle only fee queries and MUST call the `request_callback` tool with a short reason so the hostel office can call them back.

{student_block}

HOSTEL FEE FAQs:
{faqs_text}
"""


# ---------------------------------------------------------------------------
# Mock Brain (used only when ENABLE_MOCK_FALLBACK=true and no GOOGLE_API_KEY)
# ---------------------------------------------------------------------------

def _has_real_google_key() -> bool:
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    return bool(key and not key.startswith("your-google"))


def _mock_reply(state: CallAgentState, user_text: str, db_path: Optional[str] = None) -> tuple[str, Optional[str]]:
    text_l = (user_text or "").lower()
    lang = state.get("language", "en")
    verified = state.get("is_verified", False)
    student = state.get("student_record")

    out_of_scope_kw = ("wifi", "wi-fi", "mess", "food", "khana", "water", "plumbing", "fan", "light", "room change")
    if any(kw in text_l for kw in out_of_scope_kw):
        reason = f"Student inquiry: {user_text[:120]}"
        create_callback_request(
            call_id=state["call_id"],
            reason=reason,
            student_id=student["student_id"] if student else None,
            caller_phone=state.get("caller_phone"),
            db_path=db_path,
        )
        if lang == "hi":
            return (
                "Main sirf hostel fee se jude sawaalon ki madad kar sakta hoon. Maine aapke liye callback request log kar di hai.",
                reason,
            )
        return (
            "I only handle hostel fee queries, so I cannot help with that directly. I have logged a callback request for the hostel office to reach out.",
            reason,
        )

    if any(kw in text_l for kw in ("upi", "pay", "payment", "gpay", "phonepe")):
        if lang == "hi":
            return "Aap hamari official UPI ID hostelfees@sbi par Student ID remarks mein daal kar pay kar sakte hain.", None
        return "You can pay via UPI to hostelfees@sbi with your Student ID in the remarks.", None

    if any(kw in text_l for kw in ("late", "fine", "penalty")):
        if lang == "hi":
            return "10 tareekh ke baad har din 100 rupaye late fine lagta hai.", None
        return "A late fee of 100 rupees per day applies after the 10th of the month.", None

    if not verified:
        if lang == "hi":
            return "Suraksha ke liye pehle apna room number ya student ID batayein, uske baad main aapki pending fee bata paunga.", None
        return "For verification, please tell me your room number or student ID before I share your fee dues.", None

    if student:
        due = float(student["due_amount"])
        if due <= 0:
            if lang == "hi":
                return f"{student['name']}, aapka koi hostel fee due nahi hai. Sabhi dues clear hain.", None
            return f"{student['name']}, you have zero pending hostel dues right now.", None
        if lang == "hi":
            return f"{student['name']}, aapki pending hostel fee {due:,.0f} rupaye hai, jo {student['due_date']} tak bharna hai.", None
        return f"{student['name']}, your pending hostel fee is {due:,.0f} rupees, due by {student['due_date']}.", None

    return "Could you please share your student ID and room number so I can check your details?", None


# ---------------------------------------------------------------------------
# LangGraph Builder & Session Manager
# ---------------------------------------------------------------------------

class HostelCallAgent:
    """Manages LangGraph execution and in-memory state for a single active phone call."""

    def __init__(
        self,
        call_id: str,
        direction: str = "inbound",
        caller_phone: str = "",
        student_id: Optional[str] = None,
        db_path: Optional[str] = None,
    ) -> None:
        self.call_id = call_id
        self.direction = direction
        self.caller_phone = caller_phone
        self.db_path = db_path

        if student_id:
            student = get_student_by_id(student_id, db_path=db_path)
        elif caller_phone:
            student = get_student_by_phone(caller_phone, db_path=db_path)
        else:
            student = None

        # Outbound calls are pre-targeted to the student; inbound calls start unverified.
        is_verified = (direction == "outbound") and (student is not None)

        self.state: CallAgentState = {
            "call_id": call_id,
            "direction": direction,
            "caller_phone": caller_phone,
            "student_record": student,
            "is_verified": is_verified,
            "messages": [],
            "language": "en",
            "callback_logged": None,
            "last_reply": "",
        }
        self._graph = self._compile_graph() if _has_real_google_key() else None

    def _compile_graph(self):
        call_id = self.call_id
        caller_phone = self.caller_phone
        db_path = self.db_path
        agent_ref = self

        @tool
        def request_callback(reason: str) -> str:
            """Log a callback ticket in SQLite when the caller asks an out-of-scope question."""
            student = agent_ref.state.get("student_record")
            sid = student["student_id"] if student else None
            ticket_id = create_callback_request(
                call_id=call_id,
                reason=reason,
                student_id=sid,
                caller_phone=caller_phone,
                db_path=db_path,
            )
            agent_ref.state["callback_logged"] = reason
            return f"Callback ticket #{ticket_id} logged for reason: {reason}"

        tools = [request_callback]
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.3,
            max_retries=1,
            timeout=8.0,
        ).bind_tools(tools)

        def verify_node(state: CallAgentState) -> dict[str, Any]:
            last_human = ""
            for msg in reversed(state["messages"]):
                if isinstance(msg, HumanMessage):
                    last_human = str(msg.content)
                    break
            lang = detect_language(last_human, state.get("language", "en"))
            student, verified = check_and_apply_verification(
                user_text=last_human,
                caller_phone=state["caller_phone"],
                student_record=state.get("student_record"),
                is_verified=state.get("is_verified", False),
                db_path=db_path,
            )
            return {"student_record": student, "is_verified": verified, "language": lang}

        async def llm_node(state: CallAgentState) -> dict[str, Any]:
            sys_prompt = build_system_prompt(state, db_path=db_path)
            # Keep last 12 messages to maintain low latency
            recent = state["messages"][-12:]
            response = await llm.ainvoke([SystemMessage(content=sys_prompt), *recent])
            return {"messages": [response]}

        def route_after_llm(state: CallAgentState) -> Literal["tools", "__end__"]:
            last = state["messages"][-1]
            if getattr(last, "tool_calls", None):
                return "tools"
            return "__end__"

        graph = StateGraph(CallAgentState)
        graph.add_node("verify", verify_node)
        graph.add_node("llm", llm_node)
        graph.add_node("tools", ToolNode(tools))

        graph.add_edge(START, "verify")
        graph.add_edge("verify", "llm")
        graph.add_conditional_edges("llm", route_after_llm, {"tools": "tools", "__end__": END})
        graph.add_edge("tools", "llm")
        return graph.compile()

    def get_initial_greeting(self) -> str:
        """Return opening greeting (personalized for outbound; verification prompt for inbound)."""
        student = self.state.get("student_record")
        if self.direction == "outbound" and student:
            due = float(student["due_amount"])
            if due > 0:
                greeting = (
                    f"Namaste {student['name']}, I am calling from the Hostel Accounts Office. "
                    f"This is a reminder that your hostel fee of {due:,.0f} rupees is due by {student['due_date']}."
                )
            else:
                greeting = (
                    f"Namaste {student['name']}, calling from the Hostel Accounts Office. "
                    "Your hostel fee records are clear, let me know if you have any questions."
                )
        else:
            greeting = (
                "Namaste, welcome to the Hostel Fee Assistant. "
                "Please share your room number or student ID so I can help with your dues."
            )
        self.state["messages"].append(AIMessage(content=greeting))
        self.state["last_reply"] = greeting
        return greeting

    async def process_user_turn(self, user_text: str) -> str:
        """Process one caller utterance through LangGraph + Gemini (or mock fallback)."""
        cleaned = (user_text or "").strip()
        if not cleaned:
            return "Sorry, I did not catch that. Could you please repeat?"

        # Always run verification + language detection first
        lang = detect_language(cleaned, self.state.get("language", "en"))
        student, verified = check_and_apply_verification(
            user_text=cleaned,
            caller_phone=self.caller_phone,
            student_record=self.state.get("student_record"),
            is_verified=self.state.get("is_verified", False),
            db_path=self.db_path,
        )
        self.state["language"] = lang
        self.state["student_record"] = student
        self.state["is_verified"] = verified

        if self._graph is None:
            if os.getenv("ENABLE_MOCK_FALLBACK", "false").lower() == "true":
                self.state["messages"].append(HumanMessage(content=cleaned))
                reply, cb_reason = _mock_reply(self.state, cleaned, db_path=self.db_path)
                if cb_reason:
                    self.state["callback_logged"] = cb_reason
                self.state["messages"].append(AIMessage(content=reply))
                self.state["last_reply"] = reply
                return reply
            raise AgentServiceError("Missing or invalid GOOGLE_API_KEY")

        try:
            self.state["messages"] = [*self.state["messages"], HumanMessage(content=cleaned)]
            result = await self._graph.ainvoke(self.state)
            self.state = result
            last_msg = result["messages"][-1]
            reply_text = self._extract_text(last_msg.content)
            self.state["last_reply"] = reply_text
            return reply_text
        except Exception as exc:
            raise AgentServiceError(f"Gemini/LangGraph invocation failed: {exc}") from exc

    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, str):
            return " ".join(content.split())
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    parts.append(item)
            return " ".join(" ".join(parts).split())
        return str(content)
