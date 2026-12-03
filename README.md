# hostel-fee-voice-agent
An AI-powered bilingual (Hindi &amp; English) Hostel Fee Voice Agent built using FastAPI, WebSockets, LangGraph, Gemini Flash, Sarvam AI, Twilio and SQLite. It handles inbound and outbound phone calls, answers student fee-related queries, manages payment reminders, supports automated retries, and provides real-time conversational voice interactions.

# Bilingual Hostel Fee Voice Assistant

A **Bilingual (English + Hindi / Hinglish) AI Voice Agent** for hostel fee reminders (outbound) and fee/policy inquiries (inbound). Built directly over **Bidirectional WebSockets** with **FastAPI**, **LangGraph**, **Gemini 2.5 Flash**, **Sarvam AI (STT/TTS)**, **Twilio**, and **SQLite (WAL mode)**.

---

## Architecture

```text
[Caller Phone] <---> [Twilio PSTN] <== WebSocket (8kHz u-law) ==> [FastAPI (server.py)]
                                                                         |
                 +-------------------------------------------------------+
                 |                       |                               |
                 v                       v                               v
          [speech.py]               [agent.py]                     [database.py]
    Sarvam STT/TTS + VAD       LangGraph + Gemini             SQLite WAL (28 Students,
    Barge-in & 3 Fallbacks     Verification & Callback         12 FAQs, Queue & Traces)
```

| File | Role |
| :--- | :--- |
| [database.py](database.py) | SQLite WAL-mode schema (`students`, `faqs`, `outbound_queue`, `call_traces`, `callback_requests`), 28 seeded students, 12 FAQs, deduplication, and retry scheduling. |
| [speech.py](speech.py) | NumPy G.711 $\mu$-law $\leftrightarrow$ PCM16 DSP (Python 3.13 compatible), SciPy resampling, `EnergyVAD`, Sarvam STT/TTS wrappers, and `.ulaw` fallbacks (`filler`, `still_there`, `fallback_error`). |
| [agent.py](agent.py) | `HostelCallAgent` LangGraph `StateGraph` with Gemini 2.5 Flash, strict inbound verification gate, and `request_callback(reason)` tool. |
| [server.py](server.py) | TwiML webhooks (`/twiml/inbound`, `/twiml/outbound`), `/ws/call` loop (barge-in + timers), `/api/campaigns/trigger` (JSON/CSV), `/api/status-callback`, and `/api/traces`. |
| [load_test.py](load_test.py) | Concurrent WebSocket load tester measuring `p50` / `p95` latency across 25–50 streams. |
| [test_app.py](test_app.py) | Automated `pytest` suite covering DB, audio, verification gate, campaigns, and chaos fallbacks. |

---

## How We Implemented It

- **Bilingual Telephony Pipeline (`server.py`, `speech.py`)**: Twilio streams `8kHz u-law` audio over `/ws/call`. `EnergyVAD` detects speech end (600ms silence) and converts frames to `16kHz` WAV for Sarvam `saarika:v2` STT. Gemini replies ($\le 2$ short sentences in English/Hindi/Hinglish) are split sentence-by-sentence and streamed back via Sarvam `bulbul:v3` TTS.
- **Zero-Silence & Barge-In**: Pre-cached `.ulaw` clips play if processing exceeds 1.8s (`filler`), caller is silent for 6s (`still_there`), or an API fails (`fallback_error`). Caller speech while the bot talks cancels TTS and sends a Twilio `clear` frame.
- **Verification Gate & Guardrails (`agent.py`)**: Inbound calls start with `is_verified = False`, withholding `due_amount` from Gemini's prompt until the caller confirms their Room Number or Student ID. Out-of-scope queries (Wi-Fi, mess food) call `request_callback(reason)` to log a ticket in SQLite.
- **Outbound Campaigns & Retries (`database.py`, `server.py`)**: `/api/campaigns/trigger` accepts JSON or CSV, prevents duplicate daily calls via `UNIQUE(campaign_id, student_id, call_date)`, dials 5 calls concurrently (`asyncio.Semaphore(5)`), and retries `busy`/`no-answer`/`failed` calls after 15 minutes (up to 3 attempts).

---

## Quick Start

```powershell
# 1. Setup environment
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # Add GOOGLE_API_KEY, SARVAM_API_KEY, TWILIO_* (or set ENABLE_MOCK_FALLBACK=true)

# 2. Run server & tunnel
uvicorn server:app --host 0.0.0.0 --port 8000
ngrok http 8000          # Set Twilio webhook POST -> https://<ngrok-url>/twiml/inbound

# 3. Run tests & load test
pytest -v test_app.py
python load_test.py --concurrency 30 --mode audio
```

**Key Endpoints**: `POST /api/campaigns/trigger` (JSON or CSV) · `POST /api/status-callback` · `GET /api/traces` · `GET /api/campaigns` · `GET /api/callbacks`

---

## Production Scaling Summary

- **Local Bottlenecks**: SQLite single-writer lock on trace flushes, Python GIL during SciPy resampling, REST STT/TTS overhead, and free-tier API RPM limits.
- **10,000 Outbound Calls**: Move `outbound_queue` to PostgreSQL (`SELECT ... FOR UPDATE SKIP LOCKED`), dial via Redis + Celery/BullMQ workers with a Redis token-bucket CPS limiter, and ingest Twilio callbacks through SQS/Kafka.
- **1,000 Simultaneous Inbound Calls**: Run stateless FastAPI pods behind an NGINX/Envoy L4 load balancer (sticky WebSockets), offload DSP to a C/Rust sidecar, use streaming STT/TTS WebSockets, buffer traces in Redis Streams, and use dedicated Elastic SIP Trunks.

---

## Future Features

- **WhatsApp/SMS Payment Links**: Send Razorpay/UPI payment links mid-call and auto-update `students.due_amount` via webhook.
- **Streaming STT/TTS WebSockets**: Replace REST STT/TTS calls with full-duplex streaming to cut response latency under 1s.
- **DTMF Keypad Fallback**: Let callers enter Room No. or Student ID via keypad in noisy environments.
- **Warm Human Transfer (`<Dial>`)**: Escalate disputed fees or repeated verification failures directly to the Warden/Accounts Officer.
- **TRAI Quiet-Hours & DND Checks**: Enforce India calling windows (9 AM–9 PM IST) and opt-out flags before dialing.
- **Admin Dashboard**: Web UI for live call monitoring, transcript search, latency charts, and CSV campaign uploads.
