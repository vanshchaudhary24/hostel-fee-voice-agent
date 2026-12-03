"""FastAPI Telephony Server, Bidirectional WebSocket Loop, and Outbound Campaign Engine."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import csv
import io
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from twilio.rest import Client as TwilioClient
from twilio.twiml.voice_response import Connect, Stream, VoiceResponse

from agent import AgentServiceError, HostelCallAgent
from database import (
    enqueue_outbound_calls,
    get_due_retries,
    init_db,
    list_callback_requests,
    list_faqs,
    list_outbound_queue,
    list_students,
    mark_outbound_dialing,
    search_call_traces,
    today_utc_date,
    update_outbound_call_status,
    upsert_call_trace,
    utc_now_iso,
)
from speech import (
    EnergyVAD,
    SpeechServiceError,
    ensure_fallback_audio_files,
    load_fallback_audio,
    sarvam_stt,
    sarvam_tts,
    split_sentences,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hostel-voice-server")


def _get_public_base_url(request: Request) -> str:
    configured = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if configured and "localhost" not in configured:
        return configured
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or "localhost:8000"
    return f"{proto}://{host}".rstrip("/")


def _ws_url_from_http(base_url: str, path: str = "/ws/call") -> str:
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://") :] + path
    if base_url.startswith("http://"):
        return "ws://" + base_url[len("http://") :] + path
    return f"wss://{base_url}{path}"


def _has_real_twilio_creds() -> bool:
    sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    num = os.getenv("TWILIO_PHONE_NUMBER", "").strip()
    return bool(
        sid
        and token
        and num
        and not sid.startswith("ACxxxx")
        and not token.startswith("your-twilio")
        and "XXXX" not in num
    )


async def _place_single_outbound_call(
    item: dict[str, Any],
    base_url: str,
    semaphore: asyncio.Semaphore,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Place one outbound call under the concurrency semaphore."""
    async with semaphore:
        queue_id = item["queue_id"]
        student_id = item["student_id"]
        to_phone = item["phone"]
        call_id = f"out-{uuid.uuid4().hex[:12]}"

        twiml_url = f"{base_url}/twiml/outbound?student_id={student_id}&queue_id={queue_id}&call_id={call_id}"
        status_url = f"{base_url}/api/status-callback?queue_id={queue_id}"

        upsert_call_trace(
            call_id=call_id,
            direction="outbound",
            student_id=student_id,
            caller_phone=to_phone,
            timestamps={"ring": utc_now_iso()},
            transcript=[],
            outcome="dialing",
            retries=item.get("attempt_count", 0),
            db_path=db_path,
        )

        if not _has_real_twilio_creds():
            mock_sid = f"CA_MOCK_{uuid.uuid4().hex[:16]}"
            mark_outbound_dialing(queue_id, call_sid=mock_sid, db_path=db_path)
            logger.info("[Mock Dialer] Simulated outbound call %s -> %s (%s)", mock_sid, student_id, to_phone)
            return {
                "queue_id": queue_id,
                "student_id": student_id,
                "phone": to_phone,
                "call_sid": mock_sid,
                "mode": "mock",
                "status": "dialing",
            }

        def _twilio_create() -> str:
            client = TwilioClient(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"])
            call = client.calls.create(
                to=to_phone,
                from_=os.environ["TWILIO_PHONE_NUMBER"],
                url=twiml_url,
                status_callback=status_url,
                status_callback_event=["initiated", "ringing", "answered", "completed"],
                status_callback_method="POST",
            )
            return call.sid

        try:
            call_sid = await asyncio.to_thread(_twilio_create)
            mark_outbound_dialing(queue_id, call_sid=call_sid, db_path=db_path)
            logger.info("[Twilio Dialer] Dialed %s -> %s (%s)", call_sid, student_id, to_phone)
            return {
                "queue_id": queue_id,
                "student_id": student_id,
                "phone": to_phone,
                "call_sid": call_sid,
                "mode": "twilio",
                "status": "dialing",
            }
        except Exception as exc:
            logger.error("Failed outbound call for %s: %s", student_id, exc)
            mark_outbound_dialing(queue_id, call_sid=None, db_path=db_path)
            retry_mins = int(os.getenv("OUTBOUND_RETRY_MINUTES", "15"))
            updated = update_outbound_call_status(
                queue_id=queue_id,
                call_status="failed",
                error_message=str(exc),
                retry_delay_minutes=retry_mins,
                db_path=db_path,
            )
            return {
                "queue_id": queue_id,
                "student_id": student_id,
                "phone": to_phone,
                "status": updated["status"] if updated else "failed",
                "error": str(exc),
            }


async def _retry_worker_loop(app: FastAPI) -> None:
    """Background loop that polls SQLite for due outbound retries every 30s."""
    concurrency = int(os.getenv("OUTBOUND_CONCURRENCY", "5"))
    sem = asyncio.Semaphore(concurrency)
    while True:
        try:
            await asyncio.sleep(30)
            due_items = get_due_retries()
            if due_items:
                base_url = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")
                logger.info("Retry worker picked up %d due outbound calls", len(due_items))
                tasks = [
                    _place_single_outbound_call(
                        {
                            "queue_id": row["id"],
                            "student_id": row["student_id"],
                            "phone": row["phone"],
                            "attempt_count": row["attempt_count"],
                        },
                        base_url=base_url,
                        semaphore=sem,
                    )
                    for row in due_items
                ]
                await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.exception("Retry worker error: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    await ensure_fallback_audio_files()
    retry_task = asyncio.create_task(_retry_worker_loop(app))
    logger.info("Hostel Voice Assistant Server ready.")
    try:
        yield
    finally:
        retry_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await retry_task


app = FastAPI(
    title="Bilingual Hostel Fee Voice Assistant",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Health & Observability Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": utc_now_iso()}


@app.get("/api/students")
async def api_students(limit: int = Query(default=100, ge=1, le=500)):
    return {"students": list_students(limit=limit)}


@app.get("/api/faqs")
async def api_faqs():
    return {"faqs": list_faqs()}


@app.get("/api/callbacks")
async def api_callbacks(limit: int = Query(default=50, ge=1, le=200)):
    return {"callbacks": list_callback_requests(limit=limit)}


@app.get("/api/campaigns")
async def api_campaigns(campaign_id: Optional[str] = None):
    return {"queue": list_outbound_queue(campaign_id=campaign_id)}


@app.get("/api/traces")
async def api_traces(
    direction: Optional[str] = None,
    student_id: Optional[str] = None,
    outcome: Optional[str] = None,
    query: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
):
    return {
        "traces": search_call_traces(
            direction=direction,
            student_id=student_id,
            outcome=outcome,
            query=query,
            limit=limit,
        )
    }


# ---------------------------------------------------------------------------
# TwiML Webhooks (Inbound & Outbound)
# ---------------------------------------------------------------------------

@app.api_route("/twiml/inbound", methods=["GET", "POST"])
async def twiml_inbound(request: Request):
    """Twilio Inbound Voice Webhook returning <Connect><Stream> TwiML."""
    form = {}
    if request.method == "POST":
        with contextlib.suppress(Exception):
            form = dict(await request.form())

    caller_phone = str(form.get("From") or request.query_params.get("From") or "")
    call_sid = str(form.get("CallSid") or request.query_params.get("CallSid") or f"in-{uuid.uuid4().hex[:12]}")

    base_url = _get_public_base_url(request)
    ws_url = _ws_url_from_http(base_url, "/ws/call")

    vr = VoiceResponse()
    connect = Connect()
    stream = Stream(url=ws_url)
    stream.parameter(name="direction", value="inbound")
    stream.parameter(name="caller_phone", value=caller_phone)
    stream.parameter(name="call_id", value=call_sid)
    connect.append(stream)
    vr.append(connect)

    return Response(content=str(vr), media_type="application/xml")


@app.api_route("/twiml/outbound", methods=["GET", "POST"])
async def twiml_outbound(
    request: Request,
    student_id: str = Query(...),
    queue_id: Optional[int] = Query(default=None),
    call_id: Optional[str] = Query(default=None),
):
    """Twilio Outbound TwiML endpoint connecting answered student to /ws/call."""
    form = {}
    if request.method == "POST":
        with contextlib.suppress(Exception):
            form = dict(await request.form())

    resolved_call_id = str(form.get("CallSid") or call_id or f"out-{uuid.uuid4().hex[:12]}")
    to_phone = str(form.get("To") or "")

    base_url = _get_public_base_url(request)
    ws_url = _ws_url_from_http(base_url, "/ws/call")

    vr = VoiceResponse()
    connect = Connect()
    stream = Stream(url=ws_url)
    stream.parameter(name="direction", value="outbound")
    stream.parameter(name="student_id", value=student_id)
    stream.parameter(name="caller_phone", value=to_phone)
    stream.parameter(name="call_id", value=resolved_call_id)
    if queue_id is not None:
        stream.parameter(name="queue_id", value=str(queue_id))
    connect.append(stream)
    vr.append(connect)

    return Response(content=str(vr), media_type="application/xml")


# ---------------------------------------------------------------------------
# Outbound Campaign Trigger & Status Callback
# ---------------------------------------------------------------------------

@app.post("/api/campaigns/trigger")
async def trigger_outbound_campaign(request: Request):
    """Trigger an outbound call campaign from JSON or CSV upload.

    JSON format:
        {"campaign_id": "dec-dues-01", "student_ids": ["STU001", "STU002", ...], "call_date": "2026-12-03"}
    CSV format (multipart/form-data):
        file=<csv with student_id column>, optional campaign_id, optional call_date
    """
    content_type = (request.headers.get("content-type") or "").lower()
    campaign_id = f"camp-{today_utc_date()}"
    call_date = today_utc_date()
    student_ids: list[str] = []

    if "multipart/form-data" in content_type:
        form = await request.form()
        if form.get("campaign_id"):
            campaign_id = str(form["campaign_id"]).strip()
        if form.get("call_date"):
            call_date = str(form["call_date"]).strip()
        upload = form.get("file")
        if upload is None:
            raise HTTPException(status_code=400, detail="Missing 'file' field in multipart upload")
        raw_bytes = await upload.read()
        csv_text = raw_bytes.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(csv_text))
        if not reader.fieldnames or "student_id" not in [f.strip().lower() for f in reader.fieldnames]:
            raise HTTPException(status_code=400, detail="CSV must contain a 'student_id' column")
        sid_col = next(f for f in reader.fieldnames if f.strip().lower() == "student_id")
        for row in reader:
            val = (row.get(sid_col) or "").strip()
            if val:
                student_ids.append(val)
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
        campaign_id = str(body.get("campaign_id") or campaign_id).strip()
        call_date = str(body.get("call_date") or call_date).strip()
        raw_ids = body.get("student_ids") or []
        if not isinstance(raw_ids, list):
            raise HTTPException(status_code=400, detail="'student_ids' must be a list")
        student_ids = [str(s).strip() for s in raw_ids if str(s).strip()]

    if not student_ids:
        raise HTTPException(status_code=400, detail="No valid student_ids provided")

    max_attempts = int(os.getenv("OUTBOUND_MAX_ATTEMPTS", "3"))
    enqueue_res = enqueue_outbound_calls(
        campaign_id=campaign_id,
        student_ids=student_ids,
        call_date=call_date,
        max_attempts=max_attempts,
    )

    base_url = _get_public_base_url(request)
    concurrency = int(os.getenv("OUTBOUND_CONCURRENCY", "5"))
    sem = asyncio.Semaphore(concurrency)

    dial_results = await asyncio.gather(
        *[
            _place_single_outbound_call(item, base_url=base_url, semaphore=sem)
            for item in enqueue_res["enqueued"]
        ]
    )

    return JSONResponse(
        status_code=200,
        content={
            "campaign_id": enqueue_res["campaign_id"],
            "call_date": enqueue_res["call_date"],
            "dialed_count": len(dial_results),
            "skipped_duplicates": enqueue_res["skipped_duplicates"],
            "missing_students": enqueue_res["missing_students"],
            "calls": dial_results,
        },
    )


@app.post("/api/status-callback")
async def twilio_status_callback(request: Request, queue_id: Optional[int] = Query(default=None)):
    """Receive Twilio call status updates and schedule retries on busy/no-answer/failed."""
    payload: dict[str, Any] = {}
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        payload = await request.json()
    else:
        form = await request.form()
        payload = dict(form)

    call_sid = str(payload.get("CallSid") or "") or None
    call_status = str(payload.get("CallStatus") or payload.get("status") or "unknown")
    err_msg = payload.get("ErrorMessage") or payload.get("ErrorCode")
    q_id = queue_id or (int(payload["queue_id"]) if payload.get("queue_id") else None)

    retry_mins = int(os.getenv("OUTBOUND_RETRY_MINUTES", "15"))
    updated = update_outbound_call_status(
        call_sid=call_sid,
        queue_id=q_id,
        call_status=call_status,
        error_message=str(err_msg) if err_msg else None,
        retry_delay_minutes=retry_mins,
    )
    if not updated:
        return JSONResponse(status_code=404, content={"detail": "Outbound queue record not found"})

    logger.info(
        "Status callback: queue_id=%s call_sid=%s status=%s -> queue_status=%s next_retry=%s",
        updated["id"],
        updated["call_sid"],
        call_status,
        updated["status"],
        updated["next_retry_at"],
    )
    return {"updated": updated}


# ---------------------------------------------------------------------------
# Bidirectional WebSocket Call Handler (/ws/call)
# ---------------------------------------------------------------------------

async def _send_ulaw_to_twilio(websocket: WebSocket, stream_sid: str, ulaw_bytes: bytes, chunk_size: int = 160) -> None:
    """Stream 8kHz u-law audio to Twilio in 20ms (160-byte) Base64 frames."""
    for idx in range(0, len(ulaw_bytes), chunk_size):
        frame = ulaw_bytes[idx : idx + chunk_size]
        payload = base64.b64encode(frame).decode("ascii")
        await websocket.send_json(
            {
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": payload},
            }
        )
        # Small yield so the receive loop stays responsive for barge-in frames
        await asyncio.sleep(0.005)


@app.websocket("/ws/call")
async def websocket_call_endpoint(websocket: WebSocket):
    """Handle bidirectional audio streaming over WebSocket (Twilio Media Streams + local load tester)."""
    await websocket.accept()

    qp = websocket.query_params
    call_id = qp.get("call_id") or f"ws-{uuid.uuid4().hex[:12]}"
    direction = qp.get("direction") or "inbound"
    caller_phone = qp.get("caller_phone") or ""
    student_id = qp.get("student_id")
    stream_sid = qp.get("stream_sid") or f"MZ-{uuid.uuid4().hex[:12]}"

    vad = EnergyVAD()
    agent: Optional[HostelCallAgent] = None
    transcript: list[dict[str, Any]] = []
    errors: list[str] = []
    timestamps: dict[str, Any] = {
        "answer": utc_now_iso(),
        "first_stt": None,
        "llm_done": None,
        "tts_start": None,
        "hangup": None,
        "turns": [],
    }
    outcome = "in_progress"

    send_lock = asyncio.Lock()
    active_tts_task: Optional[asyncio.Task] = None
    is_bot_speaking = False
    last_activity_monotonic = time.monotonic()

    filler_timeout = float(os.getenv("FILLER_TIMEOUT_SEC", "1.8"))
    still_there_timeout = float(os.getenv("STILL_THERE_TIMEOUT_SEC", "6.0"))

    async def play_ulaw_clip(ulaw_bytes: bytes, mark_label: str = "bot_turn") -> None:
        nonlocal is_bot_speaking
        if not ulaw_bytes:
            return
        is_bot_speaking = True
        try:
            async with send_lock:
                await _send_ulaw_to_twilio(websocket, stream_sid, ulaw_bytes)
                await websocket.send_json(
                    {
                        "event": "mark",
                        "streamSid": stream_sid,
                        "mark": {"name": mark_label},
                    }
                )
        finally:
            is_bot_speaking = False

    async def cancel_bot_speech() -> None:
        nonlocal active_tts_task, is_bot_speaking
        if active_tts_task and not active_tts_task.done():
            active_tts_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await active_tts_task
        is_bot_speaking = False
        with contextlib.suppress(Exception):
            async with send_lock:
                await websocket.send_json({"event": "clear", "streamSid": stream_sid})

    async def speak_text(text: str, lang_hint: str = "auto", mark_label: str = "bot_reply") -> None:
        nonlocal is_bot_speaking
        sentences = split_sentences(text)
        if not sentences:
            return
        is_bot_speaking = True
        try:
            for idx, sentence in enumerate(sentences):
                ulaw = await sarvam_tts(sentence, language_code=lang_hint)
                if timestamps["tts_start"] is None:
                    timestamps["tts_start"] = utc_now_iso()
                async with send_lock:
                    await _send_ulaw_to_twilio(websocket, stream_sid, ulaw)
                    if idx == len(sentences) - 1:
                        await websocket.send_json(
                            {
                                "event": "mark",
                                "streamSid": stream_sid,
                                "mark": {"name": mark_label},
                            }
                        )
        except asyncio.CancelledError:
            raise
        finally:
            is_bot_speaking = False

    def init_agent_if_needed() -> HostelCallAgent:
        nonlocal agent
        if agent is None:
            agent = HostelCallAgent(
                call_id=call_id,
                direction=direction,
                caller_phone=caller_phone,
                student_id=student_id,
            )
        return agent

    async def handle_utterance(utterance_ulaw: bytes) -> None:
        nonlocal active_tts_task, outcome, last_activity_monotonic
        turn_start = time.perf_counter()
        current_agent = init_agent_if_needed()

        # Schedule filler audio if STT + LLM + first TTS exceeds filler_timeout (1.8s)
        filler_played = asyncio.Event()

        async def _filler_watchdog() -> None:
            await asyncio.sleep(filler_timeout)
            filler_played.set()
            filler_bytes = load_fallback_audio("filler")
            await play_ulaw_clip(filler_bytes, mark_label="filler")

        watchdog_task = asyncio.create_task(_filler_watchdog())

        try:
            t_stt0 = time.perf_counter()
            stt_res = await sarvam_stt(utterance_ulaw)
            stt_ms = (time.perf_counter() - t_stt0) * 1000.0
            if timestamps["first_stt"] is None:
                timestamps["first_stt"] = utc_now_iso()

            user_text = stt_res.get("transcript", "").strip()
            if not user_text:
                watchdog_task.cancel()
                return

            transcript.append({"role": "caller", "text": user_text, "ts": utc_now_iso()})

            t_llm0 = time.perf_counter()
            reply_text = await current_agent.process_user_turn(user_text)
            llm_ms = (time.perf_counter() - t_llm0) * 1000.0
            timestamps["llm_done"] = utc_now_iso()

            transcript.append(
                {
                    "role": "assistant",
                    "text": reply_text,
                    "verified": current_agent.state["is_verified"],
                    "ts": utc_now_iso(),
                }
            )

            # Cancel filler watchdog before starting speech output
            watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog_task

            lang_code = "hi-IN" if current_agent.state.get("language") == "hi" else "en-IN"
            t_tts0 = time.perf_counter()
            active_tts_task = asyncio.create_task(speak_text(reply_text, lang_hint=lang_code))
            await active_tts_task
            tts_ms = (time.perf_counter() - t_tts0) * 1000.0

            total_ms = (time.perf_counter() - turn_start) * 1000.0
            timestamps["turns"].append(
                {
                    "stt_ms": round(stt_ms, 1),
                    "llm_ms": round(llm_ms, 1),
                    "tts_ms": round(tts_ms, 1),
                    "total_ms": round(total_ms, 1),
                    "filler_triggered": filler_played.is_set(),
                }
            )
            last_activity_monotonic = time.monotonic()

        except asyncio.CancelledError:
            watchdog_task.cancel()
            transcript.append({"role": "system", "text": "[barge-in interrupted]", "ts": utc_now_iso()})
        except (SpeechServiceError, AgentServiceError, Exception) as exc:
            watchdog_task.cancel()
            err_str = f"{type(exc).__name__}: {exc}"
            logger.error("Turn error on call %s: %s", call_id, err_str)
            errors.append(err_str)
            outcome = "error_fallback"
            fallback_audio = load_fallback_audio("fallback_error")
            with contextlib.suppress(Exception):
                await play_ulaw_clip(fallback_audio, mark_label="fallback_error")
            last_activity_monotonic = time.monotonic()

    async def silence_monitor_loop() -> None:
        nonlocal last_activity_monotonic
        while True:
            await asyncio.sleep(1.0)
            if not is_bot_speaking and (time.monotonic() - last_activity_monotonic) >= still_there_timeout:
                still_there = load_fallback_audio("still_there")
                with contextlib.suppress(Exception):
                    await play_ulaw_clip(still_there, mark_label="still_there")
                last_activity_monotonic = time.monotonic()

    silence_task = asyncio.create_task(silence_monitor_loop())
    turn_task: Optional[asyncio.Task] = None

    try:
        while True:
            raw_msg = await websocket.receive_text()
            data = json.loads(raw_msg)
            event = data.get("event")

            if event == "connected":
                continue

            if event == "start":
                start_meta = data.get("start") or {}
                stream_sid = start_meta.get("streamSid") or stream_sid
                custom = start_meta.get("customParameters") or {}
                direction = custom.get("direction") or direction
                caller_phone = custom.get("caller_phone") or caller_phone
                student_id = custom.get("student_id") or student_id
                call_id = custom.get("call_id") or start_meta.get("callSid") or call_id

                current_agent = init_agent_if_needed()
                greeting = current_agent.get_initial_greeting()
                transcript.append({"role": "assistant", "text": greeting, "ts": utc_now_iso()})
                try:
                    active_tts_task = asyncio.create_task(speak_text(greeting, lang_hint="en-IN", mark_label="greeting"))
                    await active_tts_task
                except (SpeechServiceError, Exception) as exc:
                    errors.append(f"Greeting TTS error: {exc}")
                    await play_ulaw_clip(load_fallback_audio("fallback_error"), mark_label="fallback_error")
                last_activity_monotonic = time.monotonic()

            elif event == "media":
                media = data.get("media") or {}
                payload_b64 = media.get("payload") or ""
                if not payload_b64:
                    continue
                ulaw_chunk = base64.b64decode(payload_b64)

                # Barge-in check while bot is speaking
                if is_bot_speaking and vad.is_barge_in(ulaw_chunk):
                    logger.info("Barge-in detected on call %s -> clearing TTS", call_id)
                    await cancel_bot_speech()
                    vad.reset()
                    last_activity_monotonic = time.monotonic()
                    continue

                utterance, is_voice = vad.process_chunk(ulaw_chunk)
                if is_voice:
                    last_activity_monotonic = time.monotonic()

                if utterance:
                    if turn_task and not turn_task.done():
                        turn_task.cancel()
                    turn_task = asyncio.create_task(handle_utterance(utterance))

            elif event == "text_turn":
                # Convenience JSON event for deterministic text/latency testing over WS
                user_text = str(data.get("text") or "").strip()
                if user_text:
                    current_agent = init_agent_if_needed()
                    t0 = time.perf_counter()
                    try:
                        reply = await current_agent.process_user_turn(user_text)
                        llm_ms = (time.perf_counter() - t0) * 1000.0
                        transcript.append({"role": "caller", "text": user_text, "ts": utc_now_iso()})
                        transcript.append({"role": "assistant", "text": reply, "ts": utc_now_iso()})
                        timestamps["turns"].append({"llm_ms": round(llm_ms, 1), "total_ms": round(llm_ms, 1)})
                        await websocket.send_json(
                            {
                                "event": "text_reply",
                                "text": reply,
                                "is_verified": current_agent.state["is_verified"],
                                "callback_logged": current_agent.state.get("callback_logged"),
                                "latency_ms": round(llm_ms, 1),
                            }
                        )
                    except Exception as exc:
                        errors.append(str(exc))
                        outcome = "error_fallback"
                        await websocket.send_json({"event": "error_fallback", "detail": str(exc)})

            elif event == "stop":
                if outcome == "in_progress":
                    outcome = "completed"
                break

    except WebSocketDisconnect:
        if outcome == "in_progress":
            outcome = "caller_hangup"
    finally:
        silence_task.cancel()
        if turn_task and not turn_task.done():
            turn_task.cancel()
        if active_tts_task and not active_tts_task.done():
            active_tts_task.cancel()

        timestamps["hangup"] = utc_now_iso()
        if agent and agent.state.get("callback_logged") and outcome in {"completed", "caller_hangup", "in_progress"}:
            outcome = "callback_requested"
        elif outcome == "in_progress":
            outcome = "completed"

        sid_final = student_id
        if agent and agent.state.get("student_record"):
            sid_final = agent.state["student_record"]["student_id"]

        upsert_call_trace(
            call_id=call_id,
            direction=direction,
            student_id=sid_final,
            caller_phone=caller_phone,
            timestamps=timestamps,
            transcript=transcript,
            outcome=outcome,
            errors=errors,
        )
        logger.info("Call %s finished with outcome=%s (%d turns)", call_id, outcome, len(transcript))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
