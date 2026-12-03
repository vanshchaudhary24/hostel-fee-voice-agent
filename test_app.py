"""Automated verification tests covering all Phase 1-5 requirements."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import database
import speech
from agent import AgentServiceError, HostelCallAgent, build_system_prompt
from server import app


@pytest.fixture()
def temp_db(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_hostel.db")
    monkeypatch.setenv("DB_PATH", db_file)
    monkeypatch.setenv("ENABLE_MOCK_FALLBACK", "true")
    monkeypatch.setenv("STATIC_AUDIO_DIR", str(tmp_path / "static_audio"))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    database.DEFAULT_DB_PATH = db_file
    speech.STATIC_AUDIO_DIR = tmp_path / "static_audio"
    database.init_db(db_path=db_file, seed=True)
    return db_file


def test_database_wal_and_seed_counts(temp_db):
    with database.get_connection(temp_db) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"
    students = database.list_students(db_path=temp_db)
    faqs = database.list_faqs(db_path=temp_db)
    assert len(students) >= 25
    assert len(faqs) >= 10


def test_outbound_dedup_and_retry_scheduling(temp_db):
    res1 = database.enqueue_outbound_calls(
        campaign_id="camp-1",
        student_ids=["STU001", "STU002", "STU003", "STU005", "STU006"],
        call_date="2026-12-03",
        db_path=temp_db,
    )
    assert len(res1["enqueued"]) == 5
    assert res1["skipped_duplicates"] == []

    # Duplicate trigger on same campaign + date must be blocked
    res2 = database.enqueue_outbound_calls(
        campaign_id="camp-1",
        student_ids=["STU001", "STU002"],
        call_date="2026-12-03",
        db_path=temp_db,
    )
    assert len(res2["enqueued"]) == 0
    assert set(res2["skipped_duplicates"]) == {"STU001", "STU002"}

    # Mark dialing and simulate failed/busy status -> schedules retry
    qid = res1["enqueued"][0]["queue_id"]
    database.mark_outbound_dialing(qid, call_sid="CA_TEST_1", db_path=temp_db)
    updated = database.update_outbound_call_status(
        call_sid="CA_TEST_1",
        call_status="no-answer",
        retry_delay_minutes=15,
        db_path=temp_db,
    )
    assert updated is not None
    assert updated["status"] == "retry_scheduled"
    assert updated["attempt_count"] == 1
    assert updated["next_retry_at"] is not None


def test_audio_roundtrip_and_vad(temp_db):
    # Generate 1600 samples (200ms) @ 8kHz sine wave -> u-law -> WAV 16k -> u-law 8k
    t = np.arange(3200, dtype=np.float32) / 8000.0
    pcm = (0.4 * np.sin(2 * np.pi * 440 * t) * 32767.0).astype(np.int16)
    ulaw = speech.pcm16_array_to_ulaw(pcm)
    assert len(ulaw) == 3200

    wav16 = speech.ulaw_8k_to_wav_16k(ulaw)
    assert wav16[:4] == b"RIFF"

    ulaw_back = speech.wav_bytes_to_ulaw_8k(wav16)
    assert len(ulaw_back) == pytest.approx(3200, abs=16)

    # Test EnergyVAD emits utterance after 600ms silence
    vad = speech.EnergyVAD(energy_threshold=450, silence_ms=600, min_speech_ms=200)
    speech_chunk = ulaw[:160]
    silence_chunk = speech.pcm16_array_to_ulaw(np.zeros(160, dtype=np.int16))

    for _ in range(15):  # 300ms speech
        utt, active = vad.process_chunk(speech_chunk)
        assert utt is None
        assert active is True

    emitted = None
    for _ in range(35):  # 700ms silence
        utt, _ = vad.process_chunk(silence_chunk)
        if utt is not None:
            emitted = utt
            break
    assert emitted is not None

    # Test fallback audio generation
    paths = asyncio.run(speech.ensure_fallback_audio_files(Path(temp_db).parent / "static_audio"))
    assert set(paths.keys()) == {"filler", "still_there", "fallback_error"}
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0


@pytest.mark.asyncio
async def test_inbound_verification_gate_and_callback_tool(temp_db):
    # STU001: Aarav Sharma, phone +919876543210, room A-101, due 18500
    agent = HostelCallAgent(
        call_id="in-verify-01",
        direction="inbound",
        caller_phone="+919876543210",
        db_path=temp_db,
    )
    assert agent.state["is_verified"] is False

    # Prompt MUST NOT expose due_amount before verification
    unverified_prompt = build_system_prompt(agent.state, db_path=temp_db)
    assert "18,500" not in unverified_prompt
    assert "18500" not in unverified_prompt

    # Turn 1: ask dues before giving room number -> refused
    r1 = await agent.process_user_turn("How much is my hostel fee due?")
    assert agent.state["is_verified"] is False
    assert "18,500" not in r1
    assert "room" in r1.lower() or "student id" in r1.lower()

    # Turn 2: verify with room number A-101 -> dues revealed
    r2 = await agent.process_user_turn("My room number is A-101, tell me my dues")
    assert agent.state["is_verified"] is True
    assert "18,500" in r2

    # Turn 3: out-of-scope Wi-Fi question -> logs callback ticket in SQLite
    r3 = await agent.process_user_turn("My hostel Wi-Fi router is broken, please fix it")
    assert "callback" in r3.lower()
    callbacks = database.list_callback_requests(db_path=temp_db)
    assert len(callbacks) == 1
    assert "wi-fi" in callbacks[0]["reason"].lower()


def test_api_campaign_and_websocket_flow(temp_db):
    with TestClient(app) as client:
        # 1. Trigger outbound batch of 5 students
        resp = client.post(
            "/api/campaigns/trigger",
            json={
                "campaign_id": "test-camp-batch",
                "student_ids": ["STU001", "STU002", "STU003", "STU005", "STU006"],
                "call_date": "2026-12-03",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["dialed_count"] == 5

        # 2. Duplicate trigger blocked
        resp_dup = client.post(
            "/api/campaigns/trigger",
            json={
                "campaign_id": "test-camp-batch",
                "student_ids": ["STU001", "STU002"],
                "call_date": "2026-12-03",
            },
        )
        assert resp_dup.status_code == 200
        assert resp_dup.json()["dialed_count"] == 0
        assert len(resp_dup.json()["skipped_duplicates"]) == 2

        # 3. Simulate Twilio status callback busy -> schedules retry
        first_sid = body["calls"][0]["call_sid"]
        cb = client.post(
            "/api/status-callback",
            data={"CallSid": first_sid, "CallStatus": "busy"},
        )
        assert cb.status_code == 200
        assert cb.json()["updated"]["status"] == "retry_scheduled"

        # 4. TwiML inbound check
        twiml = client.post("/twiml/inbound", data={"From": "+919876543210", "CallSid": "CA_IN_1"})
        assert twiml.status_code == 200
        assert "<Stream" in twiml.text

        # 5. WebSocket inbound call + barge-in + verification + trace persistence
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "event": "start",
                    "start": {
                        "streamSid": "MZ_TEST_1",
                        "callSid": "CA_WS_TEST_1",
                        "customParameters": {
                            "direction": "inbound",
                            "caller_phone": "+919876543210",
                            "call_id": "CA_WS_TEST_1",
                        },
                    },
                }
            )
            # Read greeting media frames until mark
            got_mark = False
            for _ in range(200):
                msg = ws.receive_json()
                if msg.get("event") == "mark":
                    got_mark = True
                    break
            assert got_mark

            # Text turn unverified -> verified -> callback
            ws.send_json({"event": "text_turn", "text": "What is my due amount?"})
            reply1 = ws.receive_json()
            assert reply1["is_verified"] is False

            ws.send_json({"event": "text_turn", "text": "Room A-101"})
            reply2 = ws.receive_json()
            assert reply2["is_verified"] is True
            assert "18,500" in reply2["text"]

            ws.send_json({"event": "stop", "streamSid": "MZ_TEST_1"})

        traces = client.get("/api/traces?direction=inbound").json()["traces"]
        assert any(t["call_id"] == "CA_WS_TEST_1" for t in traces)


def test_chaos_broken_api_key_plays_fallback_audio(temp_db, monkeypatch):
    """When ENABLE_MOCK_FALLBACK=false and API key is broken, WS plays fallback_error.ulaw."""
    monkeypatch.setenv("ENABLE_MOCK_FALLBACK", "false")
    monkeypatch.setenv("SARVAM_API_KEY", "broken-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "broken-key")

    with TestClient(app) as client:
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "event": "start",
                    "start": {
                        "streamSid": "MZ_CHAOS",
                        "callSid": "CA_CHAOS_1",
                        "customParameters": {
                            "direction": "inbound",
                            "caller_phone": "+919876543210",
                            "call_id": "CA_CHAOS_1",
                        },
                    },
                }
            )
            # Greeting TTS fails due to broken Sarvam key -> server must emit fallback_error mark
            events = []
            for _ in range(200):
                msg = ws.receive_json()
                events.append(msg)
                if msg.get("event") == "mark":
                    break
            assert any(e.get("event") == "media" for e in events)
            assert any((e.get("mark") or {}).get("name") == "fallback_error" for e in events)
            ws.send_json({"event": "stop", "streamSid": "MZ_CHAOS"})
