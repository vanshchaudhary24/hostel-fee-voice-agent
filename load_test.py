"""Asyncio WebSocket load-test script for concurrent inbound phone streams.

Opens 25-50 concurrent simulated Twilio Media Stream WebSocket sessions to `/ws/call`,
streams sample 8kHz u-law speech + trailing silence frames, and measures p50/p95 latency.

Usage:
    # Terminal 1 (with ENABLE_MOCK_FALLBACK=true for offline testing, or real API keys):
    uvicorn server:app --host 0.0.0.0 --port 8000

    # Terminal 2:
    python load_test.py --concurrency 30 --url ws://localhost:8000/ws/call
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import time
import uuid

import numpy as np
import websockets

from speech import pcm16_array_to_ulaw


def _generate_sample_utterance_frames(speech_ms: int = 800, silence_ms: int = 800) -> list[str]:
    """Create 20ms Base64 u-law frames simulating speech followed by VAD silence."""
    sample_rate = 8000
    n_speech = int(sample_rate * speech_ms / 1000)
    t = np.arange(n_speech, dtype=np.float32) / sample_rate
    # Modulated voice-band tone (~220Hz + 440Hz) well above VAD threshold (450 RMS)
    sig = 0.25 * (0.6 * np.sin(2 * np.pi * 220 * t) + 0.4 * np.sin(2 * np.pi * 440 * t))
    speech_pcm = (sig * 32767.0).astype(np.int16)
    silence_pcm = np.zeros(int(sample_rate * silence_ms / 1000), dtype=np.int16)

    full_ulaw = pcm16_array_to_ulaw(np.concatenate([speech_pcm, silence_pcm]))
    chunk_size = 160  # 20ms @ 8kHz
    return [
        base64.b64encode(full_ulaw[i : i + chunk_size]).decode("ascii")
        for i in range(0, len(full_ulaw), chunk_size)
    ]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


async def simulate_single_call(
    idx: int,
    ws_url: str,
    frames: list[str],
    mode: str = "audio",
    timeout_sec: float = 20.0,
) -> dict[str, float | str | bool]:
    """Run one simulated inbound call over WebSocket and record response latency."""
    call_id = f"load-{idx:03d}-{uuid.uuid4().hex[:6]}"
    stream_sid = f"MZ-LOAD-{idx:03d}"
    phone = f"+9198765432{10 + (idx % 28):02d}"

    try:
        async with websockets.connect(ws_url, open_timeout=10.0) as ws:
            await ws.send(
                json.dumps(
                    {
                        "event": "start",
                        "start": {
                            "streamSid": stream_sid,
                            "callSid": call_id,
                            "customParameters": {
                                "direction": "inbound",
                                "caller_phone": phone,
                                "call_id": call_id,
                            },
                        },
                    }
                )
            )

            # Drain initial greeting frames until greeting mark arrives
            deadline = time.perf_counter() + timeout_sec
            while time.perf_counter() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout_sec)
                msg = json.loads(raw)
                if msg.get("event") == "mark" and (msg.get("mark") or {}).get("name") == "greeting":
                    break

            t_send_start = time.perf_counter()
            if mode == "text":
                await ws.send(json.dumps({"event": "text_turn", "text": "My room is A-101, what are my dues?"}))
                while time.perf_counter() < deadline:
                    raw = await asyncio.wait_for(ws.recv(), timeout=timeout_sec)
                    msg = json.loads(raw)
                    if msg.get("event") in {"text_reply", "error_fallback"}:
                        break
                latency_ms = (time.perf_counter() - t_send_start) * 1000.0
            else:
                for b64_frame in frames:
                    await ws.send(
                        json.dumps(
                            {
                                "event": "media",
                                "streamSid": stream_sid,
                                "media": {"payload": b64_frame},
                            }
                        )
                    )
                    await asyncio.sleep(0.015)

                t_utterance_sent = time.perf_counter()
                first_audio_at: float | None = None
                while time.perf_counter() < deadline:
                    raw = await asyncio.wait_for(ws.recv(), timeout=timeout_sec)
                    msg = json.loads(raw)
                    if msg.get("event") == "media" and first_audio_at is None:
                        first_audio_at = time.perf_counter()
                    elif msg.get("event") == "mark":
                        break
                latency_ms = ((first_audio_at or time.perf_counter()) - t_utterance_sent) * 1000.0

            await ws.send(json.dumps({"event": "stop", "streamSid": stream_sid}))
            return {"call_id": call_id, "ok": True, "latency_ms": latency_ms}
    except Exception as exc:
        return {"call_id": call_id, "ok": False, "latency_ms": 0.0, "error": str(exc)}


async def run_load_test(url: str, concurrency: int, mode: str) -> int:
    frames = _generate_sample_utterance_frames()
    print(f"Starting load test: {concurrency} concurrent WebSocket calls -> {url} (mode={mode})")
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[simulate_single_call(i, url, frames, mode=mode) for i in range(concurrency)]
    )
    elapsed = time.perf_counter() - t0

    ok_latencies = sorted(float(r["latency_ms"]) for r in results if r["ok"])
    failures = [r for r in results if not r["ok"]]

    print("\n--- Load Test Summary ---")
    print(f"Total calls      : {concurrency}")
    print(f"Succeeded        : {len(ok_latencies)}")
    print(f"Failed           : {len(failures)}")
    print(f"Total wall time  : {elapsed:.2f}s")
    if ok_latencies:
        print(f"Min latency      : {min(ok_latencies):.1f} ms")
        print(f"p50 latency      : {_percentile(ok_latencies, 50):.1f} ms")
        print(f"p95 latency      : {_percentile(ok_latencies, 95):.1f} ms")
        print(f"Max latency      : {max(ok_latencies):.1f} ms")
        print(f"Mean latency     : {statistics.mean(ok_latencies):.1f} ms")
    if failures:
        print("Sample errors:", [f.get("error") for f in failures[:5]])
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent WebSocket load tester for Hostel Voice Assistant")
    parser.add_argument("--url", default="ws://localhost:8000/ws/call", help="WebSocket endpoint URL")
    parser.add_argument("--concurrency", type=int, default=30, help="Number of concurrent calls (e.g., 25-50)")
    parser.add_argument("--mode", choices=["audio", "text"], default="audio", help="Stream u-law audio or text_turn")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_load_test(args.url, args.concurrency, args.mode)))


if __name__ == "__main__":
    main()
