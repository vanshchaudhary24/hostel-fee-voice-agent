"""Speech pipeline: G.711 u-law <-> PCM16 audio transcoding, VAD, Sarvam AI STT/TTS, and fallback audio.

Uses vectorized NumPy for ITU-T G.711 u-law encoding/decoding (compatible with Python 3.13+,
where stdlib `audioop` was removed) and SciPy/NumPy resampling.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
import wave
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx
import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

STATIC_AUDIO_DIR = Path(os.getenv("STATIC_AUDIO_DIR", "static_audio"))

FALLBACK_PROMPTS: dict[str, tuple[str, str]] = {
    "filler": (
        "Ek second, main aapki details check kar raha hoon.",
        "hi-IN",
    ),
    "still_there": (
        "Hello? Kya aap line par hain? Are you still there?",
        "hi-IN",
    ),
    "fallback_error": (
        "Maaf kijiye, abhi technical issue aa raha hai. Hum aapko jald hi callback karenge.",
        "hi-IN",
    ),
}


class SpeechServiceError(RuntimeError):
    """Raised when Sarvam STT/TTS fails or times out."""


# ---------------------------------------------------------------------------
# ITU-T G.711 u-law <-> Linear PCM16 (Vectorized NumPy)
# ---------------------------------------------------------------------------

def _build_ulaw_decode_table() -> np.ndarray:
    """Build 256-entry lookup table mapping u-law byte -> signed int16 PCM."""
    ulaw = np.arange(256, dtype=np.int32)
    ulaw_inv = (~ulaw) & 0xFF
    sign = ulaw_inv & 0x80
    exponent = (ulaw_inv >> 4) & 0x07
    mantissa = ulaw_inv & 0x0F
    magnitude = ((mantissa << 3) + 0x84) << exponent
    magnitude = magnitude - 0x84
    pcm = np.where(sign != 0, -magnitude, magnitude).astype(np.int16)
    return pcm


_ULAW_DECODE_LUT = _build_ulaw_decode_table()


def ulaw_to_pcm16_array(ulaw_bytes: bytes) -> np.ndarray:
    """Decode G.711 u-law bytes into a 1-D int16 NumPy array."""
    if not ulaw_bytes:
        return np.empty(0, dtype=np.int16)
    indices = np.frombuffer(ulaw_bytes, dtype=np.uint8)
    return _ULAW_DECODE_LUT[indices]


def ulaw_to_pcm16(ulaw_bytes: bytes) -> bytes:
    """Decode G.711 u-law bytes into little-endian PCM16 bytes."""
    return ulaw_to_pcm16_array(ulaw_bytes).tobytes()


def pcm16_array_to_ulaw(samples: np.ndarray) -> bytes:
    """Encode a 1-D int16 NumPy array into G.711 u-law bytes."""
    if samples.size == 0:
        return b""

    BIAS = 0x84
    CLIP = 32635

    pcm = samples.astype(np.int32)
    sign = np.where(pcm < 0, 0x80, 0x00)
    magnitude = np.abs(pcm)
    magnitude = np.minimum(magnitude, CLIP) + BIAS

    # Determine exponent (0..7) based on highest set bit in magnitude
    # magnitude is in [0x84, 32635 + 0x84] = [132, 32767]
    # Bit positions: exponent 0 -> bit 7 (128..255), ..., exponent 7 -> bit 14 (16384..32767)
    exp = np.zeros_like(magnitude)
    for e in range(7, 0, -1):
        mask = (magnitude >= (1 << (e + 7))) & (exp == 0)
        exp = np.where(mask, e, exp)

    mantissa = (magnitude >> (exp + 3)) & 0x0F
    ulaw_byte = (~(sign | (exp << 4) | mantissa)) & 0xFF
    return ulaw_byte.astype(np.uint8).tobytes()


def pcm16_to_ulaw(pcm_bytes: bytes) -> bytes:
    """Encode little-endian PCM16 bytes into G.711 u-law bytes."""
    if not pcm_bytes:
        return b""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    return pcm16_array_to_ulaw(samples)


def resample_pcm16_array(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D int16 audio array from src_rate to dst_rate."""
    if samples.size == 0 or src_rate == dst_rate:
        return samples.astype(np.int16, copy=False)
    from math import gcd

    g = gcd(src_rate, dst_rate)
    up = dst_rate // g
    down = src_rate // g
    resampled = resample_poly(samples.astype(np.float32), up, down)
    clipped = np.clip(np.rint(resampled), -32768, 32767)
    return clipped.astype(np.int16)


def ulaw_8k_to_wav_16k(ulaw_bytes: bytes) -> bytes:
    """Convert 8kHz G.711 u-law bytes into a 16kHz mono PCM16 WAV file in memory."""
    pcm_8k = ulaw_to_pcm16_array(ulaw_bytes)
    pcm_16k = resample_pcm16_array(pcm_8k, 8000, 16000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_16k.tobytes())
    return buf.getvalue()


def wav_bytes_to_ulaw_8k(wav_bytes: bytes) -> bytes:
    """Convert WAV bytes (any sample rate, mono/stereo, PCM16) to 8kHz G.711 u-law."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise SpeechServiceError(f"Unsupported WAV sample width: {sampwidth} bytes (expected 16-bit PCM)")

    samples = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)

    samples_8k = resample_pcm16_array(samples, framerate, 8000)
    return pcm16_array_to_ulaw(samples_8k)


def pcm_rms(ulaw_bytes: bytes) -> float:
    """Compute RMS energy of a u-law chunk on the int16 scale."""
    if not ulaw_bytes:
        return 0.0
    samples = ulaw_to_pcm16_array(ulaw_bytes).astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples)))


# ---------------------------------------------------------------------------
# Voice Activity Detection (VAD)
# ---------------------------------------------------------------------------

class EnergyVAD:
    """Energy-based VAD for 8kHz u-law phone streams.

    Buffers caller speech and emits a completed utterance after `silence_ms`
    of post-speech silence (default 600ms) or when `max_utterance_ms` is reached.
    """

    def __init__(
        self,
        energy_threshold: Optional[float] = None,
        silence_ms: Optional[int] = None,
        min_speech_ms: int = 240,
        max_utterance_ms: int = 12000,
    ) -> None:
        self.energy_threshold = energy_threshold or float(os.getenv("VAD_ENERGY_THRESHOLD", "450"))
        self.silence_ms = silence_ms or int(os.getenv("VAD_SILENCE_MS", "600"))
        self.min_speech_ms = min_speech_ms
        self.max_utterance_ms = max_utterance_ms

        self._buffer = bytearray()
        self._speaking = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._consecutive_voice_frames = 0

    def reset(self) -> None:
        self._buffer.clear()
        self._speaking = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._consecutive_voice_frames = 0

    def process_chunk(self, ulaw_chunk: bytes) -> tuple[Optional[bytes], bool]:
        """Process a u-law audio frame (typically 160 bytes = 20ms @ 8kHz).

        Returns:
            (completed_utterance_ulaw_or_None, is_active_speech_frame)
        """
        if not ulaw_chunk:
            return None, False

        chunk_ms = (len(ulaw_chunk) / 8000.0) * 1000.0
        rms = pcm_rms(ulaw_chunk)
        is_voice = rms >= self.energy_threshold

        if is_voice:
            self._consecutive_voice_frames += 1
            if not self._speaking:
                self._speaking = True
            self._buffer.extend(ulaw_chunk)
            self._speech_ms += chunk_ms
            self._silence_ms = 0.0
        else:
            self._consecutive_voice_frames = 0
            if self._speaking:
                self._buffer.extend(ulaw_chunk)
                self._silence_ms += chunk_ms

        if self._speaking:
            total_ms = (len(self._buffer) / 8000.0) * 1000.0
            if self._silence_ms >= self.silence_ms or total_ms >= self.max_utterance_ms:
                utterance = bytes(self._buffer)
                had_enough_speech = self._speech_ms >= self.min_speech_ms
                self.reset()
                if had_enough_speech:
                    return utterance, is_voice

        return None, is_voice

    def is_barge_in(self, ulaw_chunk: bytes) -> bool:
        """Detect intentional caller interruption while bot TTS is playing."""
        rms = pcm_rms(ulaw_chunk)
        # Slightly higher threshold + 3 consecutive frames (~60ms) avoids echo/click triggers
        if rms >= self.energy_threshold * 1.35:
            self._consecutive_voice_frames += 1
            if self._consecutive_voice_frames >= 3:
                return True
        else:
            self._consecutive_voice_frames = 0
        return False


# ---------------------------------------------------------------------------
# Text Utilities for Streaming TTS
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!।])\s+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def split_sentences(text: str) -> list[str]:
    """Split text into short spoken sentences on '.', '?', '!', and Hindi '।'."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts or [cleaned]


def detect_tts_language(text: str, preferred_lang: str = "auto") -> str:
    """Pick Sarvam BCP-47 language code ('hi-IN' or 'en-IN') for a text snippet."""
    if preferred_lang in {"hi-IN", "en-IN"}:
        return preferred_lang
    if _DEVANAGARI_RE.search(text):
        return "hi-IN"
    hinglish_markers = ("aap", "hai", "hain", "kya", "nahi", "kar", "ki", "ka", "ke", "mein", "bata", "kripya", "maaf")
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(words.intersection(hinglish_markers)) >= 2:
        return "hi-IN"
    return "en-IN"


# ---------------------------------------------------------------------------
# Sarvam AI STT & TTS Wrappers
# ---------------------------------------------------------------------------

def _is_mock_mode() -> bool:
    if os.getenv("ENABLE_MOCK_FALLBACK", "false").lower() == "true":
        return True
    return False


def _has_real_sarvam_key() -> bool:
    key = os.getenv("SARVAM_API_KEY", "").strip()
    return bool(key and not key.startswith("your-sarvam"))


async def sarvam_stt(
    ulaw_bytes: bytes,
    language_code: str = "unknown",
    timeout_sec: float = 8.0,
) -> dict[str, str]:
    """Transcribe 8kHz u-law audio via Sarvam AI STT (`saarika` / `saaras`)."""
    if _is_mock_mode() and not _has_real_sarvam_key():
        return {"transcript": "Mera room number A-101 hai, hostel fee kitni due hai?", "language_code": "hi-IN"}

    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key or api_key.startswith("your-sarvam"):
        raise SpeechServiceError("Missing or placeholder SARVAM_API_KEY")

    wav_bytes = ulaw_8k_to_wav_16k(ulaw_bytes)
    model = os.getenv("SARVAM_STT_MODEL", "saarika:v2")
    url = "https://api.sarvam.ai/speech-to-text"

    headers = {"api-subscription-key": api_key}
    data: dict[str, str] = {"model": model}
    if language_code and language_code != "unknown":
        data["language_code"] = language_code

    files = {"file": ("caller.wav", wav_bytes, "audio/wav")}

    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(url, headers=headers, data=data, files=files)
            if resp.status_code >= 400:
                raise SpeechServiceError(f"Sarvam STT HTTP {resp.status_code}: {resp.text[:250]}")
            payload = resp.json()
            transcript = (payload.get("transcript") or "").strip()
            lang = payload.get("language_code") or "en-IN"
            return {"transcript": transcript, "language_code": lang}
    except SpeechServiceError:
        raise
    except Exception as exc:
        raise SpeechServiceError(f"Sarvam STT request failed: {exc}") from exc


async def sarvam_tts(
    text: str,
    language_code: str = "auto",
    speaker: Optional[str] = None,
    timeout_sec: float = 8.0,
) -> bytes:
    """Synthesize text to 8kHz G.711 u-law bytes via Sarvam AI TTS (`bulbul`)."""
    if not text.strip():
        return b""

    if _is_mock_mode() and not _has_real_sarvam_key():
        return synthesize_comfort_tone_ulaw(duration_sec=min(1.8, max(0.5, len(text) * 0.03)))

    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key or api_key.startswith("your-sarvam"):
        raise SpeechServiceError("Missing or placeholder SARVAM_API_KEY")

    target_lang = detect_tts_language(text, language_code)
    model = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
    chosen_speaker = speaker or os.getenv("SARVAM_TTS_SPEAKER", "shubh")
    url = "https://api.sarvam.ai/text-to-speech"

    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }
    body = {
        "text": text[:2500],
        "target_language_code": target_lang,
        "speaker": chosen_speaker,
        "model": model,
        "speech_sample_rate": 8000,
        "pace": 1.0,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code >= 400:
                raise SpeechServiceError(f"Sarvam TTS HTTP {resp.status_code}: {resp.text[:250]}")
            payload = resp.json()
            audios = payload.get("audios") or []
            if not audios:
                raise SpeechServiceError("Sarvam TTS returned empty audios list")
            wav_bytes = base64.b64decode(audios[0])
            return wav_bytes_to_ulaw_8k(wav_bytes)
    except SpeechServiceError:
        raise
    except Exception as exc:
        raise SpeechServiceError(f"Sarvam TTS request failed: {exc}") from exc


async def stream_tts_sentences(
    text: str,
    language_code: str = "auto",
) -> AsyncIterator[bytes]:
    """Yield 8kHz u-law audio chunks sentence-by-sentence for low first-byte latency."""
    for sentence in split_sentences(text):
        ulaw = await sarvam_tts(sentence, language_code=language_code)
        if ulaw:
            yield ulaw


# ---------------------------------------------------------------------------
# Pre-generated Static Fallback Audio (.ulaw)
# ---------------------------------------------------------------------------

def synthesize_comfort_tone_ulaw(duration_sec: float = 0.8, freq_hz: float = 440.0) -> bytes:
    """Generate a soft, non-jarring comfort chime in 8kHz u-law for offline fallback."""
    sample_rate = 8000
    n_samples = int(sample_rate * duration_sec)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    # Gentle dual-tone envelope
    envelope = np.sin(np.pi * np.minimum(t / duration_sec, 1.0))
    wave_sig = 0.18 * envelope * (
        0.6 * np.sin(2 * np.pi * freq_hz * t) + 0.4 * np.sin(2 * np.pi * (freq_hz * 1.25) * t)
    )
    pcm16 = (wave_sig * 32767.0).astype(np.int16)
    return pcm16_array_to_ulaw(pcm16)


async def ensure_fallback_audio_files(audio_dir: Optional[Path] = None) -> dict[str, Path]:
    """Ensure filler.ulaw, still_there.ulaw, and fallback_error.ulaw exist on disk."""
    target_dir = audio_dir or STATIC_AUDIO_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    freq_map = {"filler": 440.0, "still_there": 523.25, "fallback_error": 392.0}

    for key, (prompt_text, lang_code) in FALLBACK_PROMPTS.items():
        file_path = target_dir / f"{key}.ulaw"
        paths[key] = file_path
        if file_path.exists() and file_path.stat().st_size > 0:
            continue

        ulaw_data: Optional[bytes] = None
        if _has_real_sarvam_key():
            try:
                ulaw_data = await sarvam_tts(prompt_text, language_code=lang_code)
                logger.info("Generated Sarvam fallback audio: %s (%d bytes)", file_path, len(ulaw_data))
            except Exception as exc:
                logger.warning("Could not synthesize %s via Sarvam (%s); using offline tone.", key, exc)

        if not ulaw_data:
            ulaw_data = synthesize_comfort_tone_ulaw(duration_sec=0.75, freq_hz=freq_map[key])
            logger.info("Generated offline fallback audio: %s (%d bytes)", file_path, len(ulaw_data))

        file_path.write_bytes(ulaw_data)

    return paths


def load_fallback_audio(name: str, audio_dir: Optional[Path] = None) -> bytes:
    """Read a pre-generated .ulaw fallback clip from disk (or synthesize on the fly)."""
    target_dir = audio_dir or STATIC_AUDIO_DIR
    file_path = target_dir / f"{name}.ulaw"
    if file_path.exists() and file_path.stat().st_size > 0:
        return file_path.read_bytes()
    return synthesize_comfort_tone_ulaw(duration_sec=0.75)
