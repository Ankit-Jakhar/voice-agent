# ================================
# TTS Engine — Kokoro ONNX Wrapper
# ================================
import os
import sys
import numpy as np
import urllib.request
from kokoro_onnx import Kokoro, SAMPLE_RATE
from config import TTS_VOICE

BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
MODEL_URL  = f"{BASE_URL}/kokoro-v1.0.onnx"
VOICES_URL = f"{BASE_URL}/voices-v1.0.bin"
# Min sizes to detect partial/corrupt downloads
MIN_MODEL_SIZE  = 50 * 1024 * 1024   # ~326 MB actual
MIN_VOICES_SIZE = 50 * 1024 * 1024   # ~100 MB actual

_tts_model = None


def _download_if_needed(url: str, dest: str, min_size: int, label: str) -> str:
    """Download file if missing or corrupt (partial download guard)."""
    if os.path.exists(dest) and os.path.getsize(dest) < min_size:
        print(f"[TTS] {label} looks incomplete — re-downloading...")
        os.remove(dest)
    if not os.path.exists(dest):
        print(f"[TTS] Downloading {label} (first run only)...")
        def _progress(count, block, total):
            if total > 0:
                pct = min(count * block * 100 // total, 100)
                sys.stdout.write(f"\r{label}: {pct}%  ")
                sys.stdout.flush()
        urllib.request.urlretrieve(url, dest, _progress)
        print()
    return dest


def load_tts():
    """Load Kokoro ONNX TTS model once at startup."""
    global _tts_model
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "kokoro_onnx")
    os.makedirs(cache_dir, exist_ok=True)

    model_path  = _download_if_needed(MODEL_URL,  os.path.join(cache_dir, "kokoro-v1.0.onnx"), MIN_MODEL_SIZE,  "model")
    voices_path = _download_if_needed(VOICES_URL, os.path.join(cache_dir, "voices-v1.0.bin"),  MIN_VOICES_SIZE, "voices")

    print("Loading Kokoro ONNX TTS model...")
    _tts_model = Kokoro(model_path, voices_path)
    print(f"TTS ready — sample rate: {SAMPLE_RATE}Hz")


def speak(text: str) -> bytes:
    """Convert text to audio bytes (PCM int16)."""
    if _tts_model is None:
        raise RuntimeError("TTS not loaded. Call load_tts() first.")

    text = text.strip()
    if not text or text in ['.', ',', '!', '?']:
        return b""

    try:
        audio, _ = _tts_model.create(text, voice=TTS_VOICE, lang="en-us")
        audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        return audio_int16.tobytes()
    except AssertionError:
        print(f"[TTS Error] Voice '{TTS_VOICE}' not found — available: {list(_tts_model.voices.keys())[:5]}...")
        return b""
    except Exception as e:
        print(f"[TTS Generation Error]: {e}")
        return b""


def get_sample_rate() -> int:
    """Return TTS output sample rate."""
    return SAMPLE_RATE