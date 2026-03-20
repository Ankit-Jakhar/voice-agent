# ================================
# ASR Client — Parakeet TDT 0.6B MLX
# ================================
import tempfile
import os
import subprocess
import threading
import numpy as np

from mlx_audio.stt.utils import load_model
from mlx_audio.stt.generate import generate_transcription

ASR_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"

_model = None
_asr_lock = threading.Lock()


def load_asr():
    global _model
    print("Loading Parakeet TDT 0.6B model...")
    _model = load_model(ASR_MODEL)
    print("ASR ready!")


def _webm_to_wav(audio_bytes: bytes) -> str:
    """WebM → 16kHz mono WAV (for transcribe_bytes only)."""
    fd_in, in_path = tempfile.mkstemp(suffix='.webm')
    os.write(fd_in, audio_bytes)
    os.close(fd_in)
    out_path = in_path.replace('.webm', '.wav')

    result = subprocess.run([
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
        '-i', in_path,
        '-ar', '16000', '-ac', '1', '-sample_fmt', 's16',
        out_path
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"[ffmpeg error]: {result.stderr}")

    if os.path.exists(in_path):
        os.unlink(in_path)

    return out_path


def _transcribe_wav(wav_path: str) -> str:
    """WAV file → text. Language ENGLISH force kiya hai."""
    if _model is None:
        raise RuntimeError("ASR not loaded.")
    try:
        with _asr_lock:
            result = generate_transcription(
                model=_model,
                audio=wav_path,
                format="txt",
                verbose=False,
            )
        return result.text.strip() if result else ""
    except Exception as e:
        print(f"[ASR Error]: {e}")
        return ""


def transcribe_bytes(audio_bytes: bytes) -> str:
    """WebM bytes → text (ffmpeg conversion included)."""
    if _model is None:
        raise RuntimeError("ASR not loaded.")
    if not audio_bytes:
        return ""

    wav_path = _webm_to_wav(audio_bytes)
    try:
        return _transcribe_wav(wav_path)
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


def transcribe_array(audio_np: np.ndarray) -> str:
    """
    ✅ Already-converted float32 numpy array → text.
    VAD se aaya hua audio directly use karo — no extra ffmpeg call.
    """
    if _model is None:
        raise RuntimeError("ASR not loaded.")
    if len(audio_np) == 0:
        return ""

    # Numpy array ko WAV file mein save karo (soundfile nahi chahiye)
    fd, wav_path = tempfile.mkstemp(suffix='.wav')
    os.close(fd)

    try:
        # Simple WAV header manually likhna — no extra library needed
        import wave, struct
        audio_int16 = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(wav_path, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)       # 16-bit
            wf.setframerate(16000)   # 16kHz
            wf.writeframes(audio_int16.tobytes())

        return _transcribe_wav(wav_path)

    except Exception as e:
        print(f"[ASR transcribe_array Error]: {e}")
        return ""
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)