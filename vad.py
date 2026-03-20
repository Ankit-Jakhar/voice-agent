# ================================
# VAD — Voice Activity Detection
# ================================
import numpy as np
import torch
import tempfile
import os
import subprocess
from silero_vad import load_silero_vad, get_speech_timestamps

_vad_model = None

# ADDED BY COPILOT: conservative thresholds for filtering stationary background noise.
MIN_AUDIO_SEC = 0.30
MIN_RMS = 0.006
NOISE_MULTIPLIER = 2.2
MIN_ACTIVE_RATIO = 0.015
STATIONARY_CV_THRESHOLD = 0.10

def load_vad():
    global _vad_model
    print("Loading VAD model...")
    _vad_model = load_silero_vad()
    print("VAD ready!")

def _webm_to_pcm(audio_bytes: bytes) -> np.ndarray:
    """Convert WebM bytes to 16kHz mono float32 numpy array using ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix='.webm', delete=False) as f:
        f.write(audio_bytes)
        in_path = f.name

    out_path = in_path.replace('.webm', '.pcm')

    try:
        subprocess.run([
            'ffmpeg', '-y',
            '-i', in_path,
            '-ar', '16000',
            '-ac', '1',
            '-f', 's16le',
            out_path
        ], capture_output=True)

        with open(out_path, 'rb') as f:
            pcm_bytes = f.read()

        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        return audio_np / 32768.0

    finally:
        os.unlink(in_path)
        if os.path.exists(out_path):
            os.unlink(out_path)


# ADDED BY COPILOT: remove DC offset and normalize loudness for stable VAD behavior.
def _normalize_audio(audio_np: np.ndarray) -> np.ndarray:
    if len(audio_np) == 0:
        return audio_np

    centered = audio_np - float(np.mean(audio_np))
    peak = float(np.max(np.abs(centered))) if len(centered) else 0.0
    if peak <= 1e-8:
        return centered

    normalized = centered / max(peak, 1e-8)
    return normalized.astype(np.float32)


# ADDED BY COPILOT: simple pre-emphasis improves speech/noise contrast (fan hum rejection).
def _pre_emphasis(audio_np: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    if len(audio_np) < 2:
        return audio_np
    out = np.empty_like(audio_np)
    out[0] = audio_np[0]
    out[1:] = audio_np[1:] - coeff * audio_np[:-1]
    return out


# ADDED BY COPILOT: detect stationary background-only segments (typical fan/AC noise).
def _is_stationary_background(audio_np: np.ndarray, sample_rate: int) -> bool:
    frame_len = max(1, int(0.03 * sample_rate))
    if len(audio_np) < frame_len * 4:
        return False

    trimmed = audio_np[: (len(audio_np) // frame_len) * frame_len]
    frames = trimmed.reshape(-1, frame_len)
    energies = np.mean(np.square(frames), axis=1)

    mean_energy = float(np.mean(energies))
    if mean_energy <= 1e-8:
        return True

    coeff_var = float(np.std(energies) / (mean_energy + 1e-8))
    return coeff_var < STATIONARY_CV_THRESHOLD


# ADDED BY COPILOT: estimate per-chunk noise floor for adaptive speech gating.
def _noise_floor(audio_np: np.ndarray, sample_rate: int) -> float:
    head = audio_np[: max(1, int(0.20 * sample_rate))]
    if len(head) == 0:
        return 0.0
    return float(np.percentile(np.abs(head), 65))

def is_speech(audio_bytes: bytes, sample_rate: int = 16000) -> bool:
    if _vad_model is None:
        raise RuntimeError("VAD not loaded.")

    try:
        # CHANGED BY COPILOT: old direct flow kept as comments.
        # audio_np = _webm_to_pcm(audio_bytes)
        # if len(audio_np) == 0:
        #     return False

        audio_np = _webm_to_pcm(audio_bytes)
        if len(audio_np) == 0:
            return False

        # ADDED BY COPILOT: reject too-short chunks to avoid random non-speech triggers.
        if len(audio_np) < int(MIN_AUDIO_SEC * sample_rate):
            print("[VAD] Audio too short — ignored")
            return False

        # ADDED BY COPILOT: normalize and emphasize speech band.
        proc_audio = _pre_emphasis(_normalize_audio(audio_np))

        # ADDED BY COPILOT: early reject very low-energy chunks (fan hiss, room noise).
        rms = float(np.sqrt(np.mean(np.square(proc_audio))))
        if rms < MIN_RMS:
            print(f"[VAD] Low RMS ({rms:.5f}) — background noise")
            return False

        # ADDED BY COPILOT: reject stationary background-like chunks before VAD.
        if _is_stationary_background(proc_audio, sample_rate):
            print("[VAD] Stationary background detected — ignored")
            return False

        # ADDED BY COPILOT: adaptive activity mask to reject constant hum.
        floor = _noise_floor(proc_audio, sample_rate)
        active_ratio = float(np.mean(np.abs(proc_audio) > (floor * NOISE_MULTIPLIER + 1e-6)))
        if active_ratio < MIN_ACTIVE_RATIO:
            print(f"[VAD] Active ratio too low ({active_ratio:.4f}) — ignored")
            return False

        # CHANGED BY COPILOT: old tensor source preserved as comment.
        # audio_tensor = torch.from_numpy(audio_np)
        audio_tensor = torch.from_numpy(proc_audio)

        # CHANGED BY COPILOT: old Silero thresholds preserved as comments.
        # timestamps = get_speech_timestamps(
        #     audio_tensor,
        #     _vad_model,
        #     sampling_rate=sample_rate,
        #     threshold=0.5,
        #     min_speech_duration_ms=400,
        #     min_silence_duration_ms=500,
        # )
        timestamps = get_speech_timestamps(
            audio_tensor,
            _vad_model,
            sampling_rate=sample_rate,
            threshold=0.62,
            min_speech_duration_ms=260,
            min_silence_duration_ms=320,
        )
        print(f"[VAD] Found {len(timestamps)} speech segments")
        return len(timestamps) > 0

    except Exception as e:
        print(f"[VAD] Error: {e} — allowing through")
        return True  # error pe allow karo, block mat karo
def is_speech_from_array(audio_np: np.ndarray, sample_rate: int = 16000) -> bool:
    """Already-converted numpy array pe VAD run karo — no ffmpeg."""
    if _vad_model is None:
        raise RuntimeError("VAD not loaded.")
    try:
        if len(audio_np) < int(MIN_AUDIO_SEC * sample_rate):
            return False
        proc_audio = _pre_emphasis(_normalize_audio(audio_np))
        rms = float(np.sqrt(np.mean(np.square(proc_audio))))
        if rms < MIN_RMS:
            return False
        if _is_stationary_background(proc_audio, sample_rate):
            return False
        floor = _noise_floor(proc_audio, sample_rate)
        active_ratio = float(np.mean(np.abs(proc_audio) > (floor * NOISE_MULTIPLIER + 1e-6)))
        if active_ratio < MIN_ACTIVE_RATIO:
            return False
        audio_tensor = torch.from_numpy(proc_audio)
        timestamps = get_speech_timestamps(
            audio_tensor, _vad_model, sampling_rate=sample_rate,
            threshold=0.62, min_speech_duration_ms=260, min_silence_duration_ms=320,
        )
        return len(timestamps) > 0
    except Exception as e:
        print(f"[VAD] Error: {e}")
        return True # error pe allow karo, block mat karo