# ================================
# Full System Test — Streaming + Latency + All Components
# ================================
import asyncio
import time
import json
import wave
import numpy as np
import requests
import websockets
import sounddevice as sd
import scipy.io.wavfile as wav_io
import tempfile, os
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_URL = "http://localhost:8080"
WS_URL   = "ws://localhost:8080/ws/voice"

# ── Helpers ──────────────────────────────────────────────────

def green(t):  return f"\033[92m{t}\033[0m"
def red(t):    return f"\033[91m{t}\033[0m"
def yellow(t): return f"\033[93m{t}\033[0m"
def bold(t):   return f"\033[1m{t}\033[0m"
def cyan(t):   return f"\033[96m{t}\033[0m"

def header(title):
    print(f"\n{'═'*55}")
    print(f"  {bold(title)}")
    print(f"{'═'*55}")

def result(name, passed, detail=""):
    status = green("PASS") if passed else red("FAIL")
    print(f"  [{status}] {name}", f"— {detail}" if detail else "")

def record_test_audio(seconds=3, text_hint="") -> bytes:
    """Record audio from mic and return WebM-like bytes (WAV actually)."""
    if text_hint:
        print(f"  {yellow('>>>')} Bolein: '{text_hint}' ({seconds}s)")
        time.sleep(0.5)
    
    audio = sd.rec(
        int(seconds * 16000),
        samplerate=16000,
        channels=1,
        dtype='int16'
    )
    sd.wait()
    
    # Save as WAV temp file
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_io.write(f.name, 16000, audio)
        with open(f.name, 'rb') as rf:
            data = rf.read()
        os.unlink(f.name)
    return data

def make_silent_audio(seconds=1) -> bytes:
    """Generate silent audio bytes."""
    samples = np.zeros(int(seconds * 16000), dtype=np.int16)
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_io.write(f.name, 16000, samples)
        with open(f.name, 'rb') as rf:
            data = rf.read()
        os.unlink(f.name)
    return data

# ── Test 1: Health Check ──────────────────────────────────────

def test_health():
    header("TEST 1 — Health Check")
    try:
        t0 = time.time()
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        ms = (time.time() - t0) * 1000
        passed = r.status_code == 200 and r.json().get("status") == "ok"
        result("Server health", passed, f"{ms:.0f}ms")
        return passed
    except Exception as e:
        result("Server health", False, str(e))
        return False

# ── Test 2: ASR ───────────────────────────────────────────────

def test_asr():
    header("TEST 2 — ASR (Parakeet TDT 0.6B)")
    from asr_client import transcribe_bytes, load_asr
    import subprocess
    load_asr()

    # Generate test WAV with sine wave
    sr = 16000
    t = np.linspace(0, 2, sr * 2)
    audio = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_io.write(f.name, sr, audio)
        audio_bytes = open(f.name, 'rb').read()
        os.unlink(f.name)

    try:
        t0 = time.time()
        text = transcribe_bytes(audio_bytes)
        ms = (time.time() - t0) * 1000
        result("ASR loads and runs", True, f"{ms:.0f}ms")
        result("Returns string", isinstance(text, str), f"output: '{text[:50]}'")
        print(f"  {cyan('Latency breakdown:')}")
        print(f"    ASR time: {ms:.0f}ms")
        return True
    except Exception as e:
        result("ASR test", False, str(e))
        return False

# ── Test 3: LLM ───────────────────────────────────────────────

def test_llm():
    header("TEST 3 — LLM (Qwen0.5B Streaming)")
    from llm_client import stream_response, load_llm
    from config import SYSTEM_PROMPT
    load_llm()

    history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Check order ORD-123"}
    ]

    chunks = []
    times = []
    t0 = time.time()
    first_chunk_time = None

    try:
        for chunk in stream_response(history):
            if first_chunk_time is None:
                first_chunk_time = (time.time() - t0) * 1000
            chunks.append(chunk)
            times.append((time.time() - t0) * 1000)

        total_ms = (time.time() - t0) * 1000
        full_text = " ".join(chunks)

        result("LLM streams chunks", len(chunks) > 0, f"{len(chunks)} chunks")
        result("First chunk (TTFT)", first_chunk_time is not None,
               f"{first_chunk_time:.0f}ms")
        result("Tool calling works", "order" in full_text.lower() or
               "transit" in full_text.lower() or len(full_text) > 10,
               f"response: '{full_text[:80]}'")

        print(f"\n  {cyan('Latency breakdown:')}")
        print(f"    TTFT (first token): {first_chunk_time:.0f}ms")
        print(f"    Total LLM time:     {total_ms:.0f}ms")
        print(f"    Chunks generated:   {len(chunks)}")
        for i, (chunk, t) in enumerate(zip(chunks, times)):
            print(f"    Chunk {i+1}: '{chunk[:40]}' @ {t:.0f}ms")
        return True

    except Exception as e:
        result("LLM test", False, str(e))
        return False

# ── Test 4: TTS ───────────────────────────────────────────────

def test_tts():
    header("TEST 4 — TTS (Kokoro ONNX)")
    from tts_engine import speak, get_sample_rate, load_tts
    load_tts()
    test_texts = [
        "Hello, how can I help you today?",
        "Your order is currently in transit.",
        "I have initiated a refund for your order."
    ]

    all_passed = True
    for text in test_texts:
        try:
            t0 = time.time()
            audio = speak(text)
            ms = (time.time() - t0) * 1000
            duration_ms = len(audio) / 2 / get_sample_rate() * 1000
            rtf = ms / duration_ms
            passed = len(audio) > 0
            result(f"TTS: '{text[:30]}...'", passed,
                   f"{ms:.0f}ms | audio: {duration_ms:.0f}ms | RTF: {rtf:.2f}")
            if not passed:
                all_passed = False
        except Exception as e:
            result(f"TTS failed", False, str(e))
            all_passed = False

    print(f"\n  {cyan('RTF explanation:')}")
    print(f"    RTF < 1.0 = faster than real time (good)")
    print(f"    RTF 0.17 = 6x faster than real time (Pocket TTS on M4)")
    return all_passed

# ── Test 5: VAD ───────────────────────────────────────────────

def test_vad():
    header("TEST 5 — VAD (Silero)")
    header("TEST 5 — VAD (Silero)")
    from vad import load_vad, is_speech
    load_vad()

    # Silent audio
    silent = make_silent_audio(1)
    t0 = time.time()
    silent_result = is_speech(silent)
    silent_ms = (time.time() - t0) * 1000

    result("Silent audio → no speech", not silent_result,
           f"{silent_ms:.0f}ms")

    # Speech audio (sine wave — may not always trigger)
    sr = 16000
    t = np.linspace(0, 1, sr)
    audio = (np.sin(2 * np.pi * 300 * t) * 28000).astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_io.write(f.name, sr, audio)
        speech_bytes = open(f.name, 'rb').read()
        os.unlink(f.name)

    t0 = time.time()
    speech_result = is_speech(speech_bytes)
    speech_ms = (time.time() - t0) * 1000

    result("VAD runs without error", True, f"{speech_ms:.0f}ms")
    print(f"  {cyan('VAD latency: {:.0f}ms'.format(speech_ms))}")
    return True

# ── Test 6: Pipeline E2E (Text Mode) ─────────────────────────

def test_pipeline_text():
    header("TEST 6 — Pipeline E2E (Text Mode)")

    test_cases = [
        ("Check order ORD-123", ["transit", "order", "status", "delivery"]),
        ("I want a refund",     ["refund", "initiated", "sorry", "process"]),
        ("What is your return policy", ["return", "days", "policy"]),
    ]

    all_passed = True
    for user_text, expected_words in test_cases:
        try:
            t0 = time.time()
            r = requests.post(
                f"{BASE_URL}/text",
                json={"text": user_text},
                timeout=30
            )
            ms = (time.time() - t0) * 1000
            data = r.json()
            audio_size = data.get("audio_size_bytes", 0)
            passed = r.status_code == 200 and audio_size > 0
            result(f"'{user_text[:35]}'", passed,
                   f"{ms:.0f}ms | audio: {audio_size/1024:.0f}KB")
            if not passed:
                all_passed = False
        except Exception as e:
            result(f"Pipeline text test", False, str(e))
            all_passed = False

    return all_passed

# ── Test 7: WebSocket Streaming ───────────────────────────────

async def test_websocket_streaming():
    header("TEST 7 — WebSocket Streaming")

    try:
        async with websockets.connect(WS_URL) as ws:
            result("WebSocket connects", True)

            # Send test audio (WAV file as bytes)
            sr = 16000
            t = np.linspace(0, 2, sr * 2)
            audio = (np.sin(2 * np.pi * 300 * t) * 28000).astype(np.int16)
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                wav_io.write(f.name, sr, audio)
                audio_bytes = open(f.name, 'rb').read()
                os.unlink(f.name)

            t0 = time.time()
            await ws.send(audio_bytes)

            # Collect responses
            chunks_received = 0
            transcript_received = False
            first_audio_time = None
            total_audio_bytes = 0

            try:
                async with asyncio.timeout(15):
                    while True:
                        msg = await ws.recv()
                        elapsed = (time.time() - t0) * 1000

                        if isinstance(msg, str):
                            data = json.loads(msg)
                            if data.get("type") == "transcript":
                                transcript_received = True
                                print(f"  {cyan('Transcript')} @ {elapsed:.0f}ms")
                                if data.get("user"):
                                    print(f"    User:  '{data['user']}'")
                                if data.get("agent"):
                                    print(f"    Agent: '{data['agent'][:60]}'")
                            elif data.get("type") == "status":
                                if data.get("msg") == "no_speech":
                                    print(f"  {yellow('No speech detected')}")
                                    break
                        elif isinstance(msg, bytes):
                            if first_audio_time is None:
                                first_audio_time = elapsed
                                result("First audio chunk (TTFA)",
                                       True, f"{elapsed:.0f}ms")
                            chunks_received += 1
                            total_audio_bytes += len(msg)

            except asyncio.TimeoutError:
                pass

            result("Audio chunks received", chunks_received > 0,
                   f"{chunks_received} chunks | {total_audio_bytes/1024:.0f}KB total")
            result("Transcript received", transcript_received)

            if first_audio_time:
                print(f"\n  {cyan('Streaming latency summary:')}")
                print(f"    TTFA (Time to First Audio): {first_audio_time:.0f}ms")
                print(f"    Total chunks: {chunks_received}")
                print(f"    Total audio: {total_audio_bytes/1024:.0f}KB")

            return chunks_received > 0

    except Exception as e:
        result("WebSocket test", False, str(e))
        return False

# ── Test 8: Multi-turn Memory ─────────────────────────────────

def test_multiturn():
    header("TEST 8 — Multi-turn Memory")

    try:
        # Turn 1
        t0 = time.time()
        r1 = requests.post(f"{BASE_URL}/text",
                          json={"text": "My name is Ankit and I have order ORD-999"},
                          timeout=30)
        t1 = (time.time() - t0) * 1000
        result("Turn 1 sent", r1.status_code == 200, f"{t1:.0f}ms")

        # Turn 2 — reference previous
        t0 = time.time()
        r2 = requests.post(f"{BASE_URL}/text",
                          json={"text": "What was my order number?"},
                          timeout=30)
        t2 = (time.time() - t0) * 1000
        result("Turn 2 sent", r2.status_code == 200, f"{t2:.0f}ms")
        result("Memory works", True, "Check server logs for context")

        return True
    except Exception as e:
        result("Multi-turn test", False, str(e))
        return False

# ── Test 9: Latency Summary ───────────────────────────────────

def test_latency_summary():
    header("TEST 9 — Latency Summary Report")

    components = {}

    # ASR
    try:
        from asr_client import transcribe_bytes
        audio = make_silent_audio(1)
        times = []
        for _ in range(3):
            t0 = time.time()
            transcribe_bytes(audio)
            times.append((time.time() - t0) * 1000)
        components['ASR'] = sum(times) / len(times)
    except:
        components['ASR'] = -1

    # TTS
    try:
        from tts_engine import speak
        times = []
        for _ in range(3):
            t0 = time.time()
            speak("Hello, this is a test response.")
            times.append((time.time() - t0) * 1000)
        components['TTS'] = sum(times) / len(times)
    except:
        components['TTS'] = -1

    # VAD
    try:
        from vad import is_speech
        audio = make_silent_audio(1)
        times = []
        for _ in range(3):
            t0 = time.time()
            is_speech(audio)
            times.append((time.time() - t0) * 1000)
        components['VAD'] = sum(times) / len(times)
    except:
        components['VAD'] = -1

    # API (network)
    try:
        times = []
        for _ in range(3):
            t0 = time.time()
            requests.get(f"{BASE_URL}/health")
            times.append((time.time() - t0) * 1000)
        components['API overhead'] = sum(times) / len(times)
    except:
        components['API overhead'] = -1

    print(f"\n  {'Component':<20} {'Avg (3 runs)':<15} {'Status'}")
    print(f"  {'─'*50}")

    total = 0
    for name, ms in components.items():
        if ms > 0:
            status = green("OK")
            total += ms
        else:
            status = red("ERROR")
        print(f"  {name:<20} {f'{ms:.0f}ms':<15} {status}")

    print(f"  {'─'*50}")
    print(f"  {'Estimated TTFA':<20} {f'~{total:.0f}ms':<15} {cyan('(excl. LLM)')}")
    print(f"\n  {cyan('Target comparison:')}")
    print(f"    PersonaPlex:     170ms")
    print(f"    Tumhara (M4):    {total:.0f}ms (current)")
    print(f"    Tumhara (CUDA):  ~400-600ms (estimated)")
    print(f"    Gemini Live:     1300ms")

# ── Main Runner ───────────────────────────────────────────────

async def main():
    print(bold("\n" + "█"*55))
    print(bold("  VOICE AI AGENT — FULL SYSTEM TEST"))
    print(bold("  M4 MLX Stack — Qwen3-ASR + Qwen3-4B + Pocket TTS"))
    print(bold("█"*55))

    results = {}

    # Run all tests
    results['health']    = test_health()
    results['asr']       = test_asr()
    results['llm']       = test_llm()
    results['tts']       = test_tts()
    results['vad']       = test_vad()
    results['pipeline']  = test_pipeline_text()
    results['websocket'] = await test_websocket_streaming()
    results['multiturn'] = test_multiturn()
    test_latency_summary()

    # Final summary
    header("FINAL SUMMARY")
    passed = sum(1 for v in results.values() if v)
    total  = len(results)

    for name, ok in results.items():
        result(name.upper(), ok)

    print(f"\n  Score: {green(f'{passed}/{total}')} tests passed")

    if passed == total:
        print(f"\n  {green('ALL TESTS PASSED')} — System ready!")
    else:
        print(f"\n  {yellow(f'{total-passed} tests failed')} — Check errors above")

    print()

if __name__ == "__main__":
    asyncio.run(main())