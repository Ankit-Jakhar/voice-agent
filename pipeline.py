# ================================
# Pipeline — ASR → LLM streaming → TTS
# ================================
import asyncio
from config import SYSTEM_PROMPT, MAX_HISTORY_TURNS
from asr_client import transcribe_array
from llm_client import stream_response
from tts_engine import speak
from vad import _webm_to_pcm


class VoiceAgentPipeline:
    """One instance per WebSocket session."""

    def __init__(self):
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        print("[Pipeline] New session started")

    def _trim_history(self):
        system = self.history[0]
        rest = self.history[1:]
        if len(rest) > MAX_HISTORY_TURNS * 2:
            rest = rest[-(MAX_HISTORY_TURNS * 2):]
        self.history = [system] + rest

    # ─────────────────────────────────────────────
    # VOICE TURN
    # ─────────────────────────────────────────────
    async def process_turn(self, audio_bytes: bytes):
        loop = asyncio.get_running_loop()

        print("[Pipeline] Converting audio...")
        audio_np = await loop.run_in_executor(None, _webm_to_pcm, audio_bytes)
        if len(audio_np) == 0:
            print("[Pipeline] Empty audio — skipping")
            return

        print("[Pipeline] Transcribing...")
        user_text = await loop.run_in_executor(None, transcribe_array, audio_np)
        if not user_text or not user_text.strip():
            print("[Pipeline] Empty transcription — skipping")
            return

        print(f"[Pipeline] User: '{user_text}'")
        self.history.append({"role": "user", "content": user_text})

        async for item in self._llm_tts_stream(user_text, loop):
            yield item

    # ─────────────────────────────────────────────
    # VOICE TURN (pre-decoded) — no double ffmpeg
    # ─────────────────────────────────────────────
    async def process_turn_array(self, audio_np):
        """Pre-decoded float32 numpy array — skips ffmpeg decode step."""
        loop = asyncio.get_running_loop()
        if len(audio_np) == 0:
            print("[Pipeline] Empty audio — skipping")
            return

        print("[Pipeline] Transcribing...")
        user_text = await loop.run_in_executor(None, transcribe_array, audio_np)
        if not user_text or not user_text.strip():
            print("[Pipeline] Empty transcription — skipping")
            return

        print(f"[Pipeline] User: '{user_text}'")
        self.history.append({"role": "user", "content": user_text})
        self._trim_history()

        async for item in self._llm_tts_stream(user_text, loop):
            yield item

    # ─────────────────────────────────────────────
    # TEXT TURN — /text endpoint ke liye
    # ─────────────────────────────────────────────
    def process_text_turn(self, user_text: str) -> bytes:
        """Synchronous — FastAPI thread pool mein chalta hai."""

        async def _collect():
            loop = asyncio.get_running_loop()
            self.history.append({"role": "user", "content": user_text})
            full_audio = b""
            async for _, _, audio_chunk in self._llm_tts_stream(user_text, loop):
                full_audio += audio_chunk
            return full_audio

        return asyncio.run(_collect())

    # ─────────────────────────────────────────────
    # LLM + TTS CORE
    # ─────────────────────────────────────────────
    async def _llm_tts_stream(self, user_text: str, loop):
        llm_queue = asyncio.Queue()
        audio_queue = asyncio.Queue()
        full_response = []

        async def llm_producer():
            print("[LLM] Starting...")
            try:
                def _run():
                    count = 0
                    for chunk in stream_response(self.history):
                        count += 1
                        print(f"[LLM] Chunk {count}: '{chunk[:40]}'")
                        loop.call_soon_threadsafe(llm_queue.put_nowait, chunk)
                    print(f"[LLM] Done — {count} chunks")
                    loop.call_soon_threadsafe(llm_queue.put_nowait, None)
                await loop.run_in_executor(None, _run)
            except Exception as e:
                print(f"[LLM Error]: {e}")
                import traceback; traceback.print_exc()
                loop.call_soon_threadsafe(llm_queue.put_nowait, None)

        async def tts_consumer():
            print("[TTS] Starting...")
            try:
                while True:
                    chunk = await llm_queue.get()
                    if chunk is None:
                        print("[TTS] Done")
                        await audio_queue.put(None)
                        break
                    full_response.append(chunk)
                    try:
                        audio = await loop.run_in_executor(None, speak, chunk)
                        print(f"[TTS] Audio: {len(audio)} bytes")
                        await audio_queue.put((chunk, audio))
                    except Exception as e:
                        print(f"[TTS Speak Error]: {e}")
            except Exception as e:
                print(f"[TTS Consumer Error]: {e}")
                await audio_queue.put(None)

        t1 = asyncio.create_task(llm_producer())
        t2 = asyncio.create_task(tts_consumer())

        try:
            print("[Pipeline] Waiting for audio...")
            while True:
                try:
                    item = await asyncio.wait_for(audio_queue.get(), timeout=30.0)
                except asyncio.TimeoutError:
                    print("[Pipeline] TIMEOUT — LLM ya TTS hang hua!")
                    break

                if item is None:
                    print("[Pipeline] Stream complete ✓")
                    break

                chunk_text, audio_chunk = item
                # Always yield text — audio can be empty (TTS failed/skipped)
                yield user_text, chunk_text, audio_chunk

        except asyncio.CancelledError:
            print("[Pipeline] Cancelled — barge-in")
            t1.cancel()
            t2.cancel()
            if full_response:
                self.history.append({
                    "role": "assistant",
                    "content": "".join(full_response).strip()
                })
            raise

        except Exception as e:
            print(f"[Pipeline] Error: {e}")
            import traceback; traceback.print_exc()
            t1.cancel()
            t2.cancel()

        if full_response:
            self.history.append({
                "role": "assistant",
                "content": "".join(full_response).strip()
            })
            self._trim_history()
        else:
            print("[Pipeline] WARNING: Koi response nahi aaya!")
            # User message wapas hatao — history corrupt na ho
            if self.history and self.history[-1]["role"] == "user":
                self.history.pop()