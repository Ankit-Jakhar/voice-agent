# ================================
# Server — FastAPI WebSocket Entry Point
# ================================
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import json

from vad import load_vad, is_speech_from_array, _webm_to_pcm
from llm_client import load_llm
from tts_engine import load_tts
from pipeline import VoiceAgentPipeline
from asr_client import load_asr


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading models — please wait...")
    load_tts()
    load_llm()
    load_vad()
    load_asr()
    print("All models loaded! Server ready.")
    yield
    print("Server shutting down.")


app = FastAPI(title="Voice AI Agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok"})


@app.post("/text")
def text_endpoint(payload: dict):
    """Test pipeline with text input — no microphone needed."""
    user_text = payload.get("text", "")
    if not user_text:
        return JSONResponse({"error": "No text provided"}, status_code=400)

    pipeline = VoiceAgentPipeline()
    audio_bytes = pipeline.process_text_turn(user_text)

    return JSONResponse({
        "status": "ok",
        "input": user_text,
        "audio_size_bytes": len(audio_bytes)
    })


@app.websocket("/ws/voice")
async def voice_endpoint(websocket: WebSocket):
    await websocket.accept()
    pipeline = VoiceAgentPipeline()
    print("[WS] New connection accepted")

    current_task = None
    loop = asyncio.get_running_loop()

    async def process_and_send(audio_np):
        try:
            async for user_text, text_chunk, audio_chunk in pipeline.process_turn_array(audio_np):
                await websocket.send_json({
                    "type": "transcript",
                    "user": user_text,
                    "agent": text_chunk
                })
                if isinstance(audio_chunk, bytes) and len(audio_chunk) > 0:
                    await websocket.send_bytes(audio_chunk)
        except asyncio.CancelledError:
            print("[WS] Agent speech interrupted by user!")
            raise
        except Exception as e:
            print(f"[WS] Pipeline Error: {e}")
            import traceback
            traceback.print_exc()

    try:
        while True:
            try:
                audio_bytes = await asyncio.wait_for(
                    websocket.receive_bytes(),
                    timeout=300.0
                )
            except asyncio.TimeoutError:
                continue

            if not audio_bytes:
                continue

            # Decode once — shared between VAD and ASR (saves 1 ffmpeg call per turn)
            audio_np = await loop.run_in_executor(None, _webm_to_pcm, audio_bytes)
            if len(audio_np) == 0:
                continue

            if not is_speech_from_array(audio_np):
                await websocket.send_json({"type": "status", "msg": "no_speech"})
                continue

            print(f"[WS] Speech detected! {len(audio_np)/16000:.1f}s audio")

            # Barge-in — cancel current task
            if current_task and not current_task.done():
                current_task.cancel()
                await websocket.send_json({"type": "interrupt"})
                print("[WS] Sent interrupt signal to frontend.")

            current_task = asyncio.create_task(process_and_send(audio_np))

    except WebSocketDisconnect:
        print("[WS] Client disconnected")
        if current_task and not current_task.done():
            current_task.cancel()
    except Exception as e:
        print(f"[WS] Error: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8080, reload=False)