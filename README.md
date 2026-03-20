# Voice AI Agent

A real-time voice customer support agent for Apple Silicon (M-series) Macs. It runs a full **ASR → LLM → TTS** pipeline locally using MLX and exposes a WebSocket/HTTP interface via FastAPI.

## Architecture

```
Browser (mic) ──WebSocket──► server.py
                                │
                    ┌───────────┼────────────┐
                    ▼           ▼            ▼
                 vad.py    asr_client.py   pipeline.py
              (Silero VAD) (mlx-audio /    (orchestrates
                            Parakeet TDT)   turns)
                                │
                          llm_client.py
                        (Ollama / OpenAI-
                         compatible API)
                                │
                          tts_engine.py
                         (Kokoro ONNX TTS)
                                │
                    audio chunks ◄── WebSocket ──► Browser
```

| Component | Technology |
|---|---|
| ASR | [mlx-audio](https://github.com/ml-explore/mlx-audio) (Parakeet TDT) |
| VAD | [Silero VAD](https://github.com/snakers4/silero-vad) |
| LLM | Ollama (OpenAI-compatible) — default model `granite4:1b` |
| TTS | [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx) |
| Server | FastAPI + Uvicorn |

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- [ffmpeg](https://ffmpeg.org/) (used for audio conversion)
- [Ollama](https://ollama.com/) running locally

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <repo-url>
cd voice
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Install ffmpeg

```bash
brew install ffmpeg
```

### 4. Pull the LLM model via Ollama

```bash
ollama pull granite4:1b
```

> You can swap the model by setting the `OLLAMA_MODEL` environment variable (see [Configuration](#configuration)).

### 5. Start the server

```bash
python server.py
```

Or use the helper script:

```bash
bash scripts/start_all.sh
```

The server starts on **http://localhost:8080**. Open that URL in a browser to access the voice UI.

## Configuration

All settings live in [config.py](config.py). The LLM connection can be overridden with environment variables:

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama API base URL |
| `OLLAMA_MODEL` | `granite4:1b` | Model name |
| `OLLAMA_API_KEY` | `ollama` | API key (unused by Ollama, kept for compatibility) |

Other notable settings in `config.py`:

| Setting | Default | Description |
|---|---|---|
| `TTS_VOICE` | `af_heart` | Kokoro TTS voice |
| `LLM_MAX_TOKENS` | `150` | Max tokens per LLM response |
| `LLM_TEMPERATURE` | `0.6` | Sampling temperature |
| `MAX_HISTORY_TURNS` | `6` | Conversation turns kept in context |
| `MAX_TOOL_ROUNDS` | `2` | Max tool-call iterations per turn |

## Project Structure

```
├── server.py          # FastAPI app — WebSocket & HTTP endpoints
├── pipeline.py        # Per-session ASR → LLM → TTS orchestration
├── asr_client.py      # Speech-to-text (mlx-audio / Parakeet TDT)
├── vad.py             # Voice activity detection (Silero VAD)
├── llm_client.py      # LLM inference via Ollama (OpenAI client)
├── tts_engine.py      # Text-to-speech (Kokoro ONNX)
├── tools.py           # Tool definitions & execution
├── config.py          # Central configuration
├── requirements.txt   # Python dependencies
├── static/
│   └── index.html     # Browser voice UI
├── scripts/
│   └── start_all.sh   # One-shot startup script
└── tests/
    └── test_full.py   # Integration tests
```

## Available Tools

The agent has access to the following tools during conversations:

| Tool | Description |
|---|---|
| `check_order_status` | Track an order by ID |
| `process_refund` | Initiate a refund |
| `lookup_customer` | Look up customer info |
| `search_knowledge_base` | Query FAQs and policies |
| `create_ticket` | Escalate an issue |
| `schedule_callback` | Book a callback |
| `transfer_to_human` | Transfer the call to a human agent |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/text` | Send a text message, get a text reply |
| `WS` | `/voice` | WebSocket for real-time voice conversation |

### Text endpoint example

```bash
curl -X POST http://localhost:8080/text \
  -H "Content-Type: application/json" \
  -d '{"message": "Where is my order?"}'
```

### WebSocket voice protocol

- Client sends raw **WebM audio** chunks as binary frames.
- Server responds with streamed **WAV audio** chunks.

## TTS Models

Kokoro ONNX model files are downloaded automatically on first run (~430 MB total) and cached in the `models/` directory.
