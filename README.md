# OpenQuery

An Open Query Platform that lets you ask any question using voice or text and receive answers in text or cloned voice. It supports querying uploaded files (PDF, DOCX, XLSX/XLSM, TXT, CSV, Markdown, JSON, logs, and source code), live web search, and general knowledge, with Indian English speech synthesis and OpenVoice V2 voice cloning.

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn (with NDJSON text + audio streaming)
- **File Parsing & OCR**: PyMuPDF (`pymupdf`), PyPDF2, RapidOCR (`rapidocr-onnxruntime`), python-docx, openpyxl
- **Embeddings & Vector Search**: sentence-transformers (`all-MiniLM-L6-v2` on GPU/CPU), FAISS (`IndexFlatIP`)
- **Web Search**: `ddgs` with Wikipedia Search API fallback
- **LLM**: Google Gemini (`gemini-3.6-flash` with fallback to `gemini-3.8-flash` / `gemini-3.5-flash-lite`)
- **Speech-to-Text**: `faster-whisper` (`base`, CUDA `float16` when available with CPU `int8` fallback, Silero VAD)
- **Text-to-Speech & Voice Cloning**: MeloTTS (`EN_INDIA`) + OpenVoice V2 (`ToneColorConverter`)
- **Frontend**: HTML, CSS, JavaScript (Web Audio API recording, Light/Dark theme, streaming audio queue, native `<dialog>` citation previews)

## Project Structure

```text
OpenQuery/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI routes and request handling
│   ├── pdf_processor.py     # Multi-format extraction, OCR, and semantic chunking
│   ├── vector_store.py      # Persistent FAISS vector store and similarity search
│   ├── chat_store.py        # Persistent multi-turn conversation history store
│   ├── web_search.py        # Web search and query mode routing
│   ├── qa_engine.py         # Prompt building, multi-turn memory, Gemini streaming
│   ├── voice_engine.py      # STT, voice training, MeloTTS + OpenVoice V2 cloning
│   └── static/
│       └── index.html       # Web UI
├── storage/                 # Persisted FAISS index, chunk metadata, and chat history
├── tests/                   # Automated pytest unit and API integration tests
├── uploads/                 # Uploaded files
├── voices/                  # Saved voice profiles and embeddings
├── audio_output/            # Temporary generated audio
├── Dockerfile               # Container build definition
├── docker-compose.yml       # Docker Compose service configuration
├── setup.sh                 # Automated environment setup script (macOS/Linux)
├── requirements.txt         # Base Python dependencies
├── requirements-cuda.txt    # CUDA 12.6 PyTorch + base dependencies
├── requirements-dev.txt     # Test dependencies (pytest, httpx)
├── .env.example
└── README.md
```

## Setup

### Prerequisites

- **Python 3.10–3.13** (tested on Python 3.13; on Windows with multiple Python versions, use `py -3.13`)
- **Git**
- **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/app/apikey)
- **Internet connection** on first run (to download speech and embedding models)

### Quick Setup (macOS / Linux)

```bash
git clone https://github.com/23sar/OpenQuery.git
cd OpenQuery
chmod +x setup.sh
./setup.sh
```

Then open `.env` and add your Gemini API key:

```env
GOOGLE_API_KEY=your-gemini-api-key-here
```

### Manual Setup (Windows / macOS / Linux)

1. **Clone the repository and external voice dependencies:**

   ```bash
   git clone https://github.com/23sar/OpenQuery.git
   cd OpenQuery
   git clone https://github.com/myshell-ai/OpenVoice.git
   git clone https://github.com/myshell-ai/MeloTTS.git
   ```

2. **Create and activate a virtual environment, then install dependencies:**

   **Windows (Git Bash / MINGW64):**
   ```bash
   py -3.13 -m venv venv
   source venv/Scripts/activate
   pip install -r requirements.txt
   ```

   **Windows (PowerShell):**
   ```powershell
   py -3.13 -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set your key:

   ```env
   GOOGLE_API_KEY=your-gemini-api-key-here
   ```

## Running the App

> **Important:** Always run `uvicorn` from inside the `venv` virtual environment (or invoke the `venv` Python binary directly). Running a globally installed `uvicorn` will fail with `ModuleNotFoundError: No module named 'torch'`.

**Windows (Git Bash / MINGW64):**
```bash
source venv/Scripts/activate
uvicorn app.main:app --reload --port 8000
```
Or without activating:
```bash
./venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000
```

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```
Or without activating:
```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

**macOS / Linux:**
```bash
source venv/bin/activate
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser (interactive API docs are available at **http://localhost:8000/docs**).

## Usage Notes

- **First-run downloads**: On the first question, file upload, transcription, or speech synthesis request, `all-MiniLM-L6-v2`, `faster-whisper`, Silero VAD, MeloTTS, OpenVoice V2 (`myshell-ai/OpenVoiceV2`), and `RapidOCR` models download automatically into local cache / `OpenVoice/checkpoints_v2/`.
- **Supported file types**: `.pdf` (including scanned pages via OCR), `.docx`, `.xlsx`, `.xlsm`, `.txt`, `.md`, `.csv`, `.json`, `.log`, `.py`, `.js`, `.ts`, `.html`, `.xml`, `.yaml`, `.yml`, and images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`, `.tif`).
- **Query modes**: Use **Mode** in the header (`Auto`, `Always Files + Web`, `Web Search Only`, `Uploaded Files Only`) to control answer grounding.
- **Citations & Streaming**: Answers stream token-by-token (and sentence-by-sentence for voice output) via `POST /ask/stream`. Click any `[Doc N]` or `[Web N]` badge to inspect the extracted source snippet.
- **Voice profiles**: Upload one or more 10–30 second audio clips (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`) under **Voice Profiles** to create or expand a custom cloned voice.

## Roadmap (5 Steps)

See [ROADMAP.md](ROADMAP.md) for the full 5-step development plan:

1. **Persistent Storage & Multi-Turn Memory** *(Implemented)*
2. **Low-Latency Streaming (Text + Audio)** *(Implemented)*
3. **Richer Document Intelligence (OCR, Semantic Chunking & Citation Previews)** *(Implemented)*
4. **Multilingual Voice & Q&A** *(Implemented)*
5. **Testing, Packaging & Production Hardening** *(Implemented)*

## Testing & Docker

**Run the automated test suite:**
```bash
pip install -r requirements-dev.txt
pytest -v
```

**Optional NVIDIA CUDA 12.6 installation:**
```bash
pip install -r requirements-cuda.txt
```

**Run with Docker Compose:**
```bash
docker compose up --build
```

**Optional hardening environment variables (`.env`):**
- `OPENQUERY_MAX_UPLOAD_MB=50` — maximum upload size per file (`413` if exceeded)
- `OPENQUERY_ACCESS_TOKEN` — if set, requires `Authorization: Bearer <token>` or `X-API-Key: <token>` on API routes
- `OPENQUERY_RATE_LIMIT_RPM=0` — per-IP requests-per-minute limit on query/upload/voice routes (`0` disables)

## Troubleshooting

- **`ModuleNotFoundError: No module named 'torch'` on startup**: Your shell invoked a global `uvicorn` instead of `venv`. Activate `venv` first or run `./venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000` (Windows) / `./venv/bin/python -m uvicorn app.main:app --reload --port 8000` (macOS/Linux).
- **`GOOGLE_API_KEY not configured`**: Ensure `.env` exists in the project root and `GOOGLE_API_KEY` is set to a valid Gemini API key (not the placeholder from `.env.example`).
- **`OSError: [WinError 4551]` on Windows**: Windows Smart App Control / Application Control may block unsigned native Python `.dll`/`.pyd` files inside `venv/` (such as `torch_python.dll` or `cygrpc`). Review your Windows Security Application Control settings or run in an environment where those binaries are permitted.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serves the web UI |
| `GET` | `/health` | Readiness probe (GPU availability, Gemini config, index counts) |
| `POST` | `/upload` | Upload and index a supported document, code file, or image (OCR) |
| `POST` | `/ask` | Ask a question (files, web search, or both) with optional voice output |
| `POST` | `/ask/stream` | Stream answer tokens and sentence-level TTS audio chunks (NDJSON) |
| `GET` | `/languages` | List supported STT, TTS, and Q&A languages |
| `POST` | `/transcribe` | Transcribe microphone audio to text (with language detection) |
| `POST` | `/ask/voice` | Voice-in, Q&A, and voice-out in one request |
| `POST` | `/voices/train` | Train or add clips to a voice profile |
| `GET` | `/voices` | List trained voice profiles |
| `DELETE` | `/voices/{name}` | Delete a voice profile |
| `GET` | `/status` | List persisted uploaded files and chunk count |
| `DELETE` | `/files/{filename}` | Remove a single uploaded file and update the FAISS index |
| `GET` | `/history` | Get persisted multi-turn chat history for a session |
| `DELETE` | `/history` | Clear chat history (New Chat) without deleting uploaded files |
| `DELETE` | `/reset` | Clear uploaded files and reset the persistent vector store |
