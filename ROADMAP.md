# OpenQuery 5-Step Roadmap

This document tracks the 5-step evolution plan for **OpenQuery**.

| Step | Milestone | Status | Summary |
|------|-----------|--------|---------|
| **1** | Persistent Storage & Multi-Turn Memory | Planned | Persist FAISS indexes and chunk metadata to disk across restarts; maintain multi-turn conversation history per session/workspace. |
| **2** | Low-Latency Streaming (Text + Audio) | **Implemented** | Stream Gemini text tokens via NDJSON (`POST /ask/stream`) and synthesize/play TTS audio sentence-by-sentence concurrently. |
| **3** | Richer Document Intelligence | **Implemented** | Local OCR via `RapidOCR` + `PyMuPDF` for scanned PDFs and image uploads (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`), structure/section-aware chunking, and clickable `[Doc N]` / `[Web N]` citation preview dialogs. |
| **4** | Multilingual Voice & Q&A | Planned | Remove the English-only lock in STT (`transcribe_audio`) and expose language selection across `faster-whisper` and `MeloTTS` speakers. |
| **5** | Testing, Packaging & Production Hardening | Planned | Automated `pytest` suite across API/RAG/voice pipelines, CUDA-aware Docker/packaging setup, and optional authentication & per-user workspaces. |

---

## Step Details

### Step 1: Persistent Storage & Multi-Turn Memory *(Planned)*
- Persist `VectorStore` (`faiss.write_index` + JSON/SQLite chunk metadata) on disk so uploaded knowledge bases survive server restarts.
- Support named document collections and multi-turn conversation history in `build_prompt()`.

### Step 2: Low-Latency Streaming (Text + Audio) *(Implemented)*
- Added `stream_answer_question()` in [app/qa_engine.py](app/qa_engine.py) using Gemini `generate_content(..., stream=True)` with transient-error model fallback.
- Added `POST /ask/stream` in [app/main.py](app/main.py) emitting NDJSON events (`sources`, `token`, `audio`, `done`, `error`) and synthesizing completed sentences sequentially on a dedicated TTS executor while later tokens stream.
- Added a streaming text renderer and sequential WAV audio queue player in [app/static/index.html](app/static/index.html) with immediate **Stop Audio** controls.

### Step 3: Richer Document Intelligence *(Implemented)*
- Upgraded [app/pdf_processor.py](app/pdf_processor.py) with `PyMuPDF` PDF text extraction, automatic `RapidOCR` fallback for scanned/image-only PDF pages, direct image OCR uploads, and heading/sentence-aware semantic chunking (`section` + `chunk_index` metadata).
- Updated [app/qa_engine.py](app/qa_engine.py) and [app/main.py](app/main.py) so `SourceInfo` includes `ref_label`, `section`, `relevance_score`, and `snippet` aligned 1-to-1 with `[Doc N]` and `[Web N]` markers.
- Added a native `<dialog>` citation preview modal in [app/static/index.html](app/static/index.html) so clicking any inline `[Doc N]`/`[Web N]` pill or footer source tag shows the exact retrieved excerpt.

### Step 4: Multilingual Voice & Q&A *(Planned)*
- Enable automatic language detection or explicit language selection in `transcribe_audio()` (`faster-whisper`).
- Support switching `MeloTTS` language models/speakers dynamically and adapting `clean_text_for_speech()` for non-English punctuation.

### Step 5: Testing, Packaging & Production Hardening *(Planned)*
- Expand automated `pytest` coverage across all modes (`auto`, `both`, `web`, `docs`, voice, streaming, OCR).
- Provide CUDA/CPU container images, environment healthchecks, and optional user authentication / rate limiting for multi-user deployment.
