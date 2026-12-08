# OpenQuery 5-Step Roadmap

This document tracks the 5-step evolution plan for **OpenQuery**.

| Step | Milestone | Status | Summary |
|------|-----------|--------|---------|
| **1** | Persistent Storage & Multi-Turn Memory | **Implemented** | Persist FAISS index, chunk metadata, and chat history to disk (`storage/`) across restarts; support multi-turn follow-up context, per-file deletion, and New Chat. |
| **2** | Low-Latency Streaming (Text + Audio) | **Implemented** | Stream Gemini text tokens via NDJSON (`POST /ask/stream`) and synthesize/play TTS audio sentence-by-sentence concurrently. |
| **3** | Richer Document Intelligence | **Implemented** | Local OCR via `RapidOCR` + `PyMuPDF` for scanned PDFs and image uploads (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`), structure/section-aware chunking, and clickable `[Doc N]` / `[Web N]` citation preview dialogs. |
| **4** | Multilingual Voice & Q&A | **Implemented** | Auto-detect or select language (`auto`, `en-in`, `en-us`, `en-gb`, `hi`, `es`, `fr`, `de`, `ja`, `ko`, `zh`, `pt`) across Whisper STT, Gemini Q&A, MeloTTS/gTTS, OpenVoice V2, and the web UI. |
| **5** | Testing, Packaging & Production Hardening | **Implemented** | Automated `pytest` suite (`tests/`), `GET /health` readiness endpoint, `requirements-cuda.txt` / `requirements-dev.txt`, `Dockerfile` + `docker-compose.yml`, upload size limits, optional access token auth, and optional per-IP rate limiting. |

---

## Step Details

### Step 1: Persistent Storage & Multi-Turn Memory *(Implemented)*
- Updated [app/vector_store.py](app/vector_store.py) to persist the FAISS index (`storage/index.faiss`) and chunk metadata (`storage/chunks.json`) atomically to disk, restore them on startup, and support single-file removal (`remove_file()`).
- Added [app/chat_store.py](app/chat_store.py) to persist multi-turn conversation sessions in `storage/chat_history.json` across page reloads and server restarts.
- Updated [app/qa_engine.py](app/qa_engine.py) (`build_retrieval_query()`, `build_prompt()`) and [app/main.py](app/main.py) (`GET /history`, `DELETE /history`, `DELETE /files/{filename}`) to inject recent turns and resolve follow-up references cleanly.
- Updated [app/static/index.html](app/static/index.html) to hydrate persisted files and chat history on load, pass recent turns on queries, delete individual files, and start a **New Chat** without wiping uploaded files.

### Step 2: Low-Latency Streaming (Text + Audio) *(Implemented)*
- Added `stream_answer_question()` in [app/qa_engine.py](app/qa_engine.py) using Gemini `generate_content(..., stream=True)` with transient-error model fallback.
- Added `POST /ask/stream` in [app/main.py](app/main.py) emitting NDJSON events (`sources`, `token`, `audio`, `done`, `error`) and synthesizing completed sentences sequentially on a dedicated TTS executor while later tokens stream.
- Added a streaming text renderer and sequential WAV audio queue player in [app/static/index.html](app/static/index.html) with immediate **Stop Audio** controls.

### Step 3: Richer Document Intelligence *(Implemented)*
- Upgraded [app/pdf_processor.py](app/pdf_processor.py) with `PyMuPDF` PDF text extraction, automatic `RapidOCR` fallback for scanned/image-only PDF pages, direct image OCR uploads, and heading/sentence-aware semantic chunking (`section` + `chunk_index` metadata).
- Updated [app/qa_engine.py](app/qa_engine.py) and [app/main.py](app/main.py) so `SourceInfo` includes `ref_label`, `section`, `relevance_score`, and `snippet` aligned 1-to-1 with `[Doc N]` and `[Web N]` markers.
- Added a native `<dialog>` citation preview modal in [app/static/index.html](app/static/index.html) so clicking any inline `[Doc N]`/`[Web N]` pill or footer source tag shows the exact retrieved excerpt.

### Step 4: Multilingual Voice & Q&A *(Implemented)*
- Added `LANGUAGE_CONFIG`, `resolve_language_key()`, `get_supported_languages()`, and `transcribe_audio_with_info()` in [app/voice_engine.py](app/voice_engine.py) so `faster-whisper` supports automatic language detection (`language=None`) or explicit language pinning, and TTS routes across `MeloTTS` (`EN_INDIA`, `EN-US`, `EN-BR`), `gTTS` (with automatic silent-output fallback and PCM WAV conversion), and matching OpenVoice V2 base speaker embeddings.
- Updated `clean_text_for_speech()`, `detect_text_language()`, and `build_prompt()` in [app/qa_engine.py](app/qa_engine.py) and `_pop_complete_sentences()` in [app/main.py](app/main.py) to preserve Latin, CJK, and Devanagari punctuation and answer in the requested/detected language.
- Added `GET /languages` and `language` support on `/ask`, `/ask/stream`, `/transcribe`, and `/ask/voice`, plus a persisted **Lang** selector in [app/static/index.html](app/static/index.html).

### Step 5: Testing, Packaging & Production Hardening *(Implemented)*
- Added permanent `pytest` unit and API integration test suites in [tests/test_document_and_storage.py](tests/test_document_and_storage.py) and [tests/test_api_and_modes.py](tests/test_api_and_modes.py) covering OCR, semantic chunking, persistent FAISS/chat stores, modes (`auto`, `both`, `web`, `docs`), streaming NDJSON, voice routes, upload limits, auth, and rate limiting.
- Added [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml), [.dockerignore](.dockerignore), [requirements-cuda.txt](requirements-cuda.txt), and [requirements-dev.txt](requirements-dev.txt).
- Added `GET /health`, `OPENQUERY_MAX_UPLOAD_MB` upload size enforcement (`413`), optional `OPENQUERY_ACCESS_TOKEN` Bearer/API-key protection (`401`), and optional `OPENQUERY_RATE_LIMIT_RPM` sliding-window rate limiting (`429`) in [app/main.py](app/main.py).
