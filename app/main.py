"""FastAPI application – OpenQuery Platform (Files, Web Search, Memory & Voice)."""

import os
import re
import hmac
import time
import json
import asyncio
import base64
import shutil
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.voice_engine import (
    DEVICE,
    generate_speech,
    train_voice,
    list_voices,
    delete_voice,
    transcribe_audio_with_info,
    get_supported_languages,
    AUDIO_OUTPUT_DIR,
)
from app.pdf_processor import extract_text_from_file, chunk_text, SUPPORTED_FILE_EXTENSIONS
from app.vector_store import VectorStore
from app.chat_store import ChatStore
from app.qa_engine import (
    answer_question,
    stream_answer_question,
    build_retrieval_query,
    select_relevant_chunks,
    build_sources,
    clean_text_for_speech,
    detect_text_language,
)
from app.web_search import search_web, should_search_web

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

STORAGE_DIR = Path("storage")
STORAGE_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Open Query Platform")

# Serve static files (frontend)
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Persistent vector store and multi-turn chat history
vector_store = VectorStore(storage_dir=STORAGE_DIR)
chat_store = ChatStore(storage_dir=STORAGE_DIR)

# Single-worker executor keeps GPU TTS synthesis sequential per stream
_tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts_stream")

_PUBLIC_PATHS = {"/", "/health", "/favicon.ico", "/docs", "/openapi.json", "/redoc"}
_RATE_BUCKETS: Dict[str, deque] = defaultdict(deque)


def _get_max_upload_bytes() -> int:
    try:
        mb = float(os.getenv("OPENQUERY_MAX_UPLOAD_MB", "50"))
    except ValueError:
        mb = 50.0
    return max(1, int(mb * 1024 * 1024))


def _save_upload_limited(upload: UploadFile, dest: Path) -> int:
    """Stream an UploadFile to disk while enforcing OPENQUERY_MAX_UPLOAD_MB."""
    max_bytes = _get_max_upload_bytes()
    written = 0
    try:
        with open(dest, "wb") as out_f:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds upload limit ({max_bytes // (1024 * 1024)} MB).",
                    )
                out_f.write(chunk)
    except HTTPException:
        if dest.exists():
            dest.unlink()
        raise
    return written


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    """Enforce optional OPENQUERY_ACCESS_TOKEN and OPENQUERY_RATE_LIMIT_RPM."""
    path = request.url.path
    is_public = path in _PUBLIC_PATHS or path.startswith("/static/")

    expected_token = (os.getenv("OPENQUERY_ACCESS_TOKEN") or "").strip()
    if expected_token and not is_public:
        auth_header = request.headers.get("authorization", "")
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        api_key_hdr = (request.headers.get("x-api-key") or "").strip()
        provided = bearer or api_key_hdr
        if not provided or not hmac.compare_digest(provided, expected_token):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})

    try:
        rpm = int(os.getenv("OPENQUERY_RATE_LIMIT_RPM", "0") or "0")
    except ValueError:
        rpm = 0

    if rpm > 0 and path.startswith(("/ask", "/transcribe", "/upload", "/voices/train")):
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = _RATE_BUCKETS[client_ip]
        while bucket and now - bucket[0] >= 60.0:
            bucket.popleft()
        if len(bucket) >= rpm:
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded ({rpm} requests/min)."},
                headers={"Retry-After": "60"},
            )
        bucket.append(now)

    return await call_next(request)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class ChatTurn(BaseModel):
    role: str
    content: str


class QuestionRequest(BaseModel):
    question: str
    voice: Optional[str] = None  # voice profile name for TTS output
    mode: Optional[str] = "auto"  # auto | docs | web | both
    language: Optional[str] = "auto"  # auto | en-in | en-us | en-gb | hi | es | fr | de | ja | ko | zh | pt
    history: Optional[List[ChatTurn]] = None
    session_id: Optional[str] = "default"


class SourceInfo(BaseModel):
    type: str = "file"  # "file" or "web"
    ref_label: Optional[str] = None
    filename: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    relevance_score: Optional[float] = None
    title: Optional[str] = None
    url: Optional[str] = None
    snippet: Optional[str] = None


class AnswerResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    audio_base64: Optional[str] = None  # base64-encoded WAV audio


class VoiceAnswerResponse(AnswerResponse):
    question: str


class UploadResponse(BaseModel):
    filename: str
    pages_extracted: int
    chunks_created: int
    total_chunks: int


class StatusResponse(BaseModel):
    uploaded_files: List[str]
    total_chunks: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_SENTENCE_END_RE = re.compile(r"(?:(?<=[.!?])\s+|(?<=[。！？।])\s*|\n{2,})")


def _pop_complete_sentences(buffer: str, min_len: int = 24) -> Tuple[List[str], str]:
    """Extract complete sentences from streaming text buffer (supports Latin, CJK, and Devanagari)."""
    parts = _SENTENCE_END_RE.split(buffer)
    if len(parts) <= 1:
        return [], buffer

    completed: List[str] = []
    acc = ""
    for part in parts[:-1]:
        candidate = f"{acc} {part}".strip() if acc else part.strip()
        effective_min = 8 if re.search(r"[\u0900-\u097F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]", candidate) else min_len
        if len(candidate) >= effective_min:
            completed.append(candidate)
            acc = ""
        else:
            acc = candidate

    tail = parts[-1]
    remaining = f"{acc} {tail}".strip() if acc else tail
    return completed, remaining


def _synthesize_to_base64(text: str, voice_name: Optional[str], language: str = "en-in") -> Optional[str]:
    """Synthesize speech to WAV base64 and clean up temporary output file."""
    spoken_text = clean_text_for_speech(text) or text.strip()
    if not spoken_text:
        return None
    audio_path = generate_speech(spoken_text, voice_name=voice_name, language=language)
    try:
        with open(audio_path, "rb") as af:
            return base64.b64encode(af.read()).decode("utf-8")
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def _resolve_history(
    explicit_history: Optional[List[ChatTurn]],
    session_id: Optional[str],
) -> Tuple[str, List[Dict]]:
    """Return normalized session_id and conversation history turns."""
    sid = (session_id or "default").strip() or "default"
    if explicit_history is not None:
        turns = [{"role": t.role, "content": t.content} for t in explicit_history]
    else:
        turns = [
            {"role": m["role"], "content": m["content"]}
            for m in chat_store.get_messages(sid, limit=8)
        ]
    return sid, turns


def _prepare_query_context(
    question: str,
    mode: Optional[str],
    history: Optional[List[Dict]] = None,
):
    """Validate mode & API key, then retrieve relevant file chunks and web search results."""
    active_mode = (mode or "auto").lower()
    if active_mode not in ("auto", "docs", "web", "both"):
        active_mode = "auto"

    if active_mode == "docs" and vector_store.total_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="No files uploaded yet. Upload a file or switch mode to Auto / Web Search.",
        )

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your-gemini-api-key-here":
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_API_KEY not configured. Please set it in the .env file.",
        )

    retrieval_query = build_retrieval_query(question, history)

    relevant_chunks = []
    if active_mode != "web" and vector_store.total_chunks > 0:
        relevant_chunks = vector_store.search(retrieval_query, top_k=5)

    web_results = []
    if should_search_web(retrieval_query, relevant_chunks, mode=active_mode):
        web_results = search_web(retrieval_query, max_results=5)

    used_chunks = select_relevant_chunks(relevant_chunks, web_results=web_results)
    return active_mode, api_key, used_chunks, web_results


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the frontend."""
    index_path = static_dir / "index.html"
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Return empty 204 so browser favicon requests don't log 404s."""
    return Response(status_code=204)


@app.get("/health")
async def health_check():
    """Readiness probe reporting GPU availability, API configuration, and index counts."""
    api_key = os.getenv("GOOGLE_API_KEY")
    gpu_available = bool(torch.cuda.is_available())
    return {
        "status": "ok",
        "device": DEVICE,
        "gpu_available": gpu_available,
        "gpu_name": torch.cuda.get_device_name(0) if gpu_available else None,
        "gemini_configured": bool(api_key and api_key != "your-gemini-api-key-here"),
        "indexed_files": len(vector_store.get_uploaded_files()),
        "indexed_chunks": vector_store.total_chunks,
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload a document, code file, or image (.pdf, .docx, .xlsx, .png, .jpg, etc.) for indexing."""
    safe_name = Path(file.filename or "").name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_FILE_EXTENSIONS:
        supported_str = ", ".join(sorted(SUPPORTED_FILE_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {supported_str}",
        )

    file_path = UPLOAD_DIR / safe_name
    _save_upload_limited(file, file_path)

    try:
        pages = extract_text_from_file(str(file_path))
    except Exception as e:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=400, detail=f"Failed to read file: {str(e)}")

    if not pages:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(
            status_code=400,
            detail="Could not extract any readable text from the file.",
        )

    chunks = chunk_text(pages, filename=safe_name)
    total = vector_store.add_chunks(chunks)

    return UploadResponse(
        filename=safe_name,
        pages_extracted=len(pages),
        chunks_created=len(chunks),
        total_chunks=total,
    )


def _answer_and_synthesize(
    question: str,
    voice: Optional[str],
    mode: Optional[str] = "auto",
    language: Optional[str] = "auto",
    explicit_history: Optional[List[ChatTurn]] = None,
    session_id: Optional[str] = "default",
) -> AnswerResponse:
    """Run file RAG retrieval and/or web search, Gemini generation, persistence, and optional TTS."""
    sid, history = _resolve_history(explicit_history, session_id)
    active_mode, api_key, used_chunks, web_results = _prepare_query_context(
        question, mode, history=history
    )
    active_lang = (language or "auto").strip() or "auto"

    try:
        result = answer_question(
            question=question,
            context_chunks=used_chunks,
            api_key=api_key,
            web_results=web_results,
            mode=active_mode,
            history=history,
            language=active_lang,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating answer: {str(e)}",
        )

    chat_store.append_turn(
        question=question,
        answer=result["answer"],
        sources=result["sources"],
        session_id=sid,
    )

    audio_b64 = None
    if voice is not None and voice != "":
        try:
            voice_name = voice if voice != "default" else None
            tts_lang = detect_text_language(result["answer"]) if active_lang == "auto" else active_lang
            audio_b64 = _synthesize_to_base64(result["answer"], voice_name, language=tts_lang)
        except Exception as e:
            print(f"Voice generation error: {e}")

    return AnswerResponse(**result, audio_base64=audio_b64)


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Ask any question using uploaded files, web search, conversation history, or general knowledge."""
    return _answer_and_synthesize(
        request.question,
        request.voice,
        mode=request.mode,
        language=request.language,
        explicit_history=request.history,
        session_id=request.session_id,
    )


@app.post("/ask/stream")
async def ask_question_stream(request: QuestionRequest):
    """Stream answer tokens and optional sentence-level TTS audio chunks as NDJSON."""
    sid, history = _resolve_history(request.history, request.session_id)
    active_mode, api_key, used_chunks, web_results = await asyncio.to_thread(
        _prepare_query_context,
        request.question,
        request.mode,
        history,
    )
    active_lang = (request.language or "auto").strip() or "auto"
    sources = build_sources(used_chunks, web_results=web_results)
    wants_audio = request.voice is not None and request.voice != ""
    voice_name = (request.voice if request.voice != "default" else None) if wants_audio else None

    async def event_generator():
        yield json.dumps({"type": "sources", "sources": sources}) + "\n"

        loop = asyncio.get_running_loop()
        token_queue: asyncio.Queue = asyncio.Queue()
        audio_queue: asyncio.Queue = asyncio.Queue()
        pending_tts_tasks = []
        audio_idx = 0

        def _produce_tokens():
            try:
                for delta in stream_answer_question(
                    question=request.question,
                    context_chunks=used_chunks,
                    api_key=api_key,
                    web_results=web_results,
                    mode=active_mode,
                    history=history,
                    language=active_lang,
                ):
                    loop.call_soon_threadsafe(token_queue.put_nowait, ("token", delta))
            except Exception as exc:
                loop.call_soon_threadsafe(token_queue.put_nowait, ("error", str(exc)))
            finally:
                loop.call_soon_threadsafe(token_queue.put_nowait, ("eof", None))

        def _schedule_tts(sentence_text: str):
            nonlocal audio_idx
            idx = audio_idx
            audio_idx += 1
            tts_lang = detect_text_language(sentence_text) if active_lang == "auto" else active_lang

            async def _run_one():
                try:
                    b64 = await loop.run_in_executor(
                        _tts_executor,
                        _synthesize_to_base64,
                        sentence_text,
                        voice_name,
                        tts_lang,
                    )
                    if b64:
                        await audio_queue.put({
                            "type": "audio",
                            "index": idx,
                            "audio_base64": b64,
                            "text": sentence_text,
                        })
                except Exception as exc:
                    print(f"Streaming TTS error (chunk {idx}): {exc}")

            pending_tts_tasks.append(asyncio.create_task(_run_one()))

        producer_future = loop.run_in_executor(None, _produce_tokens)
        full_answer_parts: List[str] = []
        speech_buffer = ""
        token_done = False

        try:
            while not token_done or not token_queue.empty():
                while not audio_queue.empty():
                    yield json.dumps(audio_queue.get_nowait()) + "\n"

                kind, payload = await token_queue.get()
                if kind == "token":
                    full_answer_parts.append(payload)
                    yield json.dumps({"type": "token", "text": payload}) + "\n"
                    if wants_audio:
                        speech_buffer += payload
                        sentences, speech_buffer = _pop_complete_sentences(speech_buffer)
                        for sent in sentences:
                            _schedule_tts(sent)
                elif kind == "error":
                    yield json.dumps({"type": "error", "detail": payload}) + "\n"
                    return
                elif kind == "eof":
                    token_done = True

            if wants_audio and speech_buffer.strip():
                _schedule_tts(speech_buffer.strip())

            if pending_tts_tasks:
                tts_watcher = asyncio.gather(*pending_tts_tasks)
                while not tts_watcher.done() or not audio_queue.empty():
                    try:
                        item = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
                        yield json.dumps(item) + "\n"
                    except asyncio.TimeoutError:
                        continue
                await tts_watcher
                while not audio_queue.empty():
                    yield json.dumps(audio_queue.get_nowait()) + "\n"

            final_answer = "".join(full_answer_parts)
            if final_answer:
                chat_store.append_turn(
                    question=request.question,
                    answer=final_answer,
                    sources=sources,
                    session_id=sid,
                )

            yield json.dumps({"type": "done", "answer": final_answer}) + "\n"
        finally:
            if not producer_future.done():
                producer_future.cancel()
            for t in pending_tts_tasks:
                if not t.done():
                    t.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/languages")
async def list_languages():
    """List supported STT/TTS/Q&A languages."""
    return {"languages": get_supported_languages()}


@app.post("/transcribe")
async def transcribe_voice_input(
    file: UploadFile = File(...),
    language: Optional[str] = Form("auto"),
):
    """Transcribe spoken audio from the browser microphone to text with optional auto-detection."""
    import traceback

    suffix = Path(file.filename or "recording.wav").suffix or ".wav"
    temp_path = AUDIO_OUTPUT_DIR / f"stt_{os.getpid()}_{id(file)}{suffix}"
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        return transcribe_audio_with_info(str(temp_path), language=language)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/ask/voice", response_model=VoiceAnswerResponse)
async def ask_with_voice(
    file: UploadFile = File(...),
    voice: Optional[str] = Form(None),
    mode: Optional[str] = Form("auto"),
    language: Optional[str] = Form("auto"),
    session_id: Optional[str] = Form("default"),
):
    """Transcribe a voice question, run Open Query Q&A with history & language, and optionally return spoken audio."""
    suffix = Path(file.filename or "recording.wav").suffix or ".wav"
    temp_path = AUDIO_OUTPUT_DIR / f"ask_stt_{os.getpid()}_{id(file)}{suffix}"
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        stt = transcribe_audio_with_info(str(temp_path), language=language)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        if temp_path.exists():
            temp_path.unlink()

    question = stt["text"]
    if not question:
        raise HTTPException(status_code=400, detail="Could not detect speech in audio.")

    effective_lang = (stt.get("language") or "auto") if (language or "auto") == "auto" else language
    ans = _answer_and_synthesize(
        question,
        voice,
        mode=mode,
        language=effective_lang,
        session_id=session_id,
    )
    return VoiceAnswerResponse(question=question, **ans.model_dump())


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get the current status of persisted uploaded documents."""
    return StatusResponse(
        uploaded_files=vector_store.get_uploaded_files(),
        total_chunks=vector_store.total_chunks,
    )


@app.delete("/files/{filename}")
async def delete_uploaded_file(filename: str):
    """Remove a single uploaded file from disk and the persistent vector store."""
    safe_name = Path(filename).name
    removed = vector_store.remove_file(safe_name)
    file_path = UPLOAD_DIR / safe_name
    if file_path.exists() and file_path.is_file() and safe_name != ".gitkeep":
        file_path.unlink()
        removed = True
    if not removed:
        raise HTTPException(status_code=404, detail=f"File '{safe_name}' not found.")
    return {
        "message": f"Removed '{safe_name}'.",
        "uploaded_files": vector_store.get_uploaded_files(),
        "total_chunks": vector_store.total_chunks,
    }


@app.get("/history")
async def get_history(session_id: str = Query("default")):
    """Get persisted multi-turn chat history for a session."""
    sid = (session_id or "default").strip() or "default"
    return {"session_id": sid, "messages": chat_store.get_messages(sid)}


@app.delete("/history")
async def clear_history(session_id: str = Query("default")):
    """Clear persisted multi-turn chat history for a session."""
    sid = (session_id or "default").strip() or "default"
    chat_store.clear(sid)
    return {"message": f"Chat history cleared for session '{sid}'."}


@app.delete("/reset")
async def reset():
    """Clear all uploaded documents and reset the persistent vector store."""
    vector_store.clear()

    for f in UPLOAD_DIR.iterdir():
        if f.is_file() and f.name != ".gitkeep":
            f.unlink()

    return {"message": "All documents cleared successfully."}


# ---------------------------------------------------------------------------
# Voice Routes
# ---------------------------------------------------------------------------
VOICE_UPLOAD_DIR = Path("voices")
VOICE_UPLOAD_DIR.mkdir(exist_ok=True)


@app.post("/voices/train")
async def train_voice_profile(
    name: str = Form(...),
    files: Optional[List[UploadFile]] = File(None),
    file: Optional[UploadFile] = File(None),
):
    """Upload one or more audio samples to create or add to a voice profile."""
    uploaded = list(files or [])
    if file is not None:
        uploaded.append(file)

    if not uploaded:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one audio file.",
        )

    allowed_ext = (".wav", ".mp3", ".m4a", ".ogg", ".flac")
    for f_item in uploaded:
        if not f_item.filename or not f_item.filename.lower().endswith(allowed_ext):
            raise HTTPException(
                status_code=400,
                detail="Supported formats: WAV, MP3, M4A, OGG, FLAC",
            )

    temp_paths = []
    try:
        for idx, f_item in enumerate(uploaded):
            temp_path = VOICE_UPLOAD_DIR / f"temp_{idx}_{Path(f_item.filename).name}"
            _save_upload_limited(f_item, temp_path)
            temp_paths.append(str(temp_path))

        result = train_voice(name, temp_paths)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Voice training failed: {str(e)}",
        )
    finally:
        for tp in temp_paths:
            p = Path(tp)
            if p.exists():
                p.unlink()

    return result


@app.get("/voices")
async def get_voices():
    """List all available voice profiles."""
    return {"voices": list_voices()}


@app.delete("/voices/{name}")
async def remove_voice(name: str):
    """Delete a voice profile."""
    if delete_voice(name):
        return {"message": f"Voice profile '{name}' deleted."}
    raise HTTPException(status_code=404, detail=f"Voice profile '{name}' not found.")
