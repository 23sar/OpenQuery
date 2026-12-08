"""FastAPI application – Document Q&A System with Voice."""

import os
import base64
import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional

from app.voice_engine import (
    generate_speech,
    train_voice,
    list_voices,
    delete_voice,
    transcribe_audio,
    AUDIO_OUTPUT_DIR,
)
from app.pdf_processor import extract_text_from_file, chunk_text, SUPPORTED_FILE_EXTENSIONS
from app.vector_store import VectorStore
from app.qa_engine import answer_question, clean_text_for_speech
from app.web_search import search_web, should_search_web

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Open Query Platform")

# Serve static files (frontend)
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Global vector store instance (in-memory for simplicity)
vector_store = VectorStore()

# Track uploaded files
uploaded_files: List[str] = []


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class QuestionRequest(BaseModel):
    question: str
    voice: Optional[str] = None  # voice profile name for TTS output
    mode: Optional[str] = "auto"  # auto | docs | web | both


class SourceInfo(BaseModel):
    type: str = "file"  # "file" or "web"
    filename: Optional[str] = None
    page_number: Optional[int] = None
    relevance_score: Optional[float] = None
    title: Optional[str] = None
    url: Optional[str] = None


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


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload a document or file (.pdf, .docx, .xlsx, .txt, .md, .csv, code, etc.) for indexing."""
    safe_name = Path(file.filename or "").name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_FILE_EXTENSIONS:
        supported_str = ", ".join(sorted(SUPPORTED_FILE_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {supported_str}",
        )

    # Save uploaded file
    file_path = UPLOAD_DIR / safe_name
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Extract text
    try:
        pages = extract_text_from_file(str(file_path))
    except Exception as e:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=400, detail=f"Failed to read file: {str(e)}")

    if not pages:
        raise HTTPException(
            status_code=400,
            detail="Could not extract any readable text from the file.",
        )

    # Chunk text
    chunks = chunk_text(pages, filename=safe_name)

    # Add to vector store
    total = vector_store.add_chunks(chunks)

    # Track filename
    if safe_name not in uploaded_files:
        uploaded_files.append(safe_name)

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
) -> AnswerResponse:
    """Run file RAG retrieval and/or web search, Gemini generation, and optional TTS."""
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

    relevant_chunks = []
    if active_mode != "web" and vector_store.total_chunks > 0:
        relevant_chunks = vector_store.search(question, top_k=5)

    web_results = []
    if should_search_web(question, relevant_chunks, mode=active_mode):
        web_results = search_web(question, max_results=5)

    try:
        result = answer_question(
            question=question,
            context_chunks=relevant_chunks,
            api_key=api_key,
            web_results=web_results,
            mode=active_mode,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating answer: {str(e)}",
        )

    audio_b64 = None
    if voice is not None:
        try:
            voice_name = voice if voice != "default" else None
            spoken_text = clean_text_for_speech(result["answer"]) or result["answer"]
            audio_path = generate_speech(spoken_text, voice_name=voice_name)
            with open(audio_path, "rb") as af:
                audio_b64 = base64.b64encode(af.read()).decode("utf-8")
            os.remove(audio_path)
        except Exception as e:
            print(f"Voice generation error: {e}")

    return AnswerResponse(**result, audio_base64=audio_b64)


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Ask any question using uploaded files, web search, or general knowledge."""
    return _answer_and_synthesize(request.question, request.voice, mode=request.mode)


@app.post("/transcribe")
async def transcribe_voice_input(file: UploadFile = File(...)):
    """Transcribe spoken audio from the browser microphone to text."""
    import traceback

    suffix = Path(file.filename or "recording.wav").suffix or ".wav"
    temp_path = AUDIO_OUTPUT_DIR / f"stt_{os.getpid()}_{id(file)}{suffix}"
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        text = transcribe_audio(str(temp_path))
        return {"text": text}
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
):
    """Transcribe a voice question, run Open Query Q&A, and optionally return spoken audio."""
    suffix = Path(file.filename or "recording.wav").suffix or ".wav"
    temp_path = AUDIO_OUTPUT_DIR / f"ask_stt_{os.getpid()}_{id(file)}{suffix}"
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        question = transcribe_audio(str(temp_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        if temp_path.exists():
            temp_path.unlink()

    if not question:
        raise HTTPException(status_code=400, detail="Could not detect speech in audio.")

    ans = _answer_and_synthesize(question, voice, mode=mode)
    return VoiceAnswerResponse(question=question, **ans.model_dump())


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get the current status of uploaded documents."""
    return StatusResponse(
        uploaded_files=uploaded_files,
        total_chunks=vector_store.total_chunks,
    )


@app.delete("/reset")
async def reset():
    """Clear all uploaded documents and reset the vector store."""
    vector_store.clear()
    uploaded_files.clear()

    # Remove uploaded files
    for f in UPLOAD_DIR.iterdir():
        if f.is_file():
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
            with open(temp_path, "wb") as out_f:
                shutil.copyfileobj(f_item.file, out_f)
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
