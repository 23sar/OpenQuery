"""FastAPI route, mode, streaming, auth, upload-limit, and rate-limit tests."""

import base64
import json
import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.chat_store import ChatStore
from app.vector_store import VectorStore


@pytest.fixture
def isolated_client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    storage_dir = tmp_path / "storage"
    voices_dir = tmp_path / "voices"
    upload_dir.mkdir()
    storage_dir.mkdir()
    voices_dir.mkdir()
    (upload_dir / ".gitkeep").write_text("", encoding="utf-8")

    monkeypatch.setattr(main_mod, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(main_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(main_mod, "VOICE_UPLOAD_DIR", voices_dir)
    monkeypatch.setattr(main_mod, "vector_store", VectorStore(storage_dir=storage_dir))
    monkeypatch.setattr(main_mod, "chat_store", ChatStore(storage_dir=storage_dir))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-fake-key")
    monkeypatch.delenv("OPENQUERY_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("OPENQUERY_RATE_LIMIT_RPM", "0")
    monkeypatch.setenv("OPENQUERY_MAX_UPLOAD_MB", "50")
    main_mod._RATE_BUCKETS.clear()

    with TestClient(main_mod.app) as client:
        yield client, upload_dir


def test_core_info_endpoints(isolated_client):
    client, _ = isolated_client

    assert client.get("/").status_code == 200
    assert client.get("/favicon.ico").status_code == 204

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["gemini_configured"] is True
    assert body["indexed_files"] == 0

    langs = client.get("/languages")
    assert langs.status_code == 200
    assert any(item["code"] == "hi" for item in langs.json()["languages"])


def test_upload_delete_and_reset_preserves_gitkeep(isolated_client):
    client, upload_dir = isolated_client

    bad = client.post("/upload", files={"file": ("bad.exe", b"xyz", "application/octet-stream")})
    assert bad.status_code == 400

    res = client.post("/upload", files={"file": ("notes.md", b"# Topic\nOpenQuery test content.", "text/markdown")})
    assert res.status_code == 200
    assert res.json()["filename"] == "notes.md"
    assert client.get("/status").json()["uploaded_files"] == ["notes.md"]

    del_one = client.delete("/files/notes.md")
    assert del_one.status_code == 200
    assert del_one.json()["uploaded_files"] == []

    client.post("/upload", files={"file": ("notes2.md", b"# Second\nMore text.", "text/markdown")})
    rst = client.delete("/reset")
    assert rst.status_code == 200
    assert (upload_dir / ".gitkeep").exists()
    assert client.get("/status").json()["total_chunks"] == 0


def test_upload_size_limit(isolated_client, monkeypatch):
    client, _ = isolated_client
    monkeypatch.setenv("OPENQUERY_MAX_UPLOAD_MB", "1")
    oversized = b"a" * (1024 * 1024 + 128)
    res = client.post("/upload", files={"file": ("big.txt", oversized, "text/plain")})
    assert res.status_code == 413


def test_modes_and_streaming_with_mocked_llm_and_tts(isolated_client, monkeypatch):
    client, _ = isolated_client

    # docs mode fails with 400 when no files uploaded
    empty_docs = client.post("/ask", json={"question": "Hello?", "mode": "docs"})
    assert empty_docs.status_code == 400

    # Upload document
    client.post(
        "/upload",
        files={"file": ("apollo.md", b"# Apollo\nCodename Zephyr-942 uses FastAPI.", "text/markdown")},
    )

    search_calls = []

    def fake_search_web(q, max_results=5):
        search_calls.append(q)
        return [{"title": "Example Web", "url": "https://example.com", "snippet": "Web snippet"}]

    def fake_stream(question, context_chunks, api_key, web_results=None, mode="auto", history=None, language="auto"):
        yield "Zephyr-942 uses FastAPI [Doc 1]. "
        yield "Here is a second sentence for streaming audio."

    def fake_answer(question, context_chunks, api_key, web_results=None, mode="auto", history=None, language="auto"):
        return {
            "answer": "Mock answer [Doc 1].",
            "sources": main_mod.build_sources(context_chunks, web_results=web_results),
        }

    def fake_synth(text, voice_name, language="en-in"):
        return base64.b64encode(b"RIFFdemoWAVEfmt ").decode("utf-8")

    monkeypatch.setattr(main_mod, "search_web", fake_search_web)
    monkeypatch.setattr(main_mod, "stream_answer_question", fake_stream)
    monkeypatch.setattr(main_mod, "answer_question", fake_answer)
    monkeypatch.setattr(main_mod, "_synthesize_to_base64", fake_synth)

    # docs mode -> no web search
    r_docs = client.post("/ask", json={"question": "What is Zephyr?", "mode": "docs", "session_id": "mtest"})
    assert r_docs.status_code == 200
    assert len(search_calls) == 0
    assert any(s["type"] == "file" for s in r_docs.json()["sources"])

    # web mode -> web search only
    r_web = client.post("/ask", json={"question": "Latest news?", "mode": "web", "session_id": "mtest"})
    assert r_web.status_code == 200
    assert len(search_calls) == 1
    assert all(s["type"] == "web" for s in r_web.json()["sources"])

    # both mode -> file + web sources
    r_both = client.post("/ask", json={"question": "Zephyr and web?", "mode": "both", "session_id": "mtest"})
    assert r_both.status_code == 200
    src_types = {s["type"] for s in r_both.json()["sources"]}
    assert src_types == {"file", "web"}

    # Streaming text + audio chunks
    r_stream = client.post(
        "/ask/stream",
        json={"question": "Summarize Apollo", "mode": "docs", "voice": "default", "language": "en-in", "session_id": "mtest"},
    )
    assert r_stream.status_code == 200
    events = [json.loads(line) for line in r_stream.text.splitlines() if line.strip()]
    event_types = [e["type"] for e in events]
    assert "sources" in event_types
    assert "token" in event_types
    assert "audio" in event_types
    assert event_types[-1] == "done"

    # History persisted & cleared cleanly
    hist = client.get("/history?session_id=mtest").json()["messages"]
    assert len(hist) == 8
    assert client.delete("/history?session_id=mtest").status_code == 200
    assert client.get("/history?session_id=mtest").json()["messages"] == []


def test_voice_routes_mocked(isolated_client, monkeypatch):
    client, _ = isolated_client

    monkeypatch.setattr(
        main_mod,
        "transcribe_audio_with_info",
        lambda path, language="auto": {"text": "Hola mundo", "language": "es", "language_probability": 0.99},
    )
    monkeypatch.setattr(
        main_mod,
        "answer_question",
        lambda *a, **kw: {"answer": "Hola!", "sources": []},
    )
    monkeypatch.setattr(main_mod, "_synthesize_to_base64", lambda text, vn, language="en-in": "UklGRg==")

    tr = client.post(
        "/transcribe",
        data={"language": "auto"},
        files={"file": ("clip.wav", b"RIFF0000WAVE", "audio/wav")},
    )
    assert tr.status_code == 200
    assert tr.json()["language"] == "es"

    av = client.post(
        "/ask/voice",
        data={"mode": "web", "voice": "default", "language": "auto"},
        files={"file": ("clip.wav", b"RIFF0000WAVE", "audio/wav")},
    )
    assert av.status_code == 200
    assert av.json()["question"] == "Hola mundo"
    assert av.json()["audio_base64"] == "UklGRg=="


def test_optional_access_token_and_rate_limit(isolated_client, monkeypatch):
    client, _ = isolated_client
    monkeypatch.setenv("OPENQUERY_ACCESS_TOKEN", "secret-token-123")
    monkeypatch.setenv("OPENQUERY_RATE_LIMIT_RPM", "2")

    # Public routes stay accessible without token
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200

    # Protected routes reject without token
    assert client.get("/status").status_code == 401
    assert client.get("/status", headers={"Authorization": "Bearer secret-token-123"}).status_code == 200
    assert client.get("/status", headers={"X-API-Key": "secret-token-123"}).status_code == 200

    # Rate limit triggers 429 on 3rd request to /ask within 60s
    monkeypatch.setattr(main_mod, "answer_question", lambda *a, **kw: {"answer": "ok", "sources": []})
    monkeypatch.setattr(main_mod, "search_web", lambda *a, **kw: [])
    hdrs = {"Authorization": "Bearer secret-token-123"}
    assert client.post("/ask", json={"question": "q1", "mode": "web"}, headers=hdrs).status_code == 200
    assert client.post("/ask", json={"question": "q2", "mode": "web"}, headers=hdrs).status_code == 200
    r3 = client.post("/ask", json={"question": "q3", "mode": "web"}, headers=hdrs)
    assert r3.status_code == 429
