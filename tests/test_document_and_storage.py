"""Unit tests for document intelligence, OCR, persistence, and multilingual helpers."""

import pymupdf
from PIL import Image, ImageDraw

from app.chat_store import ChatStore
from app.pdf_processor import chunk_text, extract_text_from_file
from app.qa_engine import (
    build_retrieval_query,
    clean_text_for_speech,
    detect_text_language,
)
from app.vector_store import VectorStore
from app.voice_engine import get_supported_languages, resolve_language_key


def test_structure_aware_chunking():
    pages = [
        {
            "page_number": 1,
            "text": (
                "# Introduction\n"
                "OpenQuery processes voice, scanned PDFs, and documents locally on GPU.\n\n"
                "## Architecture\n"
                "It combines persistent FAISS retrieval with Gemini streaming and voice cloning."
            ),
        }
    ]
    chunks = chunk_text(pages, filename="guide.md", chunk_size=12, overlap=3)
    assert len(chunks) >= 2
    assert chunks[0]["section"] == "Introduction"
    assert chunks[0]["chunk_index"] == 1
    assert any(c["section"] == "Architecture" for c in chunks)


def test_image_and_scanned_pdf_ocr(tmp_path):
    img = Image.new("RGB", (640, 140), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 45), "OpenQuery 2026 OCR", fill="black")
    img_path = tmp_path / "sample.png"
    img.save(img_path)

    img_pages = extract_text_from_file(str(img_path))
    assert len(img_pages) == 1
    assert img_pages[0]["section"] == "Image OCR"
    assert "2026" in img_pages[0]["text"]

    pdf_path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=640, height=140)
    page.insert_image(page.rect, filename=str(img_path))
    doc.save(pdf_path)
    doc.close()

    pdf_pages = extract_text_from_file(str(pdf_path))
    assert len(pdf_pages) == 1
    assert pdf_pages[0]["section"] == "Scanned Page (OCR)"
    assert "2026" in pdf_pages[0]["text"]


def test_vector_store_persistence_and_file_removal(tmp_path):
    store = VectorStore(storage_dir=tmp_path)
    total = store.add_chunks([
        {"text": "Alpha project uses quantum caching.", "filename": "alpha.txt", "page_number": 1},
        {"text": "Beta project uses solar batteries.", "filename": "beta.txt", "page_number": 1},
    ])
    assert total == 2
    assert (tmp_path / "index.faiss").exists()
    assert (tmp_path / "chunks.json").exists()

    reloaded = VectorStore(storage_dir=tmp_path)
    assert reloaded.total_chunks == 2
    assert reloaded.get_uploaded_files() == ["alpha.txt", "beta.txt"]
    hits = reloaded.search("quantum caching", top_k=1)
    assert hits and hits[0][0]["filename"] == "alpha.txt"

    assert reloaded.remove_file("alpha.txt") is True
    assert reloaded.remove_file("missing.txt") is False

    reloaded_after = VectorStore(storage_dir=tmp_path)
    assert reloaded_after.get_uploaded_files() == ["beta.txt"]
    assert reloaded_after.total_chunks == 1

    reloaded_after.clear()
    assert reloaded_after.total_chunks == 0
    assert not (tmp_path / "index.faiss").exists()


def test_chat_store_persistence_and_cap(tmp_path):
    store = ChatStore(storage_dir=tmp_path, max_messages=4)
    for i in range(3):
        store.append_turn(f"Question {i}", f"Answer {i}", session_id="s1")

    reloaded = ChatStore(storage_dir=tmp_path, max_messages=4)
    msgs = reloaded.get_messages("s1")
    assert len(msgs) == 4
    assert msgs[0]["content"] == "Question 1"
    assert msgs[-1]["content"] == "Answer 2"

    reloaded.clear("s1")
    assert reloaded.get_messages("s1") == []


def test_multilingual_and_followup_helpers():
    assert resolve_language_key("auto") == "auto"
    assert resolve_language_key("en") == "en-in"
    assert resolve_language_key("zh-CN") == "zh"
    assert len(get_supported_languages()) >= 10

    assert detect_text_language("नमस्ते दुनिया।") == "hi"
    assert detect_text_language("これはテストです。") == "ja"
    assert detect_text_language("안녕하세요.") == "ko"
    assert detect_text_language("你好世界。") == "zh"
    assert detect_text_language("Hello world.") == "en-in"

    cleaned = clean_text_for_speech("नमस्ते [Doc 1] । यह **अच्छा** है ।")
    assert "नमस्ते।" in cleaned and "Doc 1" not in cleaned

    expanded = build_retrieval_query(
        "What does it use?",
        [{"role": "user", "content": "Tell me about Project Apollo"}],
    )
    assert "Project Apollo" in expanded
