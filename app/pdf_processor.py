"""Document text extraction, OCR, and structure-aware chunking utilities."""

import re
from pathlib import Path
from typing import List, Dict, Optional


SUPPORTED_FILE_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".xlsm",
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".log",
    ".py",
    ".js",
    ".ts",
    ".html",
    ".xml",
    ".yaml",
    ".yml",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}

_ocr_engine = None


def _get_ocr_engine():
    """Lazily initialize RapidOCR engine when OCR is needed."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _ocr_image_bytes_or_path(source) -> str:
    """Run local RapidOCR on an image path or PNG/JPEG bytes."""
    engine = _get_ocr_engine()
    result, _ = engine(source)
    if not result:
        return ""
    lines = [item[1].strip() for item in result if len(item) >= 2 and item[1] and item[1].strip()]
    return "\n".join(lines).strip()


def extract_text_from_pdf(file_path: str) -> List[Dict]:
    """
    Extract text from a PDF file page by page, falling back to local OCR
    on scanned or image-only pages.

    Returns a list of dicts with 'text', 'page_number', and optional 'section'.
    """
    pages: List[Dict] = []

    try:
        import pymupdf

        with pymupdf.open(file_path) as doc:
            for i, page in enumerate(doc):
                text = (page.get_text("text") or "").strip()
                section = None

                # Scanned or image-only PDF page fallback via RapidOCR
                if len(text) < 40:
                    try:
                        pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
                        ocr_text = _ocr_image_bytes_or_path(pix.tobytes("png"))
                        if len(ocr_text) > len(text):
                            text = ocr_text
                            section = "Scanned Page (OCR)"
                    except Exception as ocr_err:
                        print(f"OCR fallback skipped on page {i + 1}: {ocr_err}")

                if text:
                    entry = {
                        "text": text,
                        "page_number": i + 1,
                    }
                    if section:
                        entry["section"] = section
                    pages.append(entry)
        return pages
    except ImportError:
        from PyPDF2 import PdfReader

        reader = PdfReader(file_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                pages.append({
                    "text": text.strip(),
                    "page_number": i + 1,
                })
        return pages


def extract_text_from_image(file_path: str) -> List[Dict]:
    """Extract readable text from an image file using local RapidOCR."""
    text = _ocr_image_bytes_or_path(file_path)
    if not text:
        return []
    return [{
        "text": text,
        "page_number": 1,
        "section": "Image OCR",
    }]


def extract_text_from_file(file_path: str) -> List[Dict]:
    """
    Extract text from any supported document (.pdf, .docx, .xlsx, text/code, or image OCR).

    Returns a list of dicts with 'text' and 'page_number' keys.
    """
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)

    if ext in IMAGE_EXTENSIONS:
        return extract_text_from_image(file_path)

    if ext == ".docx":
        from docx import Document

        doc = Document(file_path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(c.text.strip() for c in row.cells if c.text and c.text.strip())
                if row_text:
                    parts.append(row_text)
        joined = "\n".join(parts).strip()
        return [{"text": joined, "page_number": 1}] if joined else []

    if ext in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(file_path, data_only=True, read_only=True)
        pages = []
        for idx, sheet in enumerate(wb.worksheets, 1):
            rows = []
            for row in sheet.iter_rows(values_only=True):
                cells = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if cells:
                    rows.append(" | ".join(cells))
            if rows:
                pages.append({
                    "text": f"Sheet: {sheet.title}\n" + "\n".join(rows),
                    "page_number": idx,
                    "section": f"Sheet: {sheet.title}",
                })
        wb.close()
        return pages

    if ext in SUPPORTED_FILE_EXTENSIONS:
        text = Path(file_path).read_text(encoding="utf-8", errors="replace").strip()
        return [{"text": text, "page_number": 1}] if text else []

    raise ValueError(f"Unsupported file type: {ext}")


_HEADING_MD_RE = re.compile(r"^#{1,6}\s+(.+)$")
_HEADING_NUM_RE = re.compile(r"^(?:\d+(?:\.\d+)*[.)]\s+|(?:Chapter|Section|Part)\s+\d+[:.\s-]+)(.{2,80})$", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _detect_heading(line: str) -> Optional[str]:
    """Identify markdown, numbered, or short title-style section headings."""
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return None
    m_md = _HEADING_MD_RE.match(stripped)
    if m_md:
        return m_md.group(1).strip()
    if stripped.startswith("Sheet: "):
        return stripped
    m_num = _HEADING_NUM_RE.match(stripped)
    if m_num and not stripped.endswith((".", ",", ";")):
        return stripped
    if stripped.isupper() and 3 <= len(stripped) <= 60 and any(c.isalpha() for c in stripped):
        return stripped.title()
    return None


def _split_oversized_block(block: str, max_words: int) -> List[str]:
    """Split a large paragraph along sentence boundaries before word fallback."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
    if len(sentences) <= 1:
        words = block.split()
        return [
            " ".join(words[i:i + max_words])
            for i in range(0, len(words), max_words)
            if words[i:i + max_words]
        ]

    parts: List[str] = []
    current: List[str] = []
    current_words = 0
    for sent in sentences:
        sent_words = len(sent.split())
        if sent_words > max_words:
            if current:
                parts.append(" ".join(current))
                current = []
                current_words = 0
            words = sent.split()
            for i in range(0, len(words), max_words):
                parts.append(" ".join(words[i:i + max_words]))
            continue

        if current_words + sent_words > max_words and current:
            parts.append(" ".join(current))
            current = [sent]
            current_words = sent_words
        else:
            current.append(sent)
            current_words += sent_words

    if current:
        parts.append(" ".join(current))
    return parts


def chunk_text(
    pages: List[Dict],
    filename: str,
    chunk_size: int = 350,
    overlap: int = 45,
) -> List[Dict]:
    """
    Split extracted pages into structure- and sentence-aware overlapping chunks.

    Each chunk retains metadata about its source file, page number, and active section.
    """
    chunks: List[Dict] = []
    chunk_counter = 0

    for page in pages:
        text = page["text"]
        page_num = page["page_number"]
        active_section = page.get("section")

        # Group lines into heading-tagged paragraph blocks
        raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
        units: List[Dict] = []

        for block in raw_blocks:
            lines = block.splitlines()
            first_heading = _detect_heading(lines[0])
            if first_heading and len(lines) == 1:
                active_section = first_heading
                units.append({"text": block, "section": active_section})
                continue
            if first_heading and len(lines) > 1:
                active_section = first_heading

            for sub in _split_oversized_block(block, chunk_size):
                units.append({"text": sub, "section": active_section})

        # Pack units cleanly up to chunk_size words, adding light tail overlap
        buf: List[str] = []
        buf_words = 0
        buf_section = active_section

        for unit in units:
            unit_text = unit["text"]
            unit_words = len(unit_text.split())
            unit_section = unit["section"]

            if buf and (buf_words + unit_words > chunk_size or (unit_section and buf_section and unit_section != buf_section and buf_words >= 80)):
                chunk_str = "\n\n".join(buf).strip()
                if chunk_str:
                    chunk_counter += 1
                    chunks.append({
                        "text": chunk_str,
                        "filename": filename,
                        "page_number": page_num,
                        "section": buf_section,
                        "chunk_index": chunk_counter,
                    })
                # Carry trailing overlap words into next chunk when staying in same section
                if overlap > 0 and unit_section == buf_section:
                    tail_words = chunk_str.split()[-overlap:]
                    buf = [" ".join(tail_words)] if tail_words else []
                    buf_words = len(tail_words)
                else:
                    buf = []
                    buf_words = 0

            if not buf:
                buf_section = unit_section
            buf.append(unit_text)
            buf_words += unit_words

        if buf:
            chunk_str = "\n\n".join(buf).strip()
            if chunk_str:
                chunk_counter += 1
                chunks.append({
                    "text": chunk_str,
                    "filename": filename,
                    "page_number": page_num,
                    "section": buf_section,
                    "chunk_index": chunk_counter,
                })

    return chunks
