"""Document text extraction and chunking utilities."""

from pathlib import Path
from PyPDF2 import PdfReader
from typing import List, Dict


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
}


def extract_text_from_pdf(file_path: str) -> List[Dict]:
    """
    Extract text from a PDF file, page by page.

    Returns a list of dicts with 'text' and 'page_number' keys.
    """
    reader = PdfReader(file_path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({
                "text": text.strip(),
                "page_number": i + 1,
            })

    return pages


def extract_text_from_file(file_path: str) -> List[Dict]:
    """
    Extract text from any supported document (.pdf, .docx, .xlsx, text/code files).

    Returns a list of dicts with 'text' and 'page_number' keys.
    """
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)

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
                })
        wb.close()
        return pages

    if ext in SUPPORTED_FILE_EXTENSIONS:
        text = Path(file_path).read_text(encoding="utf-8", errors="replace").strip()
        return [{"text": text, "page_number": 1}] if text else []

    raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(pages: List[Dict], filename: str,
               chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
    """
    Split extracted pages into smaller overlapping chunks for embedding.

    Each chunk retains metadata about its source file and page number.
    """
    chunks = []

    for page in pages:
        text = page["text"]
        page_num = page["page_number"]

        # Split text into words and create chunks
        words = text.split()

        if len(words) <= chunk_size:
            chunks.append({
                "text": text,
                "filename": filename,
                "page_number": page_num,
            })
        else:
            for start in range(0, len(words), chunk_size - overlap):
                end = min(start + chunk_size, len(words))
                chunk_text_str = " ".join(words[start:end])

                if chunk_text_str.strip():
                    chunks.append({
                        "text": chunk_text_str,
                        "filename": filename,
                        "page_number": page_num,
                    })

                if end == len(words):
                    break

    return chunks
