"""
loader.py  --  File se text nikalna.

Har file ka text ek list of "pages" ke roop mein wapas aata hai:
    [{"text": "...", "source": "notes.pdf", "page": 1}, ...]

page number citations ke liye chahiye. DOCX/TXT mein page nahi hota, wahan page = None.
"""
import io

import docx2txt
from pypdf import PdfReader


def load_file(filename: str, data: bytes) -> list[dict]:
    """File ka naam aur bytes lo, pages ki list wapas do."""
    name = filename.lower()
    if name.endswith(".pdf"):
        return _load_pdf(filename, data)
    if name.endswith(".docx"):
        return _load_docx(filename, data)
    if name.endswith(".txt"):
        return _load_txt(filename, data)
    raise ValueError(f"{filename}: unsupported file type (PDF, DOCX, and TXT are supported).")


def _load_pdf(filename, data):
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # khaali page (ya scanned image) chhod dete hain
            pages.append({"text": text, "source": filename, "page": number})
    return pages


def _load_docx(filename, data):
    text = docx2txt.process(io.BytesIO(data)).strip()
    return [{"text": text, "source": filename, "page": None}] if text else []


def _load_txt(filename, data):
    text = data.decode("utf-8", errors="ignore").strip()
    return [{"text": text, "source": filename, "page": None}] if text else []
