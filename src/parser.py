"""Document text extraction (pipeline stage: Resume PDF/DOCX -> raw text).

pdfplumber (MIT) is used instead of PyMuPDF (AGPL) to keep the repository's
licence simple. Scanned (image-only) PDFs are detected and reported, not OCR'd;
OCR is out of scope for v1.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import pdfplumber
import docx

MIN_CHARS_PER_PAGE = 100  # below this a PDF page is probably an image


@dataclass
class ParsedDocument:
    """Result of text extraction.

    Attributes:
        text: extracted plain text (may be empty).
        source_type: "pdf", "docx" or "txt".
        n_pages: page count for PDFs, else None.
        warnings: human-readable problems found during extraction.
    """
    text: str
    source_type: str
    n_pages: int | None = None
    warnings: list[str] = field(default_factory=list)


def _extract_pdf(data: bytes) -> ParsedDocument:
    pages, warnings = [], []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        n_pages = len(pdf.pages)
        for page in pdf.pages:
            # x_tolerance keeps words together in tightly kerned resumes
            pages.append(page.extract_text(x_tolerance=1.5) or "")
    text = "\n".join(pages)
    if n_pages and len(text.strip()) / n_pages < MIN_CHARS_PER_PAGE:
        warnings.append(
            "Very little text could be extracted. The PDF may be a scanned image; "
            "upload a text-based PDF or DOCX."
        )
    return ParsedDocument(text=text, source_type="pdf", n_pages=n_pages, warnings=warnings)


def _extract_docx(data: bytes) -> ParsedDocument:
    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    # Many resume templates put content in tables; read them row by row.
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(dict.fromkeys(cells)))  # de-dup merged cells
    warnings = [] if any(p.strip() for p in parts) else ["No text found in the DOCX file."]
    return ParsedDocument(text="\n".join(parts), source_type="docx", warnings=warnings)


def extract_text(source: Union[str, Path, bytes], filename: str | None = None) -> ParsedDocument:
    """Extract plain text from a PDF, DOCX or TXT document.

    Purpose: first stage of the pipeline for both resumes and uploaded JDs.
    Inputs:
        source: a file path, or raw bytes (e.g. from a Streamlit upload).
        filename: required when `source` is bytes, used to infer the type.
    Outputs: ParsedDocument with text and any extraction warnings.
    Assumptions: text-based documents; single- or simple multi-column layouts.
        Complex multi-column layouts may interleave columns (a known limitation
        to quantify in the parsing evaluation).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        data = path.read_bytes()
    else:
        data = source
    if not filename:
        raise ValueError("filename is required when passing raw bytes")

    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(data)
    if suffix == ".docx":
        return _extract_docx(data)
    if suffix in {".txt", ".md"}:
        return ParsedDocument(text=data.decode("utf-8", errors="replace"), source_type="txt")
    raise ValueError(f"Unsupported file type '{suffix}'. Use PDF, DOCX or TXT.")
