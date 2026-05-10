"""
extractor.py — KYC Document Extraction Pipeline
================================================
Supports ONLY: PDF, images (jpg/jpeg/png/webp/bmp/tiff), ZIP archives.
ZIP archives are unpacked recursively and their PDF/image contents are processed.

Extraction strategy per format:
  PDF   → PyMuPDF (fast text)  →  pdfplumber (tables)  →  OCR fallback (scanned)
  Image → loaded and base64-encoded for GPT-4o vision

Every extractor returns a unified dict with:
  text            : extracted text (may be empty for pure-image docs)
  page_images     : list of base64-encoded page/image renders for vision LLM
  text_source     : which extractor produced the text
  has_text        : True when meaningful text was extracted
  structural_meta : structural info (page count, file_type)
"""

import os
import re
import zipfile
import base64
import io
from pathlib import Path
from typing import List, Dict, Any

import fitz                       # PyMuPDF — fast PDF rendering and text extraction
from PIL import Image

# Optional dependencies — gracefully degrade if not installed.
try:
    import pdfplumber
    _HAS_PDFPLUMBER = True
except ImportError:
    _HAS_PDFPLUMBER = False

try:
    import pytesseract
    _HAS_OCR = True
except ImportError:
    _HAS_OCR = False


# ── Supported extensions ─────────────────────────────────────────────────────
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
SUPPORTED_PDF_EXTS   = {".pdf"}
# Used only to decide which files inside a ZIP are worth extracting.
SUPPORTED_ALL = SUPPORTED_IMAGE_EXTS | SUPPORTED_PDF_EXTS


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Strip control characters, collapse extra blank lines, trim trailing spaces."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def _file_type_for(path: str) -> str:
    """Map a file path to one of: 'pdf', 'image', or 'unknown'."""
    ext = Path(path).suffix.lower()
    if ext in SUPPORTED_PDF_EXTS:   return "pdf"
    if ext in SUPPORTED_IMAGE_EXTS: return "image"
    return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# ZIP EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_zip(zip_path: str, output_dir: str) -> List[str]:
    """
    Unpack a zip archive into output_dir and return paths of every supported
    file (PDFs and images only). Hidden / metadata entries (those starting with
    '.' or '__', e.g. macOS '__MACOSX/') are skipped.
    """
    found = []
    os.makedirs(output_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            # Skip hidden files and OS-generated metadata folders.
            if any(part.startswith((".", "__")) for part in Path(name).parts):
                continue
            if Path(name).suffix.lower() in SUPPORTED_ALL:
                zf.extract(member, output_dir)
                found.append(os.path.join(output_dir, name))
    return found


# ─────────────────────────────────────────────────────────────────────────────
# PDF EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def _extract_pdf_pymupdf(pdf_path: str) -> str:
    """Fast text extraction via PyMuPDF. Best for digitally-generated PDFs."""
    parts = []
    doc = fitz.open(pdf_path)
    try:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                parts.append(f"[Page {i+1}]\n{text}")
    finally:
        doc.close()
    return "\n\n".join(parts)


def _extract_pdf_pdfplumber(pdf_path: str) -> str:
    """
    Slower but more accurate text extraction — handles tables and complex
    layouts that PyMuPDF can flatten incorrectly.
    """
    if not _HAS_PDFPLUMBER:
        return ""
    parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_parts = []
            text = page.extract_text() or ""
            if text.strip():
                page_parts.append(text.strip())
            # Pull out any tables row-by-row so they appear in the extracted text.
            for table in page.extract_tables():
                for row in table:
                    row_text = "\t".join(cell.strip() for cell in row if cell)
                    if row_text:
                        page_parts.append(row_text)
            if page_parts:
                parts.append(f"[Page {i+1}]\n" + "\n".join(page_parts))
    return "\n\n".join(parts)


def _ocr_image_b64(image_b64: str) -> str:
    """OCR a base64 image with Tesseract. Returns '' if OCR isn't available."""
    if not _HAS_OCR:
        return ""
    try:
        img_bytes = base64.b64decode(image_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        return pytesseract.image_to_string(img, lang="eng").strip()
    except Exception:
        return ""


def extract_pdf(pdf_path: str) -> Dict[str, Any]:
    """
    Multi-pass PDF extraction.

    Pipeline:
      1. Render every page to a base64 PNG at 200 DPI (always — needed for
         the vision LLM step downstream).
      2. Run PyMuPDF and pdfplumber and keep whichever produced more text.
      3. If the result is suspiciously short (<100 chars/page on average),
         fall back to OCR on the rendered page images.
    """
    page_images: List[str] = []
    num_pages = 0

    # Pass 1 — render every page so the vision LLM can see the document layout.
    doc = fitz.open(pdf_path)
    try:
        num_pages = len(doc)
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            page_images.append(base64.b64encode(pix.tobytes("png")).decode())
    finally:
        doc.close()

    # Pass 2 — grab text via two engines and keep the richer output.
    text_pymupdf    = _clean_text(_extract_pdf_pymupdf(pdf_path))
    text_pdfplumber = _clean_text(_extract_pdf_pdfplumber(pdf_path)) if _HAS_PDFPLUMBER else ""

    if len(text_pdfplumber) > len(text_pymupdf):
        best_text   = text_pdfplumber
        text_source = "pdfplumber"
    else:
        best_text   = text_pymupdf
        text_source = "pymupdf"

    # Pass 3 — OCR fallback for scanned PDFs (very low char-per-page ratio).
    avg_chars = len(best_text) / max(num_pages, 1)
    if avg_chars < 100 and _HAS_OCR and page_images:
        ocr_parts = [_ocr_image_b64(img) for img in page_images[:3]]
        ocr_text  = _clean_text("\n\n".join(p for p in ocr_parts if p))
        if len(ocr_text) > len(best_text):
            best_text   = ocr_text
            text_source = "ocr_tesseract"

    return {
        "text":        best_text,
        "page_images": page_images,
        "num_pages":   num_pages,
        "text_source": text_source,
        "has_text":    len(best_text.strip()) > 50,
        "structural_meta": {
            "num_pages": num_pages,
            "file_type": "pdf",
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE HANDLING
# ─────────────────────────────────────────────────────────────────────────────

def image_to_base64(image_path: str) -> str:
    """
    Load any supported image, normalise it to JPEG, and return its base64 string.
    Normalising to JPEG ensures the GPT-4o vision endpoint accepts it regardless
    of the original format (BMP, TIFF, WEBP, etc.).
    """
    with open(image_path, "rb") as f:
        raw = f.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


# ─────────────────────────────────────────────────────────────────────────────
# UNIFIED DISPATCHER
# ─────────────────────────────────────────────────────────────────────────────

def extract_file(path: str) -> Dict[str, Any]:
    """
    Route a file to the correct extractor based on its extension.
    Returns the unified result dict described at the top of this module.
    """
    ftype = _file_type_for(path)

    if ftype == "pdf":
        return extract_pdf(path)

    if ftype == "image":
        # Images have no extractable text — vision LLM does all the work.
        b64 = image_to_base64(path)
        return {
            "text":        "",
            "page_images": [b64],
            "text_source": "vision_only",
            "has_text":    False,
            "structural_meta": {"file_type": "image"},
        }

    # Unsupported — caller filters these out before reaching extract_file,
    # but we return a safe stub anyway.
    return {
        "text":        f"[Unsupported file type: {Path(path).suffix}]",
        "page_images": [],
        "text_source": "none",
        "has_text":    False,
        "structural_meta": {"file_type": "unknown"},
    }


# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT UPLOAD HANDLER
# ─────────────────────────────────────────────────────────────────────────────

def collect_files_from_upload(uploaded_file, upload_dir: str) -> List[Dict[str, Any]]:
    """
    Save a Streamlit UploadedFile to disk, unpack it if it's a ZIP, and return
    a normalised list of files ready for extract_file().

    Each entry: {path, file_type, original_name}
    Only PDFs and images are returned — anything else is silently filtered out.
    """
    os.makedirs(upload_dir, exist_ok=True)
    file_name = uploaded_file.name
    save_path = os.path.join(upload_dir, file_name)

    # Persist the upload to disk so downstream extractors can re-read it.
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    ext = Path(file_name).suffix.lower()
    files: List[Dict[str, Any]] = []

    if ext == ".zip":
        # Unpack the ZIP into a sibling folder named after the archive.
        extract_dir = os.path.join(upload_dir, Path(file_name).stem)
        for fp in extract_zip(save_path, extract_dir):
            ftype = _file_type_for(fp)
            if ftype != "unknown":
                files.append({
                    "path":          fp,
                    "file_type":     ftype,
                    "original_name": os.path.basename(fp),
                })
    else:
        ftype = _file_type_for(save_path)
        if ftype != "unknown":
            files.append({
                "path":          save_path,
                "file_type":     ftype,
                "original_name": file_name,
            })

    return files
