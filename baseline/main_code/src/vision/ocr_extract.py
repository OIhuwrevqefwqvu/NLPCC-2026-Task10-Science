"""OCR text extraction from figure/table images."""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image


def _clean_ocr_text(text: str, *, max_chars: int = 2000) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    return text


def extract_ocr_text(image_path: str | Path) -> str:
    """Run Tesseract OCR on a local image file."""
    import pytesseract

    path = Path(image_path)
    if not path.is_file():
        print(f"[ocr] missing image: {path}")
        return ""
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            raw = pytesseract.image_to_string(rgb, lang="eng")
    except OSError as exc:
        print(f"[ocr] failed to read {path}: {exc}")
        return ""
    cleaned = _clean_ocr_text(raw)
    print(f"[ocr] extracted {len(cleaned)} chars from {path.name}")
    return cleaned
