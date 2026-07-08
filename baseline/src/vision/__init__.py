"""P4 multimodal evidence: image loading and OCR."""

from .image_loader import resolve_image_path
from .ocr_cache import OcrCache, load_ocr_cache
from .ocr_extract import extract_ocr_text

__all__ = ["resolve_image_path", "extract_ocr_text", "OcrCache", "load_ocr_cache"]
