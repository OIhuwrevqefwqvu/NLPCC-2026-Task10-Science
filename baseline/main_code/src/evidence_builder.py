"""Flatten evidence from evidence_bundle into searchable documents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .vision.image_loader import image_path_from_bundle_item
from .vision.ocr_cache import OcrCache


@dataclass
class EvidenceDoc:
    doc_id: str
    text: str
    source_type: str  # text | image | table
    bundle_index: int
    caption_index: int
    img_path: str | None = None
    has_ocr: bool = False


def _collect_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
        return out
    return []


def _merge_caption_ocr(
    caption: str,
    ocr_text: str,
    *,
    min_caption_len: int = 0,
) -> tuple[str, bool]:
    caption = caption.strip()
    ocr_text = ocr_text.strip()
    if min_caption_len > 0 and len(caption) >= min_caption_len:
        return caption, False
    if not ocr_text:
        return caption, False
    if not caption:
        return f"[OCR extracted text]\n{ocr_text}", True
    return f"{caption}\n\n[OCR extracted text]\n{ocr_text}", True


def flatten_evidence(
    evidence_bundle: list[dict[str, Any]],
    *,
    ocr_cache: OcrCache | None = None,
    ocr_min_caption_len: int = 0,
) -> list[EvidenceDoc]:
    """Extract caption/text; optionally append cached OCR from img_path."""
    docs: list[EvidenceDoc] = []
    ocr_hits = 0

    for bundle_idx, item in enumerate(evidence_bundle):
        ev_type = (item.get("type") or "unknown").lower()
        img_path = image_path_from_bundle_item(item)
        ocr_text = ocr_cache.get(img_path) if ocr_cache is not None else ""

        if ev_type == "text":
            for cap_idx, text in enumerate(_collect_strings(item.get("text"))):
                docs.append(
                    EvidenceDoc(
                        doc_id=f"txt-{bundle_idx}-{cap_idx}",
                        text=text,
                        source_type="text",
                        bundle_index=bundle_idx,
                        caption_index=cap_idx,
                    )
                )
        elif ev_type == "image":
            captions = _collect_strings(item.get("image_caption"))
            if not captions:
                captions = [""]
            for cap_idx, caption in enumerate(captions):
                merged, has_ocr = _merge_caption_ocr(
                    caption, ocr_text, min_caption_len=ocr_min_caption_len
                )
                if has_ocr:
                    ocr_hits += 1
                docs.append(
                    EvidenceDoc(
                        doc_id=f"img-{bundle_idx}-{cap_idx}",
                        text=merged,
                        source_type="image",
                        bundle_index=bundle_idx,
                        caption_index=cap_idx,
                        img_path=img_path,
                        has_ocr=has_ocr,
                    )
                )
        elif ev_type == "table":
            captions = _collect_strings(item.get("table_caption"))
            if not captions:
                captions = [""]
            for cap_idx, caption in enumerate(captions):
                merged, has_ocr = _merge_caption_ocr(
                    caption, ocr_text, min_caption_len=ocr_min_caption_len
                )
                if has_ocr:
                    ocr_hits += 1
                docs.append(
                    EvidenceDoc(
                        doc_id=f"tbl-{bundle_idx}-{cap_idx}",
                        text=merged,
                        source_type="table",
                        bundle_index=bundle_idx,
                        caption_index=cap_idx,
                        img_path=img_path,
                        has_ocr=has_ocr,
                    )
                )

    print(
        f"[evidence_builder] flattened {len(docs)} docs "
        f"from {len(evidence_bundle)} bundle items"
        + (f" ocr_enriched={ocr_hits}" if ocr_cache is not None else "")
    )
    return docs
