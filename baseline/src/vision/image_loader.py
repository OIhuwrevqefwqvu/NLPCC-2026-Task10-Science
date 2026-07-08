"""Resolve official image paths to local files."""

from __future__ import annotations

from pathlib import Path


def resolve_image_path(
    img_path: str | None,
    image_root: str | Path,
) -> Path | None:
    if not img_path or not str(img_path).strip():
        return None
    root = Path(image_root)
    raw = Path(str(img_path).strip())
    candidates = [
        root / raw,
        root / raw.name,
        raw if raw.is_file() else None,
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return path
    return None


def image_path_from_bundle_item(item: dict) -> str | None:
    for key in ("img_path", "image_path", "img"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None
