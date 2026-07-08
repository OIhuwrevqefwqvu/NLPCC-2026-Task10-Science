"""Persistent OCR cache keyed by image filename."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class OcrCache:
    by_key: dict[str, str]

    def get(self, img_path: str | None) -> str:
        if not img_path:
            return ""
        key = Path(str(img_path).strip()).name
        return self.by_key.get(key, "")

    def __len__(self) -> int:
        return len(self.by_key)


def load_ocr_cache(path: str | Path) -> OcrCache:
    path = Path(path)
    by_key: dict[str, str] = {}
    if not path.exists():
        print(f"[ocr_cache] not found: {path} (OCR disabled until built)")
        return OcrCache(by_key=by_key)
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = obj.get("key") or Path(obj.get("img_path", "")).name
            text = obj.get("ocr_text") or ""
            if key:
                by_key[key] = text
    print(f"[ocr_cache] loaded {len(by_key)} entries from {path}")
    return OcrCache(by_key=by_key)


def save_ocr_entry(path: Path, key: str, img_path: str, ocr_text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"key": key, "img_path": img_path, "ocr_text": ocr_text},
                ensure_ascii=False,
            )
            + "\n"
        )
