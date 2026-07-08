#!/usr/bin/env python3
"""Build offline OCR cache for all images referenced in JSONL records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
REPO = BASELINE.parent
sys.path.insert(0, str(BASELINE))

from src.vision.image_loader import image_path_from_bundle_item, resolve_image_path  # noqa: E402
from src.vision.ocr_cache import load_ocr_cache, save_ocr_entry  # noqa: E402
from src.vision.ocr_extract import extract_ocr_text  # noqa: E402


def collect_image_paths(jsonl_paths: list[Path]) -> dict[str, str]:
    """Return {filename_key: original img_path}."""
    paths: dict[str, str] = {}
    for jsonl in jsonl_paths:
        with jsonl.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                for item in record.get("evidence_bundle", []):
                    img_path = image_path_from_bundle_item(item)
                    if img_path:
                        key = Path(img_path).name
                        paths[key] = img_path
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description="Build OCR cache for evidence images")
    p.add_argument(
        "--input",
        nargs="+",
        default=[
            str(REPO / "data" / "traindev-track-1.jsonl"),
            str(BASELINE / "outputs" / "dev_split_300" / "dev.jsonl"),
        ],
    )
    p.add_argument(
        "--output",
        default=str(BASELINE / "outputs" / "ocr_cache.jsonl"),
    )
    p.add_argument(
        "--image-root",
        default=str(REPO / "data" / "images"),
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    output = Path(args.output)
    image_root = Path(args.image_root)
    existing = load_ocr_cache(output) if args.resume else OcrCache(by_key={})
    if not args.resume and output.exists():
        output.write_text("", encoding="utf-8")

    paths = collect_image_paths([Path(p) for p in args.input])
    keys = sorted(paths.keys())
    if args.limit is not None:
        keys = keys[: args.limit]

    print(f"[build_ocr_cache] unique images={len(keys)} image_root={image_root}")

    new_count = 0
    for i, key in enumerate(keys, 1):
        if key in existing.by_key:
            continue
        img_path = paths[key]
        local = resolve_image_path(img_path, image_root)
        if local is None:
            print(f"[build_ocr_cache] skip missing {img_path}")
            existing.by_key[key] = ""
            save_ocr_entry(output, key, img_path, "")
            continue
        ocr_text = extract_ocr_text(local)
        save_ocr_entry(output, key, img_path, ocr_text)
        existing.by_key[key] = ocr_text
        new_count += 1
        if i % 50 == 0:
            print(f"[build_ocr_cache] progress {i}/{len(keys)} new={new_count}")

    print(f"[build_ocr_cache] done new={new_count} total={len(existing.by_key)} -> {output}")


if __name__ == "__main__":
    main()
