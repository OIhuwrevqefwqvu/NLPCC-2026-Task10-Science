"""Load Track 1 JSONL records."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class SentenceItem:
    sentence: str
    gold_types: list[str] = field(default_factory=list)


@dataclass
class Track1Record:
    id: str
    claim_text: str
    evidence_bundle: list[dict[str, Any]]
    sentences: list[SentenceItem]
    raw: dict[str, Any] = field(repr=False, default_factory=dict)


def _parse_sentences(record: dict[str, Any]) -> list[SentenceItem]:
    items: list[SentenceItem] = []
    for entry in record.get("sentence_label", []):
        if isinstance(entry, str):
            items.append(SentenceItem(sentence=entry))
        elif isinstance(entry, dict):
            items.append(
                SentenceItem(
                    sentence=entry.get("sentence", ""),
                    gold_types=entry.get("types", []) or [],
                )
            )
    return items


def _make_id(record: dict[str, Any], line_no: int) -> str:
    if record.get("id"):
        return str(record["id"])
    return f"track1-{line_no:06d}"


def load_jsonl(path: str | Path) -> list[Track1Record]:
    path = Path(path)
    records: list[Track1Record] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            records.append(
                Track1Record(
                    id=_make_id(raw, line_no),
                    claim_text=raw.get("claim_text", ""),
                    evidence_bundle=raw.get("evidence_bundle", []) or [],
                    sentences=_parse_sentences(raw),
                    raw=raw,
                )
            )
    print(f"[data_loader] loaded {len(records)} records from {path}")
    return records


def iter_jsonl(path: str | Path) -> Iterator[Track1Record]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            yield Track1Record(
                id=_make_id(raw, line_no),
                claim_text=raw.get("claim_text", ""),
                evidence_bundle=raw.get("evidence_bundle", []) or [],
                sentences=_parse_sentences(raw),
                raw=raw,
            )
