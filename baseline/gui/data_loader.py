"""Data loading helpers for the experiment report GUI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASELINE = Path(__file__).resolve().parents[1]

TRACK1_LABELS = [
    "Supported",
    "Unsupported Causal Mechanistic",
    "Unsupported Entity",
    "Scope Overgeneralization",
    "Contradiction",
]

EXPERIMENTS: list[dict[str, str]] = [
    {"id": "E5", "name": "Hybrid + Flat LLM", "pred": "outputs/dev300_hybrid.jsonl"},
    {"id": "E6", "name": "+ Rerank", "pred": "outputs/dev300_hybrid_rerank.jsonl"},
    {"id": "P3 v2", "name": "Cascade", "pred": "outputs/dev300_cascade_v2.jsonl"},
    {"id": "P3.5", "name": "Conditional", "pred": "outputs/dev300_conditional.jsonl"},
    {"id": "E7", "name": "Agentic (full)", "pred": "outputs/dev300_agentic.jsonl"},
    {"id": "E7′", "name": "Agentic (conservative)", "pred": "outputs/dev300_e7p_conservative.jsonl"},
    {"id": "E8 v2a", "name": "LoRA + balance", "pred": "outputs/dev300_lora_v2a_qwen3b.jsonl"},
    {"id": "E9", "name": "DeBERTa-v3", "pred": "outputs/dev300_encoder_deberta.jsonl"},
    {"id": "E10", "name": "GRACE Full", "pred": "outputs/dev300_grace.jsonl"},
    {"id": "E10′", "name": "GRACE Conservative", "pred": "outputs/dev300_grace_conservative.jsonl"},
    {"id": "E10−W", "name": "GRACE No Witness", "pred": "outputs/dev300_grace_nowitness.jsonl"},
]

GOLD_PATH = BASELINE / "outputs/dev_split_300/dev.jsonl"
SUMMARY_PATH = BASELINE / "outputs/report/analysis_summary.json"
FIG_DIR = BASELINE / "outputs/report/figures"
GRACE_DECISIONS = BASELINE / "outputs/dev300_grace_decisions.jsonl"


@dataclass
class SentenceView:
    record_id: str
    sent_idx: int
    sentence: str
    gold_types: list[str]
    predictions: dict[str, str]


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_analysis_summary() -> dict | None:
    if not SUMMARY_PATH.exists():
        return None
    return load_json(SUMMARY_PATH)


def available_experiments() -> list[dict[str, str]]:
    out = []
    for exp in EXPERIMENTS:
        path = BASELINE / exp["pred"]
        if path.exists():
            out.append({**exp, "path": str(path)})
    return out


def load_predictions(exp_id: str) -> dict[str, list[str]]:
    exp = next((e for e in EXPERIMENTS if e["id"] == exp_id), None)
    if exp is None:
        return {}
    path = BASELINE / exp["pred"]
    preds: dict[str, list[str]] = {}
    for row in load_jsonl(path):
        preds[row["id"]] = row["labels"]
    return preds


def load_gold_records() -> list[dict]:
    return load_jsonl(GOLD_PATH)


def build_sentence_index(
    exp_ids: list[str],
    *,
    label_filter: str | None = None,
    mismatch_only: bool = False,
) -> list[SentenceView]:
    gold = load_gold_records()
    all_preds = {eid: load_predictions(eid) for eid in exp_ids}
    views: list[SentenceView] = []

    for rec in gold:
        rid = rec["id"]
        for si, item in enumerate(rec.get("sentence_label", [])):
            gold_types = item.get("types") or ["Supported"]
            if label_filter and label_filter != "全部" and label_filter not in gold_types:
                continue
            preds = {}
            for eid in exp_ids:
                labels = all_preds.get(eid, {}).get(rid, [])
                preds[eid] = labels[si] if si < len(labels) else "—"
            if mismatch_only:
                any_wrong = any(p not in gold_types for p in preds.values() if p != "—")
                if not any_wrong:
                    continue
            views.append(
                SentenceView(
                    record_id=rid,
                    sent_idx=si,
                    sentence=item.get("sentence", ""),
                    gold_types=gold_types,
                    predictions=preds,
                )
            )
    return views


def load_grace_decisions(limit: int = 5000) -> list[dict]:
    return load_jsonl(GRACE_DECISIONS)[:limit]


def figure_path(name: str) -> Path | None:
    p = FIG_DIR / name
    return p if p.exists() else None
