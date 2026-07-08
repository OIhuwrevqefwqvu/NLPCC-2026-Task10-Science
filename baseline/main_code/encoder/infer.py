#!/usr/bin/env python3
"""E9: Run encoder classifier on dev300 with E5-aligned Hybrid retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

BASELINE = Path(__file__).resolve().parents[1]
REPO = BASELINE.parent
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.torch_compat import patch_torch_load_for_local_models  # noqa: E402

patch_torch_load_for_local_models()

from src.data_loader import load_jsonl  # noqa: E402
from src.evidence_builder import flatten_evidence  # noqa: E402
from src.prompt import format_evidence_block, select_evidence_for_record  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402
from track1.builder import safe_load_tokenizer  # noqa: E402
from track1.labels import ID2LABEL  # noqa: E402

from encoder.dataset_builder import build_input_text  # noqa: E402


def _load_model(model_dir: str):
    tokenizer = safe_load_tokenizer(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"[encoder-infer] loaded model from {model_dir} device={device}")
    return model, tokenizer, device


def _predict(
    model,
    tokenizer,
    device: torch.device,
    text: str,
    *,
    max_length: int = 512,
) -> str:
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits
    pred_id = int(logits.argmax(dim=-1).item())
    label = ID2LABEL[pred_id]
    return label


def run_inference(
    input_path: str,
    output_path: str,
    *,
    model_dir: str,
    top_k: int = 5,
    candidate_k: int = 30,
    retrieval_profile: str = "legacy",
    max_length: int = 512,
    limit: int | None = None,
) -> None:
    records = load_jsonl(input_path)
    if limit is not None:
        records = records[:limit]
    model, tokenizer, device = _load_model(model_dir)

    print(
        f"[encoder-infer] hybrid_top5 profile={retrieval_profile} "
        f"top_k={top_k} records={len(records)}"
    )

    predictions: list[dict] = []
    for record in tqdm(records, desc="encoder-infer", unit="record"):
        docs = flatten_evidence(record.evidence_bundle)
        retriever = HybridRetriever(docs, candidate_k=candidate_k, profile=retrieval_profile)
        labels: list[str] = []
        for sent_item in record.sentences:
            retrieved = retriever.retrieve_docs(sent_item.sentence, top_k=top_k)
            evidence = select_evidence_for_record(docs, retrieved)
            evidence_text = format_evidence_block(evidence)
            text = build_input_text(record.claim_text, sent_item.sentence, evidence_text)
            label = _predict(model, tokenizer, device, text, max_length=max_length)
            labels.append(label)
        predictions.append({"id": record.id, "labels": labels})

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
    print(f"[encoder-infer] wrote {len(predictions)} records -> {output_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E9 encoder inference for Track 1")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--candidate-k", type=int, default=30)
    p.add_argument("--retrieval-profile", choices=("legacy", "2026"), default="legacy")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_inference(
        args.input,
        args.output,
        model_dir=args.model_dir,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        retrieval_profile=args.retrieval_profile,
        max_length=args.max_length,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
