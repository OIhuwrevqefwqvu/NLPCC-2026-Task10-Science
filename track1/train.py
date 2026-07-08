#!/usr/bin/env python3
"""Train Track 1 sentence classification model."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel
from track1.builder import safe_load_tokenizer

from track1.labels import LABEL2ID, TRACK1_LABELS
from track1.dataset import Track1SentenceDataset, collate_fn, load_jsonl
from track1.builder import build_fusion
from track1.loss import FocalLoss
from track1.model import EvidenceFusionModel
from offline_eval.evaluate import evaluate_track1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Track 1 sentence classifier.")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--val-data", required=True)
    parser.add_argument("--model-name", default="microsoft/deberta-v3-base")
    parser.add_argument("--fusion", choices=["mean", "attention", "hmef"], default="hmef")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--class-weight", action="store_true", help="Use class weights in cross entropy")
    parser.add_argument("--focal-loss", action="store_true", help="Use focal loss instead of cross-entropy")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal loss gamma")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-hf", action="store_true", help="Do not load HF encoder; use random lightweight encoder for debugging")
    return parser


def evaluate(model: torch.nn.Module, dataloader: DataLoader, device: torch.device) -> dict[str, Any]:
    raise NotImplementedError("Use evaluate_full to run full evaluation including offline_eval metrics")


def evaluate_full(model: torch.nn.Module, val_path: str, dataloader: DataLoader, device: torch.device, hf_model: AutoModel, tokenizer) -> dict[str, Any]:
    """Run evaluation and compute Track1 metrics via offline_eval."""
    model.eval()
    preds_by_id: dict[str, list[str]] = {}
    ids_order: list[str] = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", disable=False):
            # compute claim and evidence pooled embeddings via hf_model
            claim_ids = batch["claim_input_ids"].to(device)
            claim_mask = batch["claim_attention_mask"].to(device)
            ev_ids = batch["evidence_input_ids"].to(device)
            ev_mask = batch["evidence_attention_mask"].to(device)
            # get pooled
            claim_out = hf_model(input_ids=claim_ids, attention_mask=claim_mask).last_hidden_state
            claim_pool = (claim_out * claim_mask.unsqueeze(-1)).sum(1) / claim_mask.unsqueeze(-1).sum(1).clamp(min=1.0)
            ev_out = hf_model(input_ids=ev_ids, attention_mask=ev_mask).last_hidden_state
            ev_pool = (ev_out * ev_mask.unsqueeze(-1)).sum(1) / ev_mask.unsqueeze(-1).sum(1).clamp(min=1.0)
            # pass to fusion model
            out = model(claim_pool, {"text": ev_pool.unsqueeze(1)})
            logits = out.logits
            preds = logits.argmax(dim=-1).cpu().tolist()
            for sid, sent_idx, p in zip(batch["ids"], batch["sentence_indices"], preds):
                label = TRACK1_LABELS[p]
                preds_by_id.setdefault(sid, {})
                preds_by_id[sid][sent_idx] = label
                if sid not in ids_order:
                    ids_order.append(sid)
    # build pred_records in same order as gold
    gold_records = load_jsonl(Path(val_path))
    pred_records = []
    for gr in gold_records:
        sid = gr.get("id")
        sentence_labels = []
        labels_dict = preds_by_id.get(sid, {})
        # collect by sentence index
        for i in range(len(gr.get("sentences", [gr.get("claim_text")]))):
            sentence_labels.append(labels_dict.get(i, TRACK1_LABELS[0]))
        pred_records.append({"id": sid, "labels": sentence_labels})
    metrics = evaluate_track1(gold_records, pred_records)
    return metrics


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = torch.device(args.device)

    # build tokenizer and hf encoder (prefer local path; safe_load handles SentencePiece)
    tokenizer = safe_load_tokenizer(args.model_name)
    try:
        hf_model = AutoModel.from_pretrained(args.model_name).to(device)
    except Exception as e:
        print(f"Warning: failed to load HF model '{args.model_name}': {e}")
        if args.no_hf:
            hf_model = None
        else:
            raise

    train_dataset = Track1SentenceDataset(args.train_data, tokenizer, max_length=args.max_length, separate_claim_evidence=True)
    val_dataset = Track1SentenceDataset(args.val_data, tokenizer, max_length=args.max_length, separate_claim_evidence=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    hf_hidden = hf_model.config.hidden_size if (hf_model is not None and hasattr(hf_model.config, 'hidden_size')) else 768
    fusion_module = build_fusion(args.fusion, hidden_size=hf_hidden)
    model = EvidenceFusionModel(hidden_size=hf_hidden, num_labels=len(LABEL2ID), fusion=fusion_module)
    model.to(device)

    class_weight = None
    if args.class_weight:
        label_counts = Counter()
        for item in train_dataset.examples:
            label_counts[item["label"]] += 1
        weights = [0.0] * len(LABEL2ID)
        total = sum(label_counts.values())
        for label, idx in LABEL2ID.items():
            weights[idx] = total / (label_counts[idx] + 1e-6)
        class_weight = torch.tensor(weights, dtype=torch.float32, device=device)

    optimizer = AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps)

    best_score = -1.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Training epoch {epoch}"):
            claim_ids = batch["claim_input_ids"].to(device)
            claim_mask = batch["claim_attention_mask"].to(device)
            ev_ids = batch["evidence_input_ids"].to(device)
            ev_mask = batch["evidence_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # get pooled embeddings from hf_model
            claim_out = hf_model(input_ids=claim_ids, attention_mask=claim_mask).last_hidden_state
            claim_pool = (claim_out * claim_mask.unsqueeze(-1)).sum(1) / claim_mask.unsqueeze(-1).sum(1).clamp(min=1.0)
            ev_out = hf_model(input_ids=ev_ids, attention_mask=ev_mask).last_hidden_state
            ev_pool = (ev_out * ev_mask.unsqueeze(-1)).sum(1) / ev_mask.unsqueeze(-1).sum(1).clamp(min=1.0)

            outputs = model(claim_pool, {"text": ev_pool.unsqueeze(1)}, labels=labels)
            logits = outputs.logits
            if args.focal_loss:
                loss_fn = FocalLoss(alpha=class_weight, gamma=args.focal_gamma)
                loss = loss_fn(logits, labels)
            else:
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=class_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item() * labels.size(0)

        train_stats = {"loss": epoch_loss / len(train_dataset)}
        metrics = evaluate_full(model, args.val_data, val_loader, device, hf_model, tokenizer)
        print(f"Epoch {epoch}: train_loss={train_stats['loss']:.4f}, val_score={metrics['score']:.4f}")

        if metrics["score"] > best_score:
            best_score = metrics["score"]
            # save model weights and config
            torch.save(model.state_dict(), output_dir / "model.pt")
            with open(output_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump({"model_name": args.model_name, "fusion": args.fusion}, f, ensure_ascii=False, indent=2)
            print(f"Saved best model to {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
