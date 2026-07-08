#!/usr/bin/env python3
"""E9: Fine-tune DeBERTa-v3 for sentence-level evidence classification."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

BASELINE = Path(__file__).resolve().parents[1]
REPO = BASELINE.parent
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.torch_compat import patch_torch_load_for_local_models  # noqa: E402

patch_torch_load_for_local_models()

from track1.builder import safe_load_tokenizer  # noqa: E402
from track1.labels import ID2LABEL, LABEL2ID, TRACK1_LABELS  # noqa: E402

from encoder.dataset import EncoderSentenceDataset, collate_batch, load_jsonl  # noqa: E402


def _load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _class_weights(train_rows: list[dict], device: torch.device) -> torch.Tensor | None:
    counts = Counter()
    for row in train_rows:
        label = row.get("label") or row.get("meta", {}).get("training_label")
        if label in LABEL2ID:
            counts[LABEL2ID[label]] += 1
    if not counts:
        return None
    total = sum(counts.values())
    weights = []
    for i in range(len(TRACK1_LABELS)):
        c = counts.get(i, 1)
        weights.append((total / (len(TRACK1_LABELS) * c)) ** 0.5)
    w = torch.tensor(weights, dtype=torch.float32, device=device)
    print(f"[encoder-train] class_weight={ {ID2LABEL[i]: round(float(w[i]), 3) for i in range(len(w))} }")
    return w


def train_encoder(cfg: dict, *, device_name: str = "cuda") -> Path:
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    print(f"[encoder-train] device={device}")

    model_name = cfg["model_name"]
    train_path = cfg["train_data"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = safe_load_tokenizer(model_name)
    train_ds = EncoderSentenceDataset(train_path, tokenizer, max_length=int(cfg.get("max_length", 512)))
    train_rows = load_jsonl(train_path)
    class_weight = _class_weights(train_rows, device) if cfg.get("class_weight", True) else None

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(TRACK1_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        torch_dtype=torch.float32,
    )
    model.to(device)
    model.float()

    batch_size = int(cfg.get("batch_size", 16))
    epochs = int(cfg.get("epochs", 3))
    lr = float(cfg.get("lr", 2e-5))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.1))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))

    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_token_id=tokenizer.pad_token_id or 0),
    )
    total_steps = len(loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weight)

    log_path = output_dir / "train.log"
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        pbar = tqdm(loader, desc=f"epoch {epoch}/{epochs}", unit="batch")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = out.logits.float()
            loss = loss_fn(logits, labels)
            if not torch.isfinite(loss):
                log(f"[encoder-train] skip non-finite loss at epoch={epoch}")
                optimizer.zero_grad()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += float(loss.item())
            n_batches += 1
            pbar.set_postfix(loss=f"{total_loss / n_batches:.4f}")

        avg_loss = total_loss / max(n_batches, 1)
        entry = {"epoch": epoch, "train_loss": avg_loss}
        history.append(entry)
        msg = f"[encoder-train] epoch={epoch} train_loss={avg_loss:.4f}"
        print(msg)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    with (output_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"[encoder-train] saved -> {final_dir}")
    return final_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E9 encoder classifier training")
    p.add_argument("--config", default="encoder/configs/deberta_v3_e9.yaml")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = _load_config(BASELINE / args.config)
    train_encoder(cfg, device_name=args.device)


if __name__ == "__main__":
    main()
