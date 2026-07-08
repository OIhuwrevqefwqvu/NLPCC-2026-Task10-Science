#!/usr/bin/env python3
"""Quick end-to-end test using a fake tokenizer and a tiny model.

This is for offline verification when transformers/HF models cannot be downloaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader

from track1.dataset import Track1SentenceDataset, collate_fn
from track1.labels import LABEL2ID


class FakeTokenizer:
    def __init__(self, source_paths: Iterable[str | Path], max_vocab: int = 50000):
        self.vocab: dict[str, int] = {"[PAD]": 0, "[UNK]": 1}
        self.max_vocab = max_vocab
        self._build_vocab(source_paths)

    def _build_vocab(self, source_paths: Iterable[str | Path]) -> None:
        freq: dict[str, int] = {}
        for p in source_paths:
            path = Path(p)
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    claim = obj.get("claim_text", "")
                    sentences = obj.get("sentences", [])
                    evidence = " ".join([str(x) for x in obj.get("evidence_bundle", [])])
                    text = f"{claim} {evidence} {' '.join(sentences)}"
                    for tok in text.split():
                        freq[tok] = freq.get(tok, 0) + 1
        # take most common
        items = sorted(freq.items(), key=lambda x: -x[1])[: self.max_vocab]
        idx = len(self.vocab)
        for tok, _ in items:
            if tok not in self.vocab:
                self.vocab[tok] = idx
                idx += 1

    def __call__(self, text: str, truncation: bool = True, max_length: int = 128, return_tensors: str = "pt"):
        toks = text.split()[:max_length]
        ids = [self.vocab.get(t, self.vocab["[UNK]"]) for t in toks]
        att = [1] * len(ids)
        import torch as _t

        return {"input_ids": _t.tensor([ids], dtype=_t.long), "attention_mask": _t.tensor([att], dtype=_t.long)}


class TinyClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, num_labels: int = 5):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc = nn.Linear(embed_dim, num_labels)

    def forward(self, input_ids, attention_mask=None, labels=None):
        x = self.embed(input_ids)  # (B, L, D)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            x = (x * mask).sum(1) / (mask.sum(1).clamp(min=1.0))
        else:
            x = x.mean(1)
        logits = self.fc(x)
        loss = None
        if labels is not None:
            loss_f = nn.CrossEntropyLoss()
            loss = loss_f(logits, labels)
        return type("O", (), {"loss": loss, "logits": logits})


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--train-data", required=True)
    p.add_argument("--val-data", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    device = torch.device(args.device)

    # build fake tokenizer from train+val
    tokenizer = FakeTokenizer([args.train_data, args.val_data], max_vocab=20000)
    vocab_size = len(tokenizer.vocab)
    print(f"Built fake vocab size={vocab_size}")

    train_ds = Track1SentenceDataset(args.train_data, tokenizer, max_length=args.max_length, inference=False)
    val_ds = Track1SentenceDataset(args.val_data, tokenizer, max_length=args.max_length, inference=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = TinyClassifier(vocab_size=vocab_size, embed_dim=64, num_labels=len(LABEL2ID)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
        print(f"Epoch {epoch} train_loss={total_loss/total:.4f}")

        # eval
        model.eval()
        correct = 0
        tot = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = out.logits.argmax(-1)
                correct += (preds == labels).sum().item()
                tot += labels.size(0)
        acc = correct / tot if tot else 0.0
        print(f"Epoch {epoch} val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
