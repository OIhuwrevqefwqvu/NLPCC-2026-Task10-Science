"""PyTorch Dataset for E9 encoder classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from track1.labels import LABEL2ID


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class EncoderSentenceDataset(Dataset):
    def __init__(
        self,
        source_path: str | Path,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
        inference: bool = False,
    ) -> None:
        self.rows = load_jsonl(source_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.inference = inference
        print(
            f"[encoder-dataset] loaded {len(self.rows)} rows from {source_path} "
            f"inference={inference}"
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        text = row.get("input_text") or row.get("text", "")
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt",
        )
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "id": row.get("id", str(idx)),
        }
        if not self.inference:
            label = row.get("label") or row.get("meta", {}).get("training_label")
            if label not in LABEL2ID:
                raise ValueError(f"unknown label {label!r} at idx={idx}")
            item["labels"] = torch.tensor(LABEL2ID[label], dtype=torch.long)
        return item


def collate_batch(batch: list[dict[str, Any]], pad_token_id: int = 0) -> dict[str, Any]:
    max_len = max(item["input_ids"].size(0) for item in batch)
    input_ids = []
    attention_mask = []
    labels = []
    ids = []
    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len - seq_len
        input_ids.append(
            torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        )
        attention_mask.append(
            torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
        )
        if "labels" in item:
            labels.append(item["labels"])
        ids.append(item["id"])
    out: dict[str, Any] = {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "ids": ids,
    }
    if labels:
        out["labels"] = torch.stack(labels)
    return out
