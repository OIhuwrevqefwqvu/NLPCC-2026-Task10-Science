#!/usr/bin/env python3
"""Track1 dataset utilities: loading JSONL, building input text, dataset and collate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from PIL import Image
import torchvision.transforms as T

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from track1.labels import LABEL2ID, TRACK1_LABELS


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: each JSONL line must be an object")
            records.append(obj)
    return records


def build_evidence_text(evidence_bundle: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in evidence_bundle:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "text":
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        elif item_type == "table":
            captions = item.get("table_caption")
            if isinstance(captions, list):
                parts.extend(str(c).strip() for c in captions if isinstance(c, str) and c.strip())
            elif isinstance(captions, str) and captions.strip():
                parts.append(captions.strip())
        elif item_type == "image":
            captions = item.get("image_caption")
            if isinstance(captions, list):
                parts.extend(str(c).strip() for c in captions if isinstance(c, str) and c.strip())
            elif isinstance(captions, str) and captions.strip():
                parts.append(captions.strip())
    return " \n ".join(parts)


def build_evidence_text_from_fields(record: dict[str, Any]) -> str:
    """Build a combined evidence text from multiple possible fields.

    Supports new schema fields: `text_evidence` (list[str]), `table_caption` (list[str]),
    `figure_caption` (list[str]) and falls back to `evidence_bundle` for backward compatibility.
    """
    parts: list[str] = []
    # text_evidence: list of strings
    te = record.get("text_evidence")
    if isinstance(te, list):
        parts.extend([t.strip() for t in te if isinstance(t, str) and t.strip()])
    elif isinstance(te, str) and te.strip():
        parts.append(te.strip())

    # table_caption
    tc = record.get("table_caption")
    if isinstance(tc, list):
        parts.extend([t.strip() for t in tc if isinstance(t, str) and t.strip()])
    elif isinstance(tc, str) and tc.strip():
        parts.append(tc.strip())

    # figure_caption
    fc = record.get("figure_caption")
    if isinstance(fc, list):
        parts.extend([t.strip() for t in fc if isinstance(t, str) and t.strip()])
    elif isinstance(fc, str) and fc.strip():
        parts.append(fc.strip())

    # fallback to evidence_bundle
    eb = record.get("evidence_bundle")
    if isinstance(eb, list) and eb:
        parts.append(build_evidence_text(eb))

    return " \n ".join(parts)


def build_input_text(claim_text: str, sentence: str, evidence_text: str) -> str:
    parts = ["Claim:", claim_text.strip(), "Sentence:", sentence.strip()]
    if evidence_text:
        parts.extend(["Evidence:", evidence_text.strip()])
    return " \n ".join(parts)


class Track1SentenceDataset(Dataset):
    def __init__(
        self,
        source_path: str | Path,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
        inference: bool = False,
        separate_claim_evidence: bool = False,
        use_visual: bool = False,
    ) -> None:
        self.source_path = Path(source_path)
        self.source_dir = self.source_path.parent
        self.records = load_jsonl(self.source_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.inference = inference
        self.separate_claim_evidence = separate_claim_evidence
        self.use_visual = use_visual
        self.examples: list[dict[str, Any]] = []
        self._build_examples()

    def _build_examples(self) -> None:
        for record in self.records:
            sample_id = record.get("id")
            if not isinstance(sample_id, str):
                raise ValueError("Each record must have a string id")
            # support new schema: claim_sentence (single string) and evidence fields
            claim_text = record.get("claim_text")
            claim_sentence = record.get("claim_sentence")
            sentences = record.get("sentences")
            # normalize sentences: prefer `sentences` list, else use `claim_sentence` or `claim_text`
            if isinstance(sentences, list):
                sent_list = sentences
            elif isinstance(claim_sentence, str):
                sent_list = [claim_sentence]
            elif isinstance(claim_text, str):
                sent_list = [claim_text]
            else:
                raise ValueError(f"{sample_id}: missing claim text/sentences")

            # build evidence text from possible fields (text_evidence/table_caption/figure_caption)
            evidence_text = build_evidence_text_from_fields(record)

            for sentence_index, sentence in enumerate(sent_list):
                if not isinstance(sentence, str):
                    raise ValueError(f"{sample_id}: sentence at index {sentence_index} must be a string")
                example = {
                    "id": sample_id,
                    "sentence_index": sentence_index,
                        "input_text": build_input_text(claim_text or claim_sentence or "", sentence, evidence_text),
                        "claim_sentence": sentence,
                        "evidence_text": evidence_text,
                }
                # collect first image path if present in evidence bundle
                if isinstance(record.get("evidence_bundle"), list):
                    for it in record.get("evidence_bundle"):
                        if isinstance(it, dict) and it.get("type") == "image":
                            p = it.get("img_path") or it.get("image_path") or it.get("img")
                            if isinstance(p, str) and p:
                                example["figure_path"] = p
                                break
                if not self.inference:
                        labels = record.get("labels")
                        if isinstance(labels, str):
                            labels = [labels]
                        if not isinstance(labels, list):
                            raise ValueError(f"{sample_id}: labels must be a list or string")
                        if sentence_index >= len(labels):
                            raise ValueError(f"{sample_id}: labels length {len(labels)} does not match sentences {len(sent_list)}")
                        label = labels[sentence_index]
                        if label not in LABEL2ID:
                            raise ValueError(f"{sample_id}: unknown label {label!r}")
                        example["label"] = LABEL2ID[label]
                self.examples.append(example)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        example = self.examples[idx]
        if self.separate_claim_evidence:
            claim_tok = self.tokenizer(
                example["claim_sentence"], truncation=True, max_length=self.max_length, return_tensors="pt"
            )
            evidence_text = example.get("evidence_text", "") or ""
            evidence_tok = self.tokenizer(evidence_text, truncation=True, max_length=self.max_length, return_tensors="pt")
            item = {
                "claim_input_ids": claim_tok["input_ids"].squeeze(0),
                "claim_attention_mask": claim_tok["attention_mask"].squeeze(0),
                "evidence_input_ids": evidence_tok["input_ids"].squeeze(0),
                "evidence_attention_mask": evidence_tok["attention_mask"].squeeze(0),
                "id": example["id"],
                "sentence_index": example["sentence_index"],
            }
            # load image if available and requested
            if self.use_visual:
                figure = torch.zeros(3, 224, 224)
                fig_path = example.get("figure_path")
                if isinstance(fig_path, str) and fig_path:
                    p = Path(fig_path)
                    if not p.exists():
                        alt = self.source_dir / fig_path
                        if alt.exists():
                            p = alt
                        else:
                            alt = Path("data") / fig_path
                            if alt.exists():
                                p = alt
                    try:
                        img = Image.open(p).convert("RGB")
                        transform = T.Compose([
                            T.Resize(256),
                            T.CenterCrop(224),
                            T.ToTensor(),
                            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                        ])
                        figure = transform(img)
                    except Exception:
                        pass
                item["figure"] = figure
        else:
            tokenized = self.tokenizer(
                example["input_text"],
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            item = {
                "input_ids": tokenized["input_ids"].squeeze(0),
                "attention_mask": tokenized["attention_mask"].squeeze(0),
                "id": example["id"],
                "sentence_index": example["sentence_index"],
            }
        if not self.inference:
            item["label"] = torch.tensor(example["label"], dtype=torch.long)
        return item


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [item["id"] for item in batch]
    sentence_indices = [item["sentence_index"] for item in batch]
    output: dict[str, Any] = {"ids": ids, "sentence_indices": sentence_indices}
    # handle combined inputs
    if "input_ids" in batch[0]:
        input_ids = [item["input_ids"] for item in batch]
        attention_mask = [item["attention_mask"] for item in batch]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=0)
        attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)
        output.update({"input_ids": input_ids, "attention_mask": attention_mask})
    else:
        # handle separate claim/evidence
        if "claim_input_ids" in batch[0]:
            claim_ids = [item["claim_input_ids"] for item in batch]
            claim_mask = [item["claim_attention_mask"] for item in batch]
            claim_ids = torch.nn.utils.rnn.pad_sequence(claim_ids, batch_first=True, padding_value=0)
            claim_mask = torch.nn.utils.rnn.pad_sequence(claim_mask, batch_first=True, padding_value=0)
            output.update({"claim_input_ids": claim_ids, "claim_attention_mask": claim_mask})
        if "evidence_input_ids" in batch[0]:
            ev_ids = [item["evidence_input_ids"] for item in batch]
            ev_mask = [item["evidence_attention_mask"] for item in batch]
            ev_ids = torch.nn.utils.rnn.pad_sequence(ev_ids, batch_first=True, padding_value=0)
            ev_mask = torch.nn.utils.rnn.pad_sequence(ev_mask, batch_first=True, padding_value=0)
            output.update({"evidence_input_ids": ev_ids, "evidence_attention_mask": ev_mask})
        # handle visual tensors
        if "figure" in batch[0]:
            figs = [item["figure"] for item in batch]
            figs = torch.stack(figs, dim=0)
            output.update({"figure": figs})
    if "label" in batch[0]:
        output["labels"] = torch.stack([item["label"] for item in batch])
    return output


__all__ = ["Track1SentenceDataset", "collate_fn", "load_jsonl", "build_input_text", "build_evidence_text"]
