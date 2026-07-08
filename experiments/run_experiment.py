#!/usr/bin/env python3
"""Experiment manager: runs encoder x fusion experiments, logs CSV/MD and saves models.

Supports debug mode (lite encoder + FakeTokenizer) and HF mode (AutoTokenizer + HF encoder).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from torch.utils.data import DataLoader

from track1.builder import LiteEncoder, HFEncoder, build_fusion, VisualEncoder
from track1.dataset import Track1SentenceDataset, collate_fn
from track1.labels import LABEL2ID
from track1.loss import FocalLoss
from track1.model import EvidenceFusionModel
from offline_eval.evaluate import evaluate_track1, load_jsonl


class FakeTokenizer:
    def __init__(self, paths, max_vocab=20000):
        self.vocab = {"[PAD]": 0, "[UNK]": 1}
        freq = {}
        for p in paths:
            p = Path(p)
            if not p.exists():
                continue
            for line in p.open(encoding="utf-8"):
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                txt = obj.get("claim_text", "") + " " + " ".join(obj.get("sentences", []))
                for tok in txt.split():
                    freq[tok] = freq.get(tok, 0) + 1
        for tok, _ in sorted(freq.items(), key=lambda x: -x[1])[: max_vocab - len(self.vocab)]:
            self.vocab[tok] = len(self.vocab)

    def __call__(self, text, truncation=True, max_length=128, return_tensors="pt"):
        toks = text.split()[:max_length]
        ids = [self.vocab.get(t, self.vocab["[UNK]"]) for t in toks]
        import torch as _t

        return {"input_ids": _t.tensor([ids], dtype=_t.long), "attention_mask": _t.tensor([[1] * len(ids)], dtype=_t.long)}


def save_results_csv(path: Path, rows: list[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)


def append_markdown(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def save_json(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_yaml(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def plot_curves(history: list[dict[str, Any]], out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    epochs = [entry["epoch"] for entry in history]
    train_losses = [entry["train_loss"] for entry in history]
    val_losses = [entry["val_loss"] for entry in history]
    macro_f1 = [entry["macro_f1"] for entry in history]
    pem = [entry["pem"] for entry in history]
    score = [entry["score"] for entry in history]

    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(epochs, train_losses, marker="o", label="train_loss")
    plt.plot(epochs, val_losses, marker="o", label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "loss_curve.png")
    plt.close()

    plt.figure()
    plt.plot(epochs, macro_f1, marker="o", label="macro_f1")
    plt.plot(epochs, pem, marker="o", label="pem")
    plt.plot(epochs, score, marker="o", label="score")
    plt.xlabel("epoch")
    plt.ylabel("metric")
    plt.title("Validation Metrics")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "f1_curve.png")
    plt.close()


def run_single(exp: dict[str, Any], args):
    name = exp["name"]
    print(f"Running experiment {name}")
    out_dir = Path(args.output_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = int(exp.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    max_length = int(exp.get("max_length", 128))
    use_hf = exp.get("use_hf", True)
    if use_hf:
        from track1.builder import safe_load_tokenizer

        try:
            tokenizer = safe_load_tokenizer(exp.get("encoder"))
            encoder = HFEncoder(exp.get("encoder"), torch.device(args.device))
        except Exception as e:
            print(f"Warning: failed to load HF encoder/tokenizer '{exp.get('encoder')}': {e}")
            print("Falling back to FakeTokenizer and LiteEncoder for debugging.")
            tokenizer = FakeTokenizer([args.train_data, args.val_data])
            encoder = LiteEncoder(vocab_size=len(tokenizer.vocab), hidden_size=128, device=torch.device(args.device))
            use_hf = False
    else:
        tokenizer = FakeTokenizer([args.train_data, args.val_data])
        # lite encoder requires vocab size; reuse tokenizer vocab len
        encoder = LiteEncoder(vocab_size=len(tokenizer.vocab), hidden_size=128, device=torch.device(args.device))

    use_visual = bool(exp.get("use_visual", False))
    dataset_train = Track1SentenceDataset(args.train_data, tokenizer, max_length=max_length, separate_claim_evidence=True, use_visual=use_visual)
    dataset_val = Track1SentenceDataset(args.val_data, tokenizer, max_length=max_length, separate_claim_evidence=True, use_visual=use_visual)
    train_loader = DataLoader(dataset_train, batch_size=exp.get("batch_size", 16), shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(dataset_val, batch_size=exp.get("batch_size", 16), shuffle=False, collate_fn=collate_fn)

    device = torch.device(args.device)
    hidden_size = encoder.hidden_size if use_hf else encoder.embed.embedding_dim
    fusion_module = build_fusion(exp.get("fusion", "hmef"), hidden_size=hidden_size)
    model = EvidenceFusionModel(hidden_size=hidden_size, num_labels=5, fusion=fusion_module)
    model.to(device)

    visual_encoder = None
    if use_visual:
        visual_encoder = VisualEncoder(hidden_size=hidden_size, device=device)
        visual_encoder.train()

    class_weight = None
    if exp.get("class_weight", False):
        label_counts = Counter()
        for item in dataset_train.examples:
            label_counts[item["label"]] += 1
        total = sum(label_counts.values())
        weights = [total / (label_counts[i] + 1e-6) for i in range(len(LABEL2ID))]
        class_weight = torch.tensor(weights, dtype=torch.float32, device=torch.device(args.device))

    params = list(model.parameters())
    if visual_encoder is not None:
        params += list(visual_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=float(exp.get("lr", 2e-4)))
    # loss choice
    if exp.get("focal_loss", False):
        loss_fn = FocalLoss(alpha=class_weight if class_weight is not None else None, gamma=float(exp.get("focal_gamma", 2.0)))
    else:
        loss_fn = None

    best_score = -1.0
    results: dict[str, Any] = {"name": name}
    history: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(out_dir / "config.yaml", {"experiment": exp, "args": vars(args)})
    log_path = out_dir / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        print(message)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")

    log(f"Starting experiment {name}")
    log(f"Config: {json.dumps(exp, ensure_ascii=False)}")

    for epoch in range(1, int(exp.get("epochs", 1)) + 1):
        model.train()
        total_loss = 0.0
        tot = 0
        for batch in train_loader:
            claim_ids = batch["claim_input_ids"].to(device)
            claim_mask = batch["claim_attention_mask"].to(device)
            ev_ids = batch["evidence_input_ids"].to(device)
            ev_mask = batch["evidence_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if use_hf:
                claim_emb = encoder.model(input_ids=claim_ids, attention_mask=claim_mask).last_hidden_state
                claim_pool = (claim_emb * claim_mask.unsqueeze(-1)).sum(1) / claim_mask.unsqueeze(-1).sum(1).clamp(min=1.0)
                ev_emb = encoder.model(input_ids=ev_ids, attention_mask=ev_mask).last_hidden_state
                ev_pool = (ev_emb * ev_mask.unsqueeze(-1)).sum(1) / ev_mask.unsqueeze(-1).sum(1).clamp(min=1.0)
            else:
                claim_pool = encoder.encode(claim_ids, claim_mask)
                ev_pool = encoder.encode(ev_ids, ev_mask)

            evidence_inputs = {"text": ev_pool.unsqueeze(1)}
            if visual_encoder is not None and "figure" in batch:
                figure_batch = batch["figure"].to(device)
                figure_pool = visual_encoder(figure_batch)
                evidence_inputs["figure"] = figure_pool

            out = model(claim_pool, evidence_inputs, labels=None)
            logits = out.logits
            if loss_fn is not None:
                loss = loss_fn(logits, labels)
            else:
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=class_weight)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * labels.size(0)
            tot += labels.size(0)

        avg_loss = total_loss / tot if tot else 0.0

        # validation: collect predictions and compute metrics via offline_eval
        model.eval()
        predictions = []
        with torch.no_grad():
            for batch in val_loader:
                claim_ids = batch["claim_input_ids"].to(device)
                claim_mask = batch["claim_attention_mask"].to(device)
                ev_ids = batch["evidence_input_ids"].to(device)
                ev_mask = batch["evidence_attention_mask"].to(device)

                if use_hf:
                    claim_emb = encoder.model(input_ids=claim_ids, attention_mask=claim_mask).last_hidden_state
                    claim_pool = (claim_emb * claim_mask.unsqueeze(-1)).sum(1) / claim_mask.unsqueeze(-1).sum(1).clamp(min=1.0)
                    ev_emb = encoder.model(input_ids=ev_ids, attention_mask=ev_mask).last_hidden_state
                    ev_pool = (ev_emb * ev_mask.unsqueeze(-1)).sum(1) / ev_mask.unsqueeze(-1).sum(1).clamp(min=1.0)
                else:
                    claim_pool = encoder.encode(claim_ids, claim_mask)
                    ev_pool = encoder.encode(ev_ids, ev_mask)

                evidence_inputs = {"text": ev_pool.unsqueeze(1)}
                if visual_encoder is not None and "figure" in batch:
                    figure_batch = batch["figure"].to(device)
                    figure_pool = visual_encoder(figure_batch)
                    evidence_inputs["figure"] = figure_pool

                out = model(claim_pool, evidence_inputs, labels=None)
                logits = out.logits
                preds_batch = logits.argmax(dim=-1).cpu().tolist()
                from offline_eval.evaluate import TRACK1_LABELS as _TRACK1_LABELS
                for sid, sidx, p in zip(batch["ids"], batch["sentence_indices"], preds_batch):
                    lbl = _TRACK1_LABELS[p]
                    predictions.append({"id": sid, "sentence_index": sidx, "label": lbl})

        gold = load_jsonl(Path(args.val_data))
        converted_gold = []
        for g in gold:
            if "sentence_label" not in g and "labels" in g and isinstance(g.get("labels"), list):
                g2 = dict(g)
                g2["sentence_label"] = [{"types": [lab]} for lab in g2.get("labels", [])]
                converted_gold.append(g2)
            else:
                converted_gold.append(g)
        gold = converted_gold

        pred_by_id = {}
        for item in predictions:
            pred_by_id.setdefault(item["id"], {})[item["sentence_index"]] = item["label"]
        pred_records = []
        for gr in gold:
            sid = gr.get("id")
            n = len(gr.get("sentences", [gr.get("claim_text")]))
            labels_list = [pred_by_id.get(sid, {}).get(i, None) for i in range(n)]
            mapped = []
            for v in labels_list:
                if isinstance(v, str):
                    mapped.append(v)
                else:
                    mapped.append("Supported")
            pred_records.append({"id": sid, "labels": mapped})

        metrics = evaluate_track1(gold, pred_records)

        score = metrics.get("score", 0.0)
        epoch_metrics = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_loss": 0.0,
            "macro_f1": metrics.get("macro_f1", 0.0),
            "pem": metrics.get("pem", 0.0),
            "score": score,
        }
        history.append(epoch_metrics)
        log(f"Epoch {epoch}: train_loss={avg_loss:.4f}, score={score:.4f}, macro_f1={epoch_metrics['macro_f1']:.4f}, pem={epoch_metrics['pem']:.4f}")

        results.update({"epoch": epoch, "train_loss": avg_loss, "score": score})
        model_path = out_dir / f"model_epoch{epoch}.pt"
        torch.save(model.state_dict(), model_path)
        log(f"Saved checkpoint {model_path}")

    metrics_path = out_dir / "metrics.json"
    save_json(metrics_path, history)
    log(f"Saved metrics {metrics_path}")
    plot_curves(history, out_dir)
    log(f"Saved curves to {out_dir}")

    csv_path = Path(args.output_dir) / "results.csv"
    md_path = Path(args.output_dir) / "results.md"
    rows = [
        {"name": name, "fusion": exp.get("fusion"), "encoder": exp.get("encoder"), "score": results.get("score", 0.0), "train_loss": results.get("train_loss", 0.0)}
    ]
    save_results_csv(csv_path, rows)
    append_markdown(md_path, f"## {name}\n- fusion: {exp.get('fusion')}\n- encoder: {exp.get('encoder')}\n- score: {results.get('score', 0.0)}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="experiments/configs/experiments.yaml")
    p.add_argument("--train-data", required=True)
    p.add_argument("--val-data", required=True)
    p.add_argument("--output-dir", default="experiments/output")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    experiments = cfg.get("experiments", [])
    for exp in experiments:
        run_single(exp, args)


if __name__ == "__main__":
    main()
