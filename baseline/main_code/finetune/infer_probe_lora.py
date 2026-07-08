#!/usr/bin/env python3
"""E11: LoRA guideline-probe inference -> fused Track 1 labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

BASELINE = Path(__file__).resolve().parents[1]
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))

from src.utils.torch_compat import patch_torch_load_for_local_models  # noqa: E402

patch_torch_load_for_local_models()

from src.data_loader import load_jsonl  # noqa: E402
from src.evidence_builder import flatten_evidence  # noqa: E402
from src.grace.probes import PROBE_IDS, ProbeId, build_probe_prompt  # noqa: E402
from src.prompt import select_evidence_for_record  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402

from finetune.probe_fusion import fuse_probe_verdicts, validate_verdicts  # noqa: E402
from finetune.probe_prompts import build_probe_sft_messages, parse_probe_verdict  # noqa: E402


def _load_model(adapter_path: str, base_model: str, load_in_4bit: bool):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = None
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"[probe-infer] loaded adapter={adapter_path}")
    return model, tokenizer


def _predict_probe_verdicts_batch(
    model,
    tokenizer,
    claim_text: str,
    sentence: str,
    evidence_docs: list,
    *,
    max_new_tokens: int = 12,
    verbose: bool = False,
) -> dict[ProbeId, str]:
    """Run all 4 probes in one batched generate call."""
    import torch

    prompts: list[str] = []
    for probe_id in PROBE_IDS:
        messages = build_probe_sft_messages(
            probe_id,
            claim_text,
            sentence,
            evidence_docs,
            "not_violated",
        )[:2]
        prompts.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    inputs = tokenizer(
        prompts,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    verdicts: dict[ProbeId, str] = {}
    for i, probe_id in enumerate(PROBE_IDS):
        generated = tokenizer.decode(out[i][input_len:], skip_special_tokens=True)
        verdicts[probe_id] = parse_probe_verdict(generated)
        if verbose:
            print(f"[probe-infer] {probe_id} raw={generated!r} -> {verdicts[probe_id]}")
    return verdicts


def _predict_probe_verdict(
    model,
    tokenizer,
    probe_id: ProbeId,
    claim_text: str,
    sentence: str,
    evidence_docs: list,
    *,
    max_new_tokens: int = 16,
) -> str:
    import torch

    messages = build_probe_sft_messages(
        probe_id,
        claim_text,
        sentence,
        evidence_docs,
        "not_violated",
    )
    # Drop assistant — generation target
    messages = messages[:2]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokenizer.decode(
        out[0][inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    )
    verdict = parse_probe_verdict(generated)
    print(f"[probe-infer] {probe_id} raw={generated!r} -> {verdict}")
    return verdict


def run_inference(
    input_path: str,
    output_path: str,
    *,
    adapter_path: str,
    base_model: str,
    load_in_4bit: bool = True,
    limit: int | None = None,
    top_k: int = 5,
    candidate_k: int = 30,
    retrieval_profile: str = "legacy",
    max_new_tokens: int = 12,
    decisions_path: str | None = None,
    verbose: bool = False,
) -> None:
    records = load_jsonl(input_path)
    if limit is not None:
        records = records[:limit]
    model, tokenizer = _load_model(adapter_path, base_model, load_in_4bit)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    decisions: list[dict] = []
    predictions: list[dict] = []

    for record in tqdm(records, desc="probe-infer", unit="record"):
        docs = flatten_evidence(record.evidence_bundle)
        retriever = HybridRetriever(
            docs,
            candidate_k=candidate_k,
            profile=retrieval_profile,
        )
        labels: list[str] = []
        for sent_idx, sent_item in enumerate(record.sentences):
            retrieved = retriever.retrieve_docs(sent_item.sentence, top_k=top_k)
            evidence = select_evidence_for_record(docs, retrieved)
            verdicts = _predict_probe_verdicts_batch(
                model,
                tokenizer,
                record.claim_text,
                sent_item.sentence,
                evidence,
                max_new_tokens=max_new_tokens,
                verbose=verbose,
            )
            verdicts = validate_verdicts(verdicts)
            label = fuse_probe_verdicts(verdicts)
            labels.append(label)
            decisions.append(
                {
                    "id": record.id,
                    "sent_idx": sent_idx,
                    "sentence": sent_item.sentence,
                    "gold_types": sent_item.gold_types,
                    "probe_verdicts": verdicts,
                    "final_label": label,
                    "evidence_preview": build_probe_prompt(
                        "ENT",
                        record.claim_text,
                        sent_item.sentence,
                        evidence,
                    )[:500],
                }
            )
        predictions.append({"id": record.id, "labels": labels})

    with output_path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
    print(f"[probe-infer] wrote {len(predictions)} records -> {output_path}")

    if decisions_path:
        dpath = Path(decisions_path)
        dpath.parent.mkdir(parents=True, exist_ok=True)
        with dpath.open("w", encoding="utf-8") as f:
            for row in decisions:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[probe-infer] decisions -> {dpath}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E11 probe LoRA inference")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--base-model", default="/root/autodl-tmp/models/Qwen2.5-3B-Instruct")
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--candidate-k", type=int, default=30)
    p.add_argument("--retrieval-profile", choices=("legacy", "2026"), default="legacy")
    p.add_argument("--max-new-tokens", type=int, default=12)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--decisions", default=None, help="Optional probe verdict log JSONL")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_inference(
        args.input,
        args.output,
        adapter_path=args.adapter,
        base_model=args.base_model,
        load_in_4bit=not args.no_4bit,
        limit=args.limit,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        retrieval_profile=args.retrieval_profile,
        max_new_tokens=args.max_new_tokens,
        decisions_path=args.decisions,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
