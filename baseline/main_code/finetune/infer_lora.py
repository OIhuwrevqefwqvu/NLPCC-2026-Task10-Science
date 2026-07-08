#!/usr/bin/env python3
"""Run LoRA-tuned model on dev300 and write Track 1 predictions JSONL."""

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
from src.prompt import SYSTEM_PROMPT_SENTENCE, build_sentence_prompt, parse_single_label  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402
from src.prompt import select_evidence_for_record  # noqa: E402

from finetune.prompts import parse_short_label  # noqa: E402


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
    print(f"[lora-infer] loaded adapter={adapter_path}")
    return model, tokenizer


def _predict_label(
    model,
    tokenizer,
    user_prompt: str,
    *,
    max_new_tokens: int = 48,
    short_reason: bool = False,
) -> str:
    import torch

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_SENTENCE},
        {"role": "user", "content": user_prompt},
    ]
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
    generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    parser = parse_short_label if short_reason else parse_single_label
    label = parser(generated)
    print(f"[lora-infer] raw={generated!r} -> {label}")
    return label


def _evidence_for_sentence(
    record,
    sentence: str,
    *,
    evidence_mode: str,
    retriever: HybridRetriever | None,
    docs: list,
    top_k: int,
    candidate_k: int,
    profile: str,
):
    if evidence_mode == "hybrid_top5":
        if retriever is None:
            retriever = HybridRetriever(docs, candidate_k=candidate_k, profile=profile)
        retrieved = retriever.retrieve_docs(sentence, top_k=top_k)
        return select_evidence_for_record(docs, retrieved), retriever
    return docs, retriever


def run_inference(
    input_path: str,
    output_path: str,
    *,
    adapter_path: str,
    base_model: str,
    load_in_4bit: bool = True,
    limit: int | None = None,
    evidence_mode: str = "full_bundle",
    top_k: int = 5,
    candidate_k: int = 30,
    retrieval_profile: str = "legacy",
    short_reason: bool = False,
    max_new_tokens: int = 48,
) -> None:
    records = load_jsonl(input_path)
    if limit is not None:
        records = records[:limit]
    model, tokenizer = _load_model(adapter_path, base_model, load_in_4bit)

    print(
        f"[lora-infer] evidence_mode={evidence_mode} profile={retrieval_profile} "
        f"short_reason={short_reason} top_k={top_k}"
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions: list[dict] = []

    for record in tqdm(records, desc="lora-infer", unit="record"):
        docs = flatten_evidence(record.evidence_bundle)
        retriever = None
        labels: list[str] = []
        for sent_item in record.sentences:
            evidence, retriever = _evidence_for_sentence(
                record,
                sent_item.sentence,
                evidence_mode=evidence_mode,
                retriever=retriever,
                docs=docs,
                top_k=top_k,
                candidate_k=candidate_k,
                profile=retrieval_profile,
            )
            prompt = build_sentence_prompt(record.claim_text, sent_item.sentence, evidence)
            labels.append(
                _predict_label(
                    model,
                    tokenizer,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    short_reason=short_reason,
                )
            )
        predictions.append({"id": record.id, "labels": labels})

    with output_path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
    print(f"[lora-infer] wrote {len(predictions)} records -> {output_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA model inference for Track 1")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--adapter", required=True, help="Path to LoRA adapter (final/)")
    p.add_argument("--base-model", default="/root/autodl-tmp/models/Qwen2.5-3B-Instruct")
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--evidence-mode",
        choices=("full_bundle", "hybrid_top5"),
        default="full_bundle",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--candidate-k", type=int, default=30)
    p.add_argument("--retrieval-profile", choices=("legacy", "2026"), default="legacy")
    p.add_argument("--short-reason", action="store_true", help="E8 v2 label parser")
    p.add_argument("--max-new-tokens", type=int, default=48)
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
        evidence_mode=args.evidence_mode,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        retrieval_profile=args.retrieval_profile,
        short_reason=args.short_reason,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
