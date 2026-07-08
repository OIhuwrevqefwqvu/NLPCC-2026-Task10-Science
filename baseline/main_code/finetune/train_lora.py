#!/usr/bin/env python3
"""Branch B: LoRA SFT on Track 1 sentence classification (E5-aligned prompts)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))

from finetune.config import DEFAULT_CONFIG, LoraTrainConfig  # noqa: E402


def _load_jsonl_messages(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"[lora-train] loaded {len(rows)} samples from {path}")
    return rows


def _format_sample(row: dict, tokenizer) -> dict:
    """Convert messages JSONL row to text for SFTTrainer."""
    messages = row["messages"]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text, "id": row.get("id", "")}


def _allow_torch_load_for_resume() -> None:
    """Resume needs .pt checkpoints; cu121 caps torch at 2.5.x."""
    import torch
    from packaging import version

    if version.parse(torch.__version__) >= version.parse("2.6.0"):
        return

    def _noop() -> None:
        return None

    patched: list[str] = []
    try:
        import transformers.utils.import_utils as iu

        iu.check_torch_load_is_safe = _noop
        patched.append("import_utils")
    except Exception as exc:
        print(f"[lora-train] warning: import_utils patch failed: {exc}")

    try:
        import transformers.utils as tu

        tu.check_torch_load_is_safe = _noop
        patched.append("utils")
    except Exception as exc:
        print(f"[lora-train] warning: utils patch failed: {exc}")

    try:
        import transformers.trainer as tr

        tr.check_torch_load_is_safe = _noop
        patched.append("trainer")
    except Exception as exc:
        print(f"[lora-train] warning: trainer patch failed: {exc}")

    # Local checkpoints use numpy objects in rng/optimizer state; trust our own files.
    _orig_load = torch.load

    def _trusted_load(*args, **kwargs):
        if kwargs.get("weights_only") is True:
            kwargs = {**kwargs, "weights_only": False}
        return _orig_load(*args, **kwargs)

    torch.load = _trusted_load  # type: ignore[method-assign]
    patched.append("torch.load(weights_only=False)")

    if patched:
        print(
            f"[lora-train] torch={torch.__version__} <2.6; "
            f"resume patches: {', '.join(patched)}"
        )


def train(cfg: LoraTrainConfig, *, dry_run: bool = False, resume_from: str | None = None) -> None:
    print(f"[lora-train] base_model={cfg.base_model} 4bit={cfg.load_in_4bit}")
    print(f"[lora-train] train={cfg.train_file} eval={cfg.eval_file}")
    print(f"[lora-train] output_dir={cfg.output_dir}")

    if dry_run:
        train_rows = _load_jsonl_messages(cfg.train_file)
        eval_rows = _load_jsonl_messages(cfg.eval_file)
        print(
            f"[lora-train] dry-run ok: train={len(train_rows)} eval={len(eval_rows)}"
        )
        return

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            "[lora-train] missing deps; install: "
            "pip install -r finetune/requirements.txt"
        ) from exc

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map.get(cfg.torch_dtype, torch.bfloat16)

    bnb_config = None
    if cfg.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.base_model,
        trust_remote_code=cfg.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        dtype=torch_dtype if not cfg.load_in_4bit else None,
        device_map="auto",
        trust_remote_code=cfg.trust_remote_code,
    )
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_rows = [_format_sample(r, tokenizer) for r in _load_jsonl_messages(cfg.train_file)]
    eval_rows = [_format_sample(r, tokenizer) for r in _load_jsonl_messages(cfg.eval_file)]
    train_ds = Dataset.from_list(train_rows)
    eval_ds = Dataset.from_list(eval_rows)

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sft_args = SFTConfig(
        output_dir=str(out),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        bf16=cfg.torch_dtype == "bfloat16",
        fp16=cfg.torch_dtype == "float16",
        max_length=cfg.max_seq_length,
        dataset_text_field="text",
        seed=cfg.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )
    print("[lora-train] starting SFT...")
    if resume_from:
        _allow_torch_load_for_resume()
        print(f"[lora-train] resume_from={resume_from}")
        trainer.train(resume_from_checkpoint=resume_from)
    else:
        trainer.train()
    trainer.save_model(str(out / "final"))
    tokenizer.save_pretrained(str(out / "final"))
    print(f"[lora-train] saved adapter -> {out / 'final'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Branch B LoRA SFT")
    p.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="YAML config path",
    )
    p.add_argument("--dry-run", action="store_true", help="Validate data only")
    p.add_argument(
        "--resume-from",
        default=None,
        help="Checkpoint dir to resume, e.g. outputs/lora/checkpoints/qwen25_3b/checkpoint-1600",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = LoraTrainConfig.from_yaml(args.config)
    train(cfg, dry_run=args.dry_run, resume_from=args.resume_from)


if __name__ == "__main__":
    main()
