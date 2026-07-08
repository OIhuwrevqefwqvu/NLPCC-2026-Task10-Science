"""Training configuration for Branch B LoRA."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

BASELINE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = BASELINE_DIR / "finetune" / "configs" / "qwen25_3b_lora.yaml"


@dataclass
class LoraTrainConfig:
    # Model
    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    trust_remote_code: bool = True
    load_in_4bit: bool = True
    torch_dtype: str = "bfloat16"

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    # Data
    train_file: str = "outputs/lora/train_sft.jsonl"
    eval_file: str = "outputs/lora/dev_sft.jsonl"
    max_seq_length: int = 2048

    # Training
    output_dir: str = "outputs/lora/checkpoints/qwen25_3b"
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 3
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LoraTrainConfig":
        path = Path(path)
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in raw.items() if k in known}
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            f.name: getattr(self, f.name)
            for f in self.__dataclass_fields__.values()  # type: ignore[attr-defined]
        }
