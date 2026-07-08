#!/usr/bin/env bash
# E8: LoRA dev300 inference + official eval (run after train_lora.py finishes)
set -euo pipefail
cd "$(dirname "$0")/.."
BASELINE=$(pwd)
REPO=$(dirname "$BASELINE")

ADAPTER="${1:-outputs/lora/checkpoints/qwen25_3b/final}"
BASE_MODEL="${2:-/root/autodl-tmp/models/Qwen2.5-3B-Instruct}"
PRED="outputs/dev300_lora_qwen3b.jsonl"
GOLD="outputs/dev_split_300/dev.jsonl"

echo "[E8] adapter=$ADAPTER"
echo "[E8] infer -> $PRED"
python finetune/infer_lora.py \
  --input "$GOLD" \
  --output "$PRED" \
  --adapter "$ADAPTER" \
  --base-model "$BASE_MODEL"

echo "[E8] evaluate"
python "$REPO/offline_eval/evaluate.py" \
  --track 1 \
  --gold "$GOLD" \
  --pred "$PRED" \
  --match line | tee outputs/e8_lora_eval.txt

echo "[E8] done pred=$PRED report=outputs/e8_lora_eval.txt"
