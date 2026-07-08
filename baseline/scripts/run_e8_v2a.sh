#!/usr/bin/env bash
# E8 v2a: balance-first + full bundle + label-only (no Hybrid)
set -euo pipefail
cd "$(dirname "$0")/.."
BASELINE=$(pwd)
REPO=$(dirname "$BASELINE")

CONFIG="finetune/configs/qwen25_3b_lora_v2a.yaml"
ADAPTER="outputs/lora/checkpoints/qwen25_3b_v2a/final"
PRED="outputs/dev300_lora_v2a_qwen3b.jsonl"
GOLD="outputs/dev_split_300/dev.jsonl"

case "${1:-help}" in
  build)
    python scripts/build_lora_dataset_v2a.py "${@:2}"
    ;;
  train)
    python finetune/train_lora.py --config "$CONFIG" "${@:2}"
    ;;
  infer)
    python finetune/infer_lora.py \
      --input "$GOLD" \
      --output "$PRED" \
      --adapter "$ADAPTER" \
      --evidence-mode full_bundle \
      "${@:2}"
    ;;
  eval)
    python "$REPO/offline_eval/evaluate.py" \
      --track 1 --gold "$GOLD" --pred "$PRED" --match line \
      | tee outputs/e8_v2a_lora_eval.txt
    ;;
  all)
    bash "$0" build
    bash "$0" train
    bash "$0" infer
    bash "$0" eval
    ;;
  help|*)
    cat <<EOF
Usage: bash scripts/run_e8_v2a.sh <cmd>

  build   Balance-first SFT JSONL -> outputs/lora/v2a/  (~1 min)
  train   QLoRA ($CONFIG)
  infer   dev300 full-bundle inference -> $PRED
  eval    official metrics
  all     build + train + infer + eval

Paper role: isolate class-collapse fix before E8 v3 (+Hybrid).
EOF
    ;;
esac
