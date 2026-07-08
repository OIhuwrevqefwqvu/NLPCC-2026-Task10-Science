#!/usr/bin/env bash
# E8 v2: build data -> QLoRA train -> dev300 eval (Hybrid + balance + short reason)
set -euo pipefail
cd "$(dirname "$0")/.."
BASELINE=$(pwd)
REPO=$(dirname "$BASELINE")
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

CONFIG="finetune/configs/qwen25_3b_lora_v2.yaml"
ADAPTER="outputs/lora/checkpoints/qwen25_3b_v2/final"
PRED="outputs/dev300_lora_v2_qwen3b.jsonl"
GOLD="outputs/dev_split_300/dev.jsonl"

case "${1:-help}" in
  build)
    python scripts/build_lora_dataset_v2.py "${@:2}"
    ;;
  train)
    python finetune/train_lora.py --config "$CONFIG" "${@:2}"
    ;;
  infer)
    python finetune/infer_lora.py \
      --input "$GOLD" \
      --output "$PRED" \
      --adapter "$ADAPTER" \
      --evidence-mode hybrid_top5 \
      --retrieval-profile legacy \
      --short-reason \
      "${@:2}"
    ;;
  eval)
    python "$REPO/offline_eval/evaluate.py" \
      --track 1 --gold "$GOLD" --pred "$PRED" --match line \
      | tee outputs/e8_v2_lora_eval.txt
    ;;
  all)
    bash "$0" build
    bash "$0" train
    bash "$0" infer
    bash "$0" eval
    ;;
  help|*)
    cat <<EOF
Usage: bash scripts/run_e8_v2.sh <cmd>

  build   Hybrid SFT JSONL -> outputs/lora/v2/
  train   QLoRA (config: $CONFIG)
  infer   dev300 hybrid inference -> $PRED
  eval    official metrics
  all     build + train + infer + eval

Debug build: bash scripts/run_e8_v2.sh build --limit 5
EOF
    ;;
esac
