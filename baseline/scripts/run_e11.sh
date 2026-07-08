#!/usr/bin/env bash
# E11: Guideline Probe LoRA — 4 binary probes, hybrid top-5, asymmetric fusion
set -euo pipefail
cd "$(dirname "$0")/.."
BASELINE=$(pwd)
REPO=$(dirname "$BASELINE")

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

CONFIG="finetune/configs/qwen25_3b_lora_e11.yaml"
ADAPTER="outputs/lora/checkpoints/qwen25_3b_e11/final"
GOLD="outputs/dev_split_300/dev.jsonl"
PRED="outputs/dev300_lora_e11_probe.jsonl"
DECISIONS="${PRED%.jsonl}_decisions.jsonl"

case "${1:-help}" in
  build)
    python scripts/build_probe_dataset.py "${@:2}"
    ;;
  train)
    python finetune/train_lora.py --config "$CONFIG" "${@:2}"
    ;;
  train-dry)
    python finetune/train_lora.py --config "$CONFIG" --dry-run
    ;;
  infer)
    python finetune/infer_probe_lora.py \
      --input "$GOLD" \
      --output "$PRED" \
      --adapter "$ADAPTER" \
      --decisions "$DECISIONS" \
      "${@:2}"
    ;;
  eval)
    python "$REPO/offline_eval/evaluate.py" \
      --track 1 --gold "$GOLD" --pred "$PRED" --match line \
      | tee outputs/e11_probe_lora_eval.txt
    ;;
  smoke)
    python scripts/test_probe_e11.py
    ;;
  all)
    bash "$0" build
    bash "$0" train
    bash "$0" infer
    bash "$0" eval
    ;;
  help|*)
    cat <<EOF
Usage: bash scripts/run_e11.sh <cmd>

  build       Hybrid top-5 probe SFT JSONL -> outputs/lora/e11/
  train       QLoRA multi-probe SFT ($CONFIG)
  train-dry   Validate data paths only
  infer       dev300 4-probe fusion -> $PRED
  eval        official metrics -> outputs/e11_probe_lora_eval.txt
  smoke       unit tests + 2-record dataset dry-run
  all         build + train + infer + eval

Paper role: E11 Guideline Probe LoRA (non-symmetric falsification, local deploy).
EOF
    ;;
esac
