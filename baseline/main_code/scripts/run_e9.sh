#!/usr/bin/env bash
# E9: Hybrid RAG + DeBERTa-v3 encoder classifier (third paradigm vs E5/E8)
set -euo pipefail
cd "$(dirname "$0")/.."
BASELINE=$(pwd)
REPO=$(dirname "$BASELINE")

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

CONFIG="encoder/configs/deberta_v3_e9.yaml"
MODEL="outputs/encoder/checkpoints/deberta_v3_e9/final"
PRED="outputs/dev300_encoder_deberta.jsonl"
GOLD="outputs/dev_split_300/dev.jsonl"

case "${1:-help}" in
  build)
    mkdir -p outputs/encoder
    python scripts/build_encoder_dataset.py "${@:2}"
    ;;
  train)
    python encoder/train.py --config "$CONFIG" "${@:2}"
    ;;
  infer)
    python encoder/infer.py \
      --input "$GOLD" \
      --output "$PRED" \
      --model-dir "$MODEL" \
      "${@:2}"
    ;;
  eval)
    python "$REPO/offline_eval/evaluate.py" \
      --track 1 --gold "$GOLD" --pred "$PRED" --match line \
      | tee outputs/e9_encoder_eval.txt
    ;;
  all)
    bash "$0" build
    bash "$0" train
    bash "$0" infer
    bash "$0" eval
    ;;
  help|*)
    cat <<'EOF'
Usage: bash scripts/run_e9.sh <cmd>

  build   Hybrid top-5 JSONL -> outputs/encoder/v1/
  train   DeBERTa-v3 fine-tune
  infer   dev300 inference
  eval    official metrics
  all     build + train + infer + eval

Paper role: E9 encoder-based evidence classifier vs E5/E8.
EOF
    ;;
esac
