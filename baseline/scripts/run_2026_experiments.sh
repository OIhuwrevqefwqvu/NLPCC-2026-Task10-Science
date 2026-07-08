#!/usr/bin/env bash
# 2026 experiment matrix — run individual jobs or all (see docs/EXPERIMENT_REDESIGN_2026.md)
set -euo pipefail
cd "$(dirname "$0")/.."
BASELINE=$(pwd)
REPO=$(dirname "$BASELINE")
DEV="outputs/dev_split_300/dev.jsonl"
GOLD="$DEV"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

run_eval() {
  local pred=$1
  echo "[2026-exp] evaluate $pred"
  python "$REPO/offline_eval/evaluate.py" --track 1 --gold "$GOLD" --pred "$pred" --match line \
    | tee "${pred%.jsonl}_eval.txt"
}

case "${1:-help}" in
  b1)
    # B1: 2026 retrieval + flat
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" python run.py \
      --input "$DEV" --output outputs/dev300_b1_2026_flat.jsonl \
      --retrieval hybrid --retrieval-profile 2026 --classifier flat \
      --eval --gold "$GOLD"
    ;;
  b1-rerank)
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" python run.py \
      --input "$DEV" --output outputs/dev300_b1_2026_rerank.jsonl \
      --retrieval hybrid --retrieval-profile 2026 --classifier flat --rerank \
      --eval --gold "$GOLD"
    ;;
  e7p)
    # E7′: conservative agentic (neg-only verify)
    HF_HUB_OFFLINE=1 python run.py \
      --input "$DEV" --output outputs/dev300_e7p_conservative.jsonl \
      --retrieval hybrid --retrieval-profile legacy \
      --classifier agentic --agentic-mode conservative \
      --eval --gold "$GOLD"
    ;;
  e7p-2026)
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" python run.py \
      --input "$DEV" --output outputs/dev300_e7p_2026_conservative.jsonl \
      --retrieval hybrid --retrieval-profile 2026 \
      --classifier agentic --agentic-mode conservative \
      --eval --gold "$GOLD"
    ;;
  sel-ocr)
    HF_HUB_OFFLINE=1 python run.py \
      --input "$DEV" --output outputs/dev300_b1_selocr.jsonl \
      --retrieval hybrid --retrieval-profile 2026 --classifier flat \
      --ocr --ocr-cache outputs/ocr_cache_dev300.jsonl --ocr-min-caption-len 80 \
      --eval --gold "$GOLD"
    ;;
  e8-resume)
    nohup python finetune/train_lora.py \
      --config finetune/configs/qwen25_3b_lora.yaml \
      --resume-from outputs/lora/checkpoints/qwen25_3b/checkpoint-1600 \
      >> outputs/lora/train.log 2>&1 &
    echo "[2026-exp] E8 resumed PID=$! log=outputs/lora/train.log"
    ;;
  e8-eval)
    bash scripts/run_e8_lora_eval.sh
    ;;
  help|*)
    cat <<'EOF'
Usage: bash scripts/run_2026_experiments.sh <job>

  b1          B1: 2026 retrieval (BGE-M3+SPECTER2) + flat
  b1-rerank   B1 + bge-reranker-v2-m3
  e7p         E7′ conservative agentic (legacy retrieval)
  e7p-2026    E7′ + 2026 retrieval
  sel-ocr     B1 + selective OCR (caption len < 80)
  e8-resume   Resume E8 LoRA from checkpoint-1600
  e8-eval     Run E8 dev300 inference + eval

Baseline reference: E5 legacy flat Score 0.493 (outputs/dev300_hybrid.jsonl)
EOF
    ;;
esac
