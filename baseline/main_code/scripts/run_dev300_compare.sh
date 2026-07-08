#!/usr/bin/env bash
# Fair dev-300 comparison: Hybrid vs Hybrid+Rerank (same sentence mode, same dev split)
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

DEV="outputs/dev_split_300/dev.jsonl"
GOLD="$DEV"

echo "=== [1/2] P1 Hybrid only (300 dev) ==="
python run.py \
  --input "$DEV" \
  --output outputs/dev300_hybrid.jsonl \
  --gold "$GOLD" \
  --retrieval hybrid \
  --mode sentence \
  --resume

python ../offline_eval/evaluate.py \
  --track 1 --gold "$GOLD" --pred outputs/dev300_hybrid.jsonl --match line \
  | tee outputs/dev300_hybrid_eval.txt

echo ""
echo "=== [2/2] P1+P2 Hybrid + Rerank (300 dev) ==="
python run.py \
  --input "$DEV" \
  --output outputs/dev300_hybrid_rerank.jsonl \
  --gold "$GOLD" \
  --retrieval hybrid \
  --rerank \
  --mode sentence \
  --resume

python ../offline_eval/evaluate.py \
  --track 1 --gold "$GOLD" --pred outputs/dev300_hybrid_rerank.jsonl --match line \
  | tee outputs/dev300_hybrid_rerank_eval.txt

echo ""
echo "=== Done. See outputs/dev300_* ==="
