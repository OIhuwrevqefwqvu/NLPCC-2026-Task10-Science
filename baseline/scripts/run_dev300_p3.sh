#!/usr/bin/env bash
# Dev-300: E5 flat vs P3 cascade (+ optional reflection)
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

DEV="outputs/dev_split_300/dev.jsonl"
GOLD="$DEV"
COMMON="--input $DEV --gold $GOLD --retrieval hybrid --rerank --mode sentence --resume"

echo "=== P3 Cascade (dev 300) ==="
python run.py $COMMON \
  --output outputs/dev300_cascade.jsonl \
  --classifier cascade

python ../offline_eval/evaluate.py --track 1 --gold "$GOLD" \
  --pred outputs/dev300_cascade.jsonl --match line \
  | tee outputs/dev300_cascade_eval.txt

echo ""
echo "=== P3 Cascade + Reflection (dev 300) ==="
python run.py $COMMON \
  --output outputs/dev300_cascade_reflect.jsonl \
  --classifier cascade --reflection

python ../offline_eval/evaluate.py --track 1 --gold "$GOLD" \
  --pred outputs/dev300_cascade_reflect.jsonl --match line \
  | tee outputs/dev300_cascade_reflect_eval.txt

echo "=== Done ==="
