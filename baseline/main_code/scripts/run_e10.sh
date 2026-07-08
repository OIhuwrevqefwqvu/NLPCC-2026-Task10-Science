#!/usr/bin/env bash
# E10: GRACE — Guideline-Routed Asymmetric Checklist Evaluation
set -euo pipefail
cd "$(dirname "$0")/.."
BASELINE=$(pwd)
REPO=$(dirname "$BASELINE")

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

GOLD="${GOLD:-outputs/dev_split_300/dev.jsonl}"
PRED="${PRED:-outputs/dev300_grace.jsonl}"
DECISIONS="${PRED%.jsonl}_decisions.jsonl"

_run() {
  python run.py \
    --input "$GOLD" \
    --output "$PRED" \
    --classifier grace \
    --retrieval hybrid \
    --mode sentence \
    "$@"
}

case "${1:-help}" in
  smoke)
    _run --limit 2 --dry-run --eval --gold "$GOLD"
    ;;
  infer)
    _run --resume "${@:2}"
    ;;
  infer-conservative)
    PRED="outputs/dev300_grace_conservative.jsonl"
    _run --grace-mode conservative --resume "${@:2}"
    ;;
  infer-nowitness)
    PRED="outputs/dev300_grace_nowitness.jsonl"
    _run --grace-no-witness --resume "${@:2}"
    ;;
  infer-norouter)
    PRED="outputs/dev300_grace_norouter.jsonl"
    _run --grace-skip-router --resume "${@:2}"
    ;;
  eval)
    OUT="outputs/e10_$(basename "$PRED" .jsonl)_eval.txt"
    python "$REPO/offline_eval/evaluate.py" \
      --track 1 --gold "$GOLD" --pred "$PRED" --match line \
      | tee "$OUT"
    ;;
  analyze)
    python scripts/analyze_grace.py \
      --gold "$GOLD" \
      --pred "$PRED" \
      --decisions "$DECISIONS" \
      --e5 outputs/dev300_hybrid.jsonl \
      --out "docs/E10_GRACE_$(basename "${PRED%.jsonl}").md"
    ;;
  ablations-day1)
    echo "[e10] Starting conservative + no-witness (background via nohup)"
    nohup bash "$0" infer-conservative >> outputs/e10_conservative_infer.log 2>&1 &
    echo "[e10] conservative PID=$!"
    nohup bash "$0" infer-nowitness >> outputs/e10_nowitness_infer.log 2>&1 &
    echo "[e10] no-witness PID=$!"
    ;;
  all)
    bash "$0" infer
    bash "$0" eval
    bash "$0" analyze
    ;;
  help|*)
    cat <<'EOF'
Usage: bash scripts/run_e10.sh <cmd>

  smoke              dry-run 2 records + eval
  infer              E10 full GRACE
  infer-conservative E10′ flat=Supported -> direct; else GRACE probes
  infer-nowitness    E10−W ablation (no witness gate)
  infer-norouter     E10−R ablation (skip router)
  eval               official metrics (set PRED=...)
  analyze            decision log analysis
  ablations-day1     run conservative + no-witness in background

Env: GOLD, PRED override paths.
Requires: DEEPSEEK_API_KEY in .env
EOF
    ;;
esac
