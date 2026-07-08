#!/usr/bin/env bash
# Launch experiment report GUI (Streamlit)
set -euo pipefail
cd "$(dirname "$0")/.."
BASELINE=$(pwd)

pip install -q -r gui/requirements.txt 2>/dev/null || pip install streamlit pandas

PORT="${PORT:-8501}"
echo "[gui] starting Streamlit on port $PORT"
echo "[gui] AutoDL: 控制台 -> 自定义服务 -> 端口 $PORT"

exec streamlit run gui/app.py \
  --server.port="$PORT" \
  --server.address=0.0.0.0 \
  --browser.gatherUsageStats=false \
  "$@"
