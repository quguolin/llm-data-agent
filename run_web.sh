#!/usr/bin/env bash
# 启动 Streamlit Web 版问卷分析 Agent
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"
VENV_PY="$SCRIPT_DIR/.venv/bin/python"

if [[ -f "$ENV_FILE" ]]; then
  set -o allexport
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +o allexport
fi

if [[ ! -x "$VENV_PY" ]]; then
  echo "❌  未找到虚拟环境 Python：$VENV_PY"
  exit 1
fi

if [[ -z "${LLM_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "❌  请在 .env 中填写 LLM_API_KEY"
  exit 1
fi

PORT="${STREAMLIT_PORT:-8501}"
echo "▶  启动 Web UI： http://localhost:${PORT}"
echo "▶  MODEL:       ${LLM_MODEL:-gpt-4o}"
echo ""

exec "$VENV_PY" -m streamlit run "$SCRIPT_DIR/app_streamlit.py" \
  --server.port "$PORT" \
  --server.address 0.0.0.0 \
  --browser.gatherUsageStats false
