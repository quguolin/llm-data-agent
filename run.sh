#!/usr/bin/env bash
# LLM Data Agent：启动 CLI
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"
VENV_PY="$SCRIPT_DIR/.venv/bin/python"

# 加载 .env
if [[ -f "$ENV_FILE" ]]; then
  set -o allexport
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +o allexport
else
  echo "❌  未找到 .env 文件：$ENV_FILE"
  exit 1
fi

# 校验 venv
if [[ ! -x "$VENV_PY" ]]; then
  echo "❌  未找到虚拟环境 Python：$VENV_PY"
  echo "   请先执行：python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

# 校验 API Key
if [[ -z "${LLM_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "❌  请在 .env 中填写 LLM_API_KEY"
  exit 1
fi

# 准备日志目录（按 .env 中 LOG_DIR，缺省为 log）
LOG_DIR_ABS="$SCRIPT_DIR/${LOG_DIR:-log}"
mkdir -p "$LOG_DIR_ABS"

echo "▶  Python:     $VENV_PY"
echo "▶  BASE_URL:   ${LLM_BASE_URL:-厂商默认}"
echo "▶  MODEL:      ${LLM_MODEL:-gpt-4o}"
echo "▶  LOG_ENABLED=${LOG_ENABLED:-true}  LOG_LEVEL=${LOG_LEVEL:-INFO}  LOG_DIR=$LOG_DIR_ABS"
echo ""

exec "$VENV_PY" "$SCRIPT_DIR/demo.py" "$@"
