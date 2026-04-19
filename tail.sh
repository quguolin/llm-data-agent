#!/usr/bin/env bash
# 实时查看 Agent 日志
# 用法：
#   ./tail.sh           # 跟随 agent.log
#   ./tail.sh error     # 跟随 error.log
#   ./tail.sh all       # 同时跟随 agent.log 和 error.log
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

if [[ -f "$ENV_FILE" ]]; then
  set -o allexport
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +o allexport
fi

LOG_DIR_ABS="$SCRIPT_DIR/${LOG_DIR:-log}"

if [[ "${LOG_ENABLED:-true}" != "true" && "${LOG_ENABLED:-true}" != "1" ]]; then
  echo "⚠️  当前 LOG_ENABLED=${LOG_ENABLED}，日志已关闭，文件可能不会更新。"
fi

mkdir -p "$LOG_DIR_ABS"
AGENT_LOG="$LOG_DIR_ABS/agent.log"
ERROR_LOG="$LOG_DIR_ABS/error.log"
touch "$AGENT_LOG" "$ERROR_LOG"

MODE="${1:-agent}"
case "$MODE" in
  agent)
    echo "▶  tail -F $AGENT_LOG"
    exec tail -n 100 -F "$AGENT_LOG"
    ;;
  error)
    echo "▶  tail -F $ERROR_LOG"
    exec tail -n 100 -F "$ERROR_LOG"
    ;;
  all)
    echo "▶  tail -F $AGENT_LOG $ERROR_LOG"
    exec tail -n 100 -F "$AGENT_LOG" "$ERROR_LOG"
    ;;
  *)
    echo "用法：$0 [agent|error|all]"
    exit 1
    ;;
esac
