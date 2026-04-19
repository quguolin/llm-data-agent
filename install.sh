#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/.venv"

echo "📦 安装依赖..."

# 创建虚拟环境（如果不存在）
if [[ ! -d "$VENV" ]]; then
  echo "创建虚拟环境..."
  python3 -m venv "$VENV"
fi

# 安装依赖
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r "$SCRIPT_DIR/requirements.txt"

echo "✅ 安装完成！"
echo ""
echo "使用方法："
echo "  ./run.sh    # 启动 CLI 交互"
