#!/usr/bin/env bash
# 一键运行 tests/ 下的工具层回归测试。
# 不依赖 LLM / 网络，纯本地逻辑验证。
set -euo pipefail

# 定位到脚本所在目录（即项目根），无论从哪里调用都生效
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PY="${PY:-.venv/bin/python}"

if [[ ! -x "$PY" ]]; then
    echo "❌ 未找到 Python 解释器：$PY"
    echo "   请先创建 venv：python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
    echo "   或通过环境变量指定：PY=/path/to/python bash run_tests.sh"
    exit 2
fi

# 允许按参数筛选单个测试文件，默认跑 tests/ 下全部 test_*.py
TARGETS=("$@")
if [[ ${#TARGETS[@]} -eq 0 ]]; then
    # bash 3 兼容写法（macOS 自带 bash 是 3.2）
    TARGETS=()
    while IFS= read -r f; do TARGETS+=("$f"); done < <(find tests -maxdepth 1 -type f -name 'test_*.py' | sort)
fi

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    echo "⚠️  tests/ 目录下未发现 test_*.py"
    exit 0
fi

echo "▶ 用 $PY 执行 ${#TARGETS[@]} 个测试文件"
echo

FAIL=0
for t in "${TARGETS[@]}"; do
    echo "=== $t ==="
    if ! "$PY" "$t"; then
        FAIL=$((FAIL + 1))
    fi
    echo
done

if [[ $FAIL -gt 0 ]]; then
    echo "❌ $FAIL 个测试文件失败"
    exit 1
fi

echo "✅ 全部通过"
