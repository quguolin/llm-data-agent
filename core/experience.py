"""反馈经验库（显式 👍👎 + 隐式信号）

存储格式：append-only JSONL，每行一条反馈记录。
检索时用『置信度门禁 + 同数据集 + 最新优先』三重过滤，只把高质量样例喂给模型做 few-shot。

设计原则：
- 👎 仅记录归档，不进 prompt（否定示例对 LLM 是噪音，反而有强化效应）
- 👍 也要通过置信度阈值，否则弱信号（"嗯"/含糊追问）会污染 ICL 的模式匹配
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = _PROJECT_ROOT / "experience"
EXP_DIR.mkdir(exist_ok=True)
FEEDBACK_FILE = EXP_DIR / "feedback.jsonl"

# 默认注入 few-shot 的最低置信度
MIN_CONFIDENCE_FOR_FEWSHOT = 0.8

# 默认注入的示例条数
DEFAULT_FEWSHOT_LIMIT = 3


def record(
    *,
    dataset_name: str,
    user_input: str,
    final_text: str,
    tool_calls: list[dict] | None,
    feedback: str,  # "up" | "down"
    source: str,    # "explicit" | "implicit_keyword" | "implicit_llm"
    confidence: float,
    session_id: str | None = None,
    turn_index: int | None = None,
) -> None:
    """追加一条反馈到 feedback.jsonl。失败不抛异常，不影响主流程。"""
    if feedback not in ("up", "down"):
        return
    entry = {
        "ts": time.time(),
        "dataset": dataset_name or "",
        "feedback": feedback,
        "source": source,
        "confidence": float(confidence),
        "user_input": (user_input or "")[:500],
        "final_text": (final_text or "")[:1500],
        "tools": [t.get("name") for t in (tool_calls or []) if isinstance(t, dict)],
        "session_id": session_id,
        "turn_index": turn_index,
    }
    try:
        with FEEDBACK_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def load_all() -> list[dict]:
    if not FEEDBACK_FILE.exists():
        return []
    out: list[dict] = []
    try:
        for line in FEEDBACK_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return []
    return out


def stats() -> dict:
    """统计所有反馈，用于侧边栏展示。"""
    items = load_all()
    up = sum(1 for x in items if x.get("feedback") == "up")
    down = sum(1 for x in items if x.get("feedback") == "down")
    explicit = sum(1 for x in items if x.get("source") == "explicit")
    return {"up": up, "down": down, "total": len(items), "explicit": explicit}


def positive_examples(
    dataset_name: str,
    limit: int = DEFAULT_FEWSHOT_LIMIT,
    min_confidence: float = MIN_CONFIDENCE_FOR_FEWSHOT,
) -> list[dict]:
    """返回用于 few-shot 的正向示例；已做置信度门禁 + 同数据集 + 最新优先。"""
    items = load_all()
    hits = [
        x for x in items
        if x.get("feedback") == "up"
        and x.get("dataset") == dataset_name
        and float(x.get("confidence", 0)) >= min_confidence
        and x.get("user_input") and x.get("final_text")
    ]
    hits.sort(key=lambda x: x.get("ts", 0), reverse=True)
    # 同一问题（user_input）去重，只保留最新
    seen: set[str] = set()
    dedup: list[dict] = []
    for h in hits:
        key = h["user_input"].strip()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(h)
        if len(dedup) >= limit:
            break
    return dedup


def format_fewshot_block(examples: list[dict]) -> str:
    """把示例拼成注入 prompt 的文本块；空列表返回空串。"""
    if not examples:
        return ""
    lines = ["【过往获赞的优质回答样例（参考风格/结构，但必须基于当前数据重新分析）】"]
    for i, ex in enumerate(examples, 1):
        lines.append(f"--- 样例 {i} ---")
        lines.append(f"问：{ex['user_input']}")
        tools = ex.get("tools") or []
        if tools:
            lines.append(f"调用工具：{tools}")
        lines.append(f"答：{ex['final_text']}")
    return "\n".join(lines) + "\n"
