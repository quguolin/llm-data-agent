"""隐式反馈识别：从用户下一条消息推断上一轮回答是否令人满意。

分类结果：("up" | "down" | None, confidence, source)
- source: "implicit_keyword"（规则命中）| None（无命中）
- confidence: 关键词命中强度映射；未来接入 LLM 兜底时可追加 implicit_llm 分支
"""

from __future__ import annotations

import re

# 关键词集（按"表达强度"分组）
_STRONG_NEGATIVE = [
    "不对", "错了", "不是这个", "不是我要", "不是我想",
    "重新", "重来", "换个角度", "换一个", "换种方式",
    "这不是", "有问题", "不准确", "太简单了", "太浅",
]
_WEAK_NEGATIVE = [
    "再试", "能不能不", "别用", "不要用", "不要表", "不要图",
]
_STRONG_POSITIVE = [
    "好的", "好的，", "不错", "很好", "挺好",
    "继续", "接着", "然后呢", "下一步", "再看",
]
_WEAK_POSITIVE = [
    "那", "嗯", "ok", "可以",
]


def _contains_any(text: str, phrases: list[str]) -> bool:
    for p in phrases:
        if p in text:
            return True
    return False


def detect(prev_assistant_text: str | None, new_user_text: str) -> tuple[str | None, float, str | None]:
    """根据用户下一句判断对上一个回答的隐式反馈。

    返回 (label, confidence, source)：
      - label: "up" / "down" / None
      - confidence: 0.5 ~ 0.95
      - source: "implicit_keyword" 或 None
    """
    if not new_user_text or not prev_assistant_text:
        return None, 0.0, None

    text = new_user_text.strip()
    if len(text) == 0:
        return None, 0.0, None

    # 纯问号/感叹号等无意义回复忽略
    if re.fullmatch(r"[\s?？!！.。,，…]+", text):
        return None, 0.0, None

    # 1) 强负向：最高优先级
    if _contains_any(text, _STRONG_NEGATIVE):
        return "down", 0.9, "implicit_keyword"

    # 2) 弱负向
    if _contains_any(text, _WEAK_NEGATIVE):
        return "down", 0.6, "implicit_keyword"

    # 3) 强正向
    if _contains_any(text, _STRONG_POSITIVE):
        # 强正向通常紧跟追问，置信度定 0.8（略低于显式 1.0）
        return "up", 0.8, "implicit_keyword"

    # 4) 弱正向（短应答，容易误判为满意）—— 置信度 < 0.8，
    #    会被 experience.py 的 min_confidence 门禁过滤掉，不进 prompt
    if len(text) <= 6 and _contains_any(text, _WEAK_POSITIVE):
        return "up", 0.5, "implicit_keyword"

    # 中性：完全换话题 / 新的独立问题，不作判断
    return None, 0.0, None
