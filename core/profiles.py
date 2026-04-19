"""数据集画像（Profile）机制

用途：为特定领域的数据（如某类问卷、某类日志）提供额外的 system prompt
提示词、术语解释或工具偏好。仅当 `match()` 命中时才会注入，避免污染通用场景。

扩展方式：仿照下面的 `_survey_match` / `_survey_hint` 写一对函数，
并追加一个 `Profile` 实例到 `PROFILES` 即可。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from core.dataset import Dataset


@dataclass
class Profile:
    name: str
    match: Callable[[Dataset], bool]
    hint: Callable[[Dataset], str]


# ---------- 示例 Profile：满意度问卷 ----------
# 本项目自带一个"满意度问卷"示例画像，演示业务 prompt 与通用能力的解耦。
# 触发条件：数据集名称 / 来源路径 / 列名 / 分类列取值中含关键词「满意度」。
# 若你有自己的业务数据，可自行新增 Profile 或移除本示例。

_SURVEY_KEYWORDS = ("满意度", "satisfaction", "survey", "问卷")


def _survey_match(d: Dataset) -> bool:
    hay = f"{d.name or ''} {d.source or ''}".lower()
    if any(kw.lower() in hay for kw in _SURVEY_KEYWORDS):
        return True
    try:
        cols = " ".join(str(c) for c in d.df.columns).lower()
        if any(kw.lower() in cols for kw in _SURVEY_KEYWORDS):
            return True
    except Exception:
        pass
    return False


def _survey_hint(_: Dataset) -> str:
    return (
        "【业务场景：满意度问卷】\n"
        "- 本数据集为满意度问卷答卷，一行代表一位受访者；回答中统一称「答卷 / 受访者」而非「记录」。\n"
        "- 满意度评分列通常取值为『非常不满意 / 不满意 / 一般 / 满意 / 非常满意』，"
        "统计分布优先用 value_counts；计算正负向时可将前两档合并为『不满意』、后两档合并为『满意』。\n"
        "- 若存在『是否跳失』『是否有效』『标记』等数据质量列，默认只分析有效答卷，除非用户明确要求全量。\n"
        "- 多选题（值中含 ┋ 或 , 等分隔符）value_counts 会自动拆分，"
        "统计口径是『选中该项的人数 / 有效答卷数』。"
    )


PROFILES: list[Profile] = [
    Profile(name="satisfaction_survey", match=_survey_match, hint=_survey_hint),
]


def active_profile_hints(dataset: Dataset | None) -> str:
    """返回所有命中 profile 的提示文本拼接；无命中返回空串。"""
    if dataset is None:
        return ""
    parts: list[str] = []
    for p in PROFILES:
        try:
            if p.match(dataset):
                parts.append(p.hint(dataset))
        except Exception:
            continue
    return "\n\n".join(parts)
