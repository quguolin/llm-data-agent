"""数据集加载与 Schema 自动推断。

核心概念：
- Dataset：封装一份 DataFrame + 元信息（文件名、schema 摘要、分类列、数值列）
- ACTIVE：当前活跃数据集（模块级全局），工具函数通过它读取数据

用法：
    from core.dataset import load_file, set_active, ACTIVE
    ds = load_file(Path("data/foo.xlsx"))
    set_active(ds)
    ACTIVE.df  # 当前 DataFrame
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

# ============================================================
# 配置
# ============================================================

MAX_CATEGORICAL_UNIQUE = 30  # 唯一值 ≤ 该阈值视为分类列
MAX_SCHEMA_SAMPLE = 8  # Schema 中每列展示的示例值数量
MAX_TEXT_SAMPLE_CHARS = 80  # 文本/ID 列示例值单条最大字符数（防止把长文本塞进 schema）


# ============================================================
# PII 脱敏（给 LLM 看格式，不外泄真实敏感信息）
# ============================================================

_PII_PATTERNS: list[tuple[re.Pattern, str]] = [
    # 18 位身份证：保留前 6 位地区码 + 中间打码 + 后 4 位
    (re.compile(r"\b(\d{6})\d{8}(\d{3}[\dXx])\b"), r"\1********\2"),
    # 11 位手机号
    (re.compile(r"\b(1\d{2})\d{4}(\d{4})\b"), r"\1****\2"),
    # 邮箱：保留首字母和域名
    (re.compile(r"\b(\w)[\w.+-]*(@[\w.-]+)\b"), r"\1***\2"),
]


def mask_pii(value: Any) -> str:
    """对样例值做 PII 脱敏；非字符串直接 repr 返回。"""
    s = str(value)
    for pat, repl in _PII_PATTERNS:
        s = pat.sub(repl, s)
    if len(s) > MAX_TEXT_SAMPLE_CHARS:
        s = s[:MAX_TEXT_SAMPLE_CHARS] + "…"
    return s


# ============================================================
# Dataset 封装
# ============================================================

@dataclass
class Dataset:
    df: pd.DataFrame
    name: str
    source: str = ""  # 来源描述（文件名/上传/自定义）

    # 自动推断字段
    categorical_cols: list[str] = field(default_factory=list)  # 适合做筛选/分组的列
    numeric_cols: list[str] = field(default_factory=list)      # 数值列
    text_cols: list[str] = field(default_factory=list)         # 长文本列（评论、开放题）
    date_cols: list[str] = field(default_factory=list)         # 日期/时间列（可做趋势）
    id_like_cols: list[str] = field(default_factory=list)      # 高基数短字符串（身份证/手机号/UID/URL 等）
    schema_summary: str = ""

    def __post_init__(self) -> None:
        if not self.categorical_cols and not self.numeric_cols:
            self._infer()
        if not self.schema_summary:
            self.schema_summary = self._build_schema()

    def _infer(self) -> None:
        for col in self.df.columns:
            s = self.df[col]
            # 1) 原生 datetime 直接归入日期列
            if pd.api.types.is_datetime64_any_dtype(s):
                self.date_cols.append(col)
                continue
            # 2) 数值列（排除被误识别为数字的时间戳——通过列名启发式）
            if pd.api.types.is_numeric_dtype(s):
                if self._looks_like_date_name(col):
                    # 列名含"时间/日期/date/time"且是数值 → 尝试解析为时间戳
                    parsed = self._try_parse_dates(s)
                    if parsed is not None:
                        self.df[col] = parsed
                        self.date_cols.append(col)
                        continue
                self.numeric_cols.append(col)
                continue
            # 3) 字符串列：先尝试是否为可解析日期（当列名含时间关键词时）
            if self._looks_like_date_name(col):
                parsed = self._try_parse_dates(s)
                if parsed is not None:
                    self.df[col] = parsed
                    self.date_cols.append(col)
                    continue
            try:
                nunique = int(s.nunique(dropna=True))
            except Exception:
                nunique = 10**9
            # 长文本判断：平均长度 > 30 字符视为文本列
            try:
                avg_len = s.dropna().astype(str).str.len().mean() or 0
            except Exception:
                avg_len = 0
            if nunique <= MAX_CATEGORICAL_UNIQUE:
                self.categorical_cols.append(col)
            elif avg_len > 30:
                self.text_cols.append(col)
            else:
                # 高基数 + 短字符串：身份证/手机号/UID/URL/订单号等标识类
                self.id_like_cols.append(col)

    @staticmethod
    def _looks_like_date_name(col: str) -> bool:
        """通过列名启发式判断是否为日期列。"""
        name = str(col).lower()
        keywords = ("时间", "日期", "date", "time", "_at", "_ts", "created", "updated")
        return any(k in name for k in keywords)

    @staticmethod
    def _try_parse_dates(s: pd.Series) -> pd.Series | None:
        """尝试把列解析为日期；成功率 ≥ 80% 才返回解析后的 Series，否则 None。"""
        try:
            parsed = pd.to_datetime(s, errors="coerce")
        except Exception:
            return None
        non_null = s.notna().sum()
        if non_null == 0:
            return None
        ok_ratio = parsed.notna().sum() / non_null
        return parsed if ok_ratio >= 0.8 else None

    def _top_values(self, col: str, limit: int = MAX_SCHEMA_SAMPLE) -> str:
        if col not in self.df.columns:
            return "<不存在>"
        try:
            vc = self.df[col].value_counts(dropna=False).head(limit)
            return " / ".join(f"{k!r}({v})" for k, v in vc.items())
        except Exception:
            return "<无法统计>"

    def _sample_values(self, col: str, n: int = 2) -> str:
        """取该列 n 个非空样例值（PII 脱敏 + 长度截断），给 LLM 感受数据形态。

        比起 top_values，此函数不依赖频次——适合高基数列（身份证/UID/自由文本）。
        """
        if col not in self.df.columns:
            return "<不存在>"
        try:
            s = self.df[col].dropna()
            if s.empty:
                return "<全空>"
            samples = s.head(n * 3).unique()[:n]  # 去重取前 n 个
            return " | ".join(f"{mask_pii(v)!r}" for v in samples)
        except Exception:
            return "<无法采样>"

    def _build_schema(self) -> str:
        df = self.df
        lines = [
            f"【数据集】{self.name}",
            f"- 来源：{self.source or '未知'}",
            f"- 规模：{len(df):,} 行 × {len(df.columns)} 列",
            "",
            "【分类列（可用于分组/筛选）】",
        ]
        for col in self.categorical_cols:
            lines.append(f"- {col!r}：{self._top_values(col)}")

        if self.numeric_cols:
            lines.append("")
            lines.append("【数值列（可做聚合/统计）】")
            for col in self.numeric_cols:
                s = df[col]
                try:
                    desc = (f"min={s.min()} max={s.max()} mean={s.mean():.2f} "
                            f"median={s.median()} null={s.isna().sum()}")
                except Exception:
                    desc = "<无法统计>"
                lines.append(f"- {col!r}：{desc}")

        if self.date_cols:
            lines.append("")
            lines.append("【日期/时间列（可做趋势/时序分析）】")
            for col in self.date_cols:
                s = df[col]
                try:
                    desc = f"min={s.min()} max={s.max()} null={s.isna().sum()}"
                except Exception:
                    desc = "<无法统计>"
                lines.append(f"- {col!r}：{desc}")

        if self.text_cols:
            lines.append("")
            lines.append("【文本列（可抽样/搜索关键词）】")
            for col in self.text_cols:
                lines.append(f"- {col!r}：样本={self._sample_values(col, n=1)}")

        if self.id_like_cols:
            lines.append("")
            lines.append("【标识/高基数字符串列（请根据样本值自行判断其语义与可用性）】")
            for col in self.id_like_cols:
                lines.append(f"- {col!r}：样本={self._sample_values(col, n=2)}")

        lines.append("")
        lines.append("【全部列名】")
        lines.append("  " + "、".join(repr(c) for c in df.columns))
        return "\n".join(lines)

    def apply_filter(self, flt: dict | None) -> pd.DataFrame:
        """安全的过滤：支持 {col: value} 或 {col: [v1, v2]}。"""
        if not flt:
            return self.df
        out = self.df
        for col, val in flt.items():
            if col not in out.columns:
                raise KeyError(f"列不存在：{col!r}")
            if isinstance(val, list):
                out = out[out[col].astype(str).isin([str(x) for x in val])]
            else:
                out = out[out[col].astype(str) == str(val)]
        return out


# ============================================================
# 加载入口
# ============================================================

def load_file(path: Path, name: str | None = None) -> Dataset:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in (".tsv", ".txt"):
        df = pd.read_csv(path, sep="\t")
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"不支持的文件类型：{suffix}")
    return Dataset(df=df, name=name or path.stem, source=str(path))


def load_bytes(data: bytes, filename: str) -> Dataset:
    """用于 Streamlit file_uploader。"""
    suffix = Path(filename).suffix.lower()
    buf = BytesIO(data)
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(buf)
    elif suffix == ".csv":
        df = pd.read_csv(buf)
    elif suffix in (".tsv", ".txt"):
        df = pd.read_csv(buf, sep="\t")
    elif suffix == ".parquet":
        df = pd.read_parquet(buf)
    else:
        raise ValueError(f"不支持的文件类型：{suffix}")
    return Dataset(df=df, name=Path(filename).stem, source=f"上传：{filename}")


# ============================================================
# 活跃数据集（全局单例）
# ============================================================

ACTIVE: Dataset | None = None


def set_active(dataset: Dataset) -> None:
    global ACTIVE
    ACTIVE = dataset


def require_active() -> Dataset:
    if ACTIVE is None:
        raise RuntimeError("尚未加载任何数据集")
    return ACTIVE
