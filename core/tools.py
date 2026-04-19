"""通用数据分析工具集（任意 DataFrame 适用）。

所有工具都从 core.dataset.ACTIVE 读取当前数据集，返回统一 JSON 结构，
使 Streamlit 前端可以自动渲染成表格/柱状图。
"""

from __future__ import annotations

import json
import logging
import traceback
from typing import Any

import pandas as pd
from agents import function_tool

from core import dataset as ds

log = logging.getLogger("survey_agent")

MAX_RESULT_CHARS = 20000  # 单次工具返回 JSON 上限；约等于 50~80 条含长文本的完整记录
MULTI_SELECT_SEP = "┋"  # 多选分隔符（问卷常见），可按需扩展
SMALL_SAMPLE_THRESHOLD = 30  # 单分组样本量 < 该阈值会触发 warnings，提示结论不稳定

# 类型化响应枚举（借鉴 PandasAI ResponseParser）
# overview     - describe 概览
# distribution - value_counts 分布(items)
# table        - 二维表(group_aggregate/cross_tab/execute_pandas_code)
# samples      - 文本样本列表
# chart        - 显式图表(plot 工具)
# scalar       - 单一数值
# text         - 纯文本
# error        - 结构化错误
RESP_OVERVIEW = "overview"
RESP_DISTRIBUTION = "distribution"
RESP_TABLE = "table"
RESP_SAMPLES = "samples"
RESP_CHART = "chart"
RESP_SCALAR = "scalar"
RESP_TEXT = "text"
RESP_SIGNIFICANCE = "significance"  # 显著性检验专用，含 statistic/p_value/interpretation
RESP_ERROR = "error"


def safe_return(result: Any, response_type: str | None = None) -> dict[str, Any]:
    """统一结果序列化 + 截断保护，并注入 response_type 用于前端分发渲染。

    超限时优先按"行"截断（保留 table/items/samples 结构让前端仍可渲染），
    只有在找不到可截断的列表字段时才退化为字符串截断。
    """
    if isinstance(result, pd.DataFrame):
        result = {
            "shape": list(result.shape),
            "preview": result.head(20).to_dict(orient="records"),
        }
    elif isinstance(result, pd.Series):
        result = result.to_dict()
    if response_type and isinstance(result, dict):
        result = {"response_type": response_type, **result}
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) <= MAX_RESULT_CHARS:
        return json.loads(text)

    # 超限：尝试按行截断 result 内的主要列表字段，保留结构
    if isinstance(result, dict):
        truncated = _truncate_list_field(result)
        if truncated is not None:
            return truncated

    # 兜底：字符串截断（丢失结构，前端无法作为表格渲染）
    return {
        "response_type": response_type or "text",
        "truncated": True,
        "hint": f"结果过大已截断（原 {len(text)} 字符，上限 {MAX_RESULT_CHARS}）",
        "data": text[:MAX_RESULT_CHARS],
    }


# 按优先级尝试的列表字段名：哪一个是 list[dict] 就截它
_LIST_FIELD_CANDIDATES = ("result", "table", "items", "samples", "data", "preview")


def _truncate_list_field(payload: dict[str, Any]) -> dict[str, Any] | None:
    """若 payload 含 list[dict]/list 字段，按行截断到预算内，保留其余字段完整。

    返回截断后的 payload（已带 `truncated` 与 `original_rows` 标记），找不到可截断字段则返回 None。
    """
    for key in _LIST_FIELD_CANDIDATES:
        lst = payload.get(key)
        if not (isinstance(lst, list) and lst):
            continue

        # 估算每行字节数，预留 20% 给其他字段与 JSON 结构
        base_text = json.dumps({k: v for k, v in payload.items() if k != key},
                               ensure_ascii=False, default=str)
        budget = int(MAX_RESULT_CHARS * 0.95) - len(base_text)
        if budget <= 0:
            continue
        avg_row = max(1, len(json.dumps(lst[:5], ensure_ascii=False, default=str)) // min(5, len(lst)))
        keep = max(1, min(len(lst), budget // avg_row))

        # 二次校准：若仍超限，按线性缩减
        while keep > 1:
            trial = {**payload, key: lst[:keep],
                     "truncated": True,
                     "original_rows": len(lst),
                     "hint": f"行数过多，已从 {len(lst)} 行截断到前 {keep} 行（前端已展示截断后的完整结构）。"}
            text = json.dumps(trial, ensure_ascii=False, default=str)
            if len(text) <= MAX_RESULT_CHARS:
                return json.loads(text)
            keep = keep * 9 // 10  # 每次减 10%
    return None


def error_return(exc: Exception, *, code: str | None = None, hint: str | None = None) -> dict[str, Any]:
    """结构化错误返回（借鉴 PandasAI self-healing）。

    关键字段用于引导 Agent 读懂错误后修正再调用，而不是放弃。
    """
    tb = traceback.format_exc()
    tb_tail = "\n".join(tb.strip().splitlines()[-6:])  # 只给最后 6 行，省 token
    payload: dict[str, Any] = {
        "response_type": RESP_ERROR,
        "error": str(exc),
        "error_type": type(exc).__name__,
        "traceback_tail": tb_tail,
    }
    if code is not None:
        payload["code_preview"] = code[:500]
    payload["hint"] = hint or (
        "请阅读 traceback_tail 定位原因，修正后重新调用本工具最多 2 次；常见原因："
        "列名不存在 / 类型不匹配 / result 未赋值 / 使用了禁用的 import。"
    )
    return payload


def _small_sample_warnings(group_sizes: dict[str, int], *, context: str = "") -> list[str]:
    """生成"某分组样本量不足"的提示，用于写入 warnings 字段。

    group_sizes: {分组名: 样本量}
    返回最多 5 条字符串；无问题返回空列表。
    """
    bad = [(k, v) for k, v in group_sizes.items() if 0 < v < SMALL_SAMPLE_THRESHOLD]
    if not bad:
        return []
    bad.sort(key=lambda x: x[1])
    msgs = [
        f"分组 {k!r} 样本量仅 {v}，低于推荐阈值 {SMALL_SAMPLE_THRESHOLD}，结论可能不稳定"
        for k, v in bad[:5]
    ]
    if len(bad) > 5:
        msgs.append(f"…另有 {len(bad) - 5} 个小样本分组")
    prefix = f"[{context}] " if context else ""
    return [prefix + m for m in msgs]


# ============================================================
# 1. describe —— 数据概览 / 统计量
# ============================================================

@function_tool(strict_mode=False)
def describe(columns: list[str] | None = None) -> dict:
    """数据概览：给出指定列的统计量（数值列算 describe，分类列算 value_counts TOP5）。
    不传 columns 则给全部列的简要概况。

    Args:
        columns: 要查看的列名列表；为空则覆盖全部。
    """
    log.info("tool=describe columns=%s", columns)
    try:
        df = ds.require_active().df
        cols = columns or list(df.columns)
        out: dict[str, Any] = {"row_count": len(df), "columns": {}}
        for c in cols:
            if c not in df.columns:
                out["columns"][c] = {"error": "列不存在"}
                continue
            s = df[c]
            if pd.api.types.is_numeric_dtype(s):
                out["columns"][c] = {
                    "dtype": "numeric",
                    "count": int(s.count()),
                    "mean": float(s.mean()) if s.notna().any() else None,
                    "median": float(s.median()) if s.notna().any() else None,
                    "min": float(s.min()) if s.notna().any() else None,
                    "max": float(s.max()) if s.notna().any() else None,
                    "null": int(s.isna().sum()),
                }
            else:
                vc = s.value_counts(dropna=False).head(5)
                out["columns"][c] = {
                    "dtype": "categorical",
                    "unique": int(s.nunique(dropna=True)),
                    "top5": {str(k): int(v) for k, v in vc.items()},
                    "null": int(s.isna().sum()),
                }
        return safe_return(out, response_type=RESP_OVERVIEW)
    except Exception as e:
        log.exception("describe 失败")
        return error_return(e)


# ============================================================
# 2. value_counts —— 分布统计（支持多选拆分）
# ============================================================

@function_tool(strict_mode=False)
def value_counts(
    column: str,
    top_n: int | None = None,
    filter: dict | None = None,
    split_multi: bool = True,
) -> dict:
    """统计某列的取值分布。若值中包含 ┋ 分隔符会自动按多选拆分后再计数。

    Args:
        column: 列名。
        top_n: 只返回前 N 项，默认 20。
        filter: 过滤条件，如 {<列名>: <值>} 或 {<列名>: [<值1>, <值2>]}。
        split_multi: 是否自动拆分多选（按 ┋ 分隔），默认开启；对普通单值列无影响。
    """
    log.info("tool=value_counts col=%s top_n=%s filter=%s", column, top_n, filter)
    try:
        dataset = ds.require_active()
        sub = dataset.apply_filter(filter)
        if column not in sub.columns:
            return error_return(KeyError(f"列不存在：{column!r}"),
                                hint="请按 Schema 中的精确列名传参。")
        top_n = top_n or 20
        series = sub[column].dropna().astype(str)
        series = series[series.str.strip() != ""]
        # bool(...)：把 numpy.bool_ 转成 Python bool，避免 json.dumps(..., default=str) 变成字符串 "True"
        is_multi = bool(split_multi and series.str.contains(MULTI_SELECT_SEP, na=False).any())
        total = int(series.shape[0])
        if is_multi:
            exploded = series.str.split(MULTI_SELECT_SEP).explode().str.strip()
            exploded = exploded[exploded != ""]
            vc = exploded.value_counts().head(top_n)
        else:
            vc = series.value_counts().head(top_n)
        items = [
            {"option": str(k), "count": int(v),
             "pct%": round(v / total * 100, 1) if total else 0}
            for k, v in vc.items()
        ]
        warnings = _small_sample_warnings(
            {it["option"]: it["count"] for it in items},
            context=f"列 {column!r} 的取值分布",
        )
        return safe_return({
            "column": column,
            "filter": filter,
            "total_non_null": total,
            "multi_select": is_multi,
            "items": items,
            **({"warnings": warnings} if warnings else {}),
        }, response_type=RESP_DISTRIBUTION)
    except Exception as e:
        log.exception("value_counts 失败")
        return error_return(e)


# ============================================================
# 3. group_aggregate —— 分组聚合
# ============================================================

@function_tool(strict_mode=False)
def group_aggregate(
    group_by: str,
    value_col: str | None = None,
    agg: str = "count",
    filter: dict | None = None,
) -> dict:
    """按 group_by 分组聚合。agg 可选：count/sum/mean/median/min/max/nunique。
    若 agg=count 可不传 value_col（统计行数）。

    Args:
        group_by: 分组列。
        value_col: 要聚合的值列，agg!=count 时必填。
        agg: 聚合方式 count/sum/mean/median/min/max/nunique。
        filter: 过滤条件。
    """
    log.info("tool=group_aggregate by=%s val=%s agg=%s filter=%s",
             group_by, value_col, agg, filter)
    try:
        dataset = ds.require_active()
        sub = dataset.apply_filter(filter)
        if group_by not in sub.columns:
            return error_return(KeyError(f"列不存在：{group_by!r}"),
                                hint="请按 Schema 中的精确列名传参。")

        allowed = {"count", "sum", "mean", "median", "min", "max", "nunique"}
        if agg not in allowed:
            return error_return(ValueError(f"不支持的 agg: {agg!r}，可选 {sorted(allowed)}"))

        if agg == "count":
            series = sub.groupby(group_by).size().rename("count")
            size_series = series  # count 本身就是样本量
        else:
            if not value_col:
                return error_return(ValueError(f"agg={agg} 需要 value_col"))
            if value_col not in sub.columns:
                return error_return(KeyError(f"列不存在：{value_col!r}"),
                                    hint="请按 Schema 中的精确列名传参。")
            grp = sub.groupby(group_by)
            series = grp[value_col].agg(agg)
            size_series = grp.size()  # 每个分组的样本量（非 count 聚合时单独统计）
        series = series.sort_values(ascending=False)
        table = [
            {
                group_by: str(k),
                agg: (float(v) if isinstance(v, (int, float)) and agg != "count" else int(v)),
                "n": int(size_series.get(k, 0)),
            }
            for k, v in series.items()
        ]
        warnings = _small_sample_warnings(
            {row[group_by]: row["n"] for row in table},
            context=f"按 {group_by!r} 分组",
        )
        return safe_return({
            "group_by": group_by,
            "value_col": value_col,
            "agg": agg,
            "filter": filter,
            "table": table,
            **({"warnings": warnings} if warnings else {}),
        }, response_type=RESP_TABLE)
    except Exception as e:
        log.exception("group_aggregate 失败")
        return error_return(e)


# ============================================================
# 4. cross_tab —— 交叉表
# ============================================================

@function_tool(strict_mode=False)
def cross_tab(
    row_dim: str,
    col_dim: str,
    filter: dict | None = None,
    normalize: str | None = None,
) -> dict:
    """两维度交叉统计：row_dim × col_dim。

    Args:
        row_dim: 行维度。
        col_dim: 列维度。
        filter: 过滤条件。
        normalize: 'index'(按行百分比) / 'columns'(按列百分比) / 不传则返回计数。
    """
    log.info("tool=cross_tab row=%s col=%s filter=%s norm=%s",
             row_dim, col_dim, filter, normalize)
    try:
        dataset = ds.require_active()
        sub = dataset.apply_filter(filter)
        for c in (row_dim, col_dim):
            if c not in sub.columns:
                return error_return(KeyError(f"列不存在：{c!r}"),
                                    hint="请按 Schema 中的精确列名传参。")
        if normalize in ("index", "columns"):
            ct = (pd.crosstab(sub[row_dim], sub[col_dim], normalize=normalize) * 100).round(1)
        else:
            ct = pd.crosstab(sub[row_dim], sub[col_dim])
        return safe_return({
            "row_dim": row_dim,
            "col_dim": col_dim,
            "normalize": normalize,
            "total_rows": int(len(sub)),
            "table": ct.reset_index().to_dict(orient="records"),
        }, response_type=RESP_TABLE)
    except Exception as e:
        log.exception("cross_tab 失败")
        return error_return(e)


# ============================================================
# 5. sample_text —— 抽取文本样本
# ============================================================

SAMPLE_TEXT_MAX_N = 100  # 上限提至 100，支撑 LLM 做主题归纳（原为 20）


@function_tool(strict_mode=False)
def sample_text(
    column: str,
    filter: dict | None = None,
    n: int | None = None,
    keyword: str | None = None,
    min_length: int = 5,
    dedup: bool = True,
    sort_by_length: bool = True,
) -> dict:
    """从长文本列中抽取样本（评论/备注/自由填写）。默认 10 条，上限 100 条。

    用户问"用户主要反馈/常见原因/主要不满"等需要归纳主题的问题时，建议 n=50~80，
    LLM 拿到样本后会自动归并同义表达、估算比例、挑代表语录。

    Args:
        column: 文本列名。
        filter: 过滤条件。
        n: 返回条数，上限 100。
        keyword: 仅返回包含该关键词的条目。
        min_length: 过滤无信息量短评（如"还行"），默认 5 字。
        dedup: 按前 15 字做粗去重，避免重复占位，默认开启。
        sort_by_length: 长评优先（信息量更大），默认开启。
    """
    log.info("tool=sample_text col=%s filter=%s n=%s kw=%s min_len=%s",
             column, filter, n, keyword, min_length)
    try:
        dataset = ds.require_active()
        sub = dataset.apply_filter(filter)
        if column not in sub.columns:
            return error_return(KeyError(f"列不存在：{column!r}"),
                                hint="请按 Schema 中的精确列名传参。")
        n = min(n or 10, SAMPLE_TEXT_MAX_N)
        series = sub[column].dropna().astype(str).str.strip()
        series = series[series != ""]
        total_raw = int(len(series))

        # min_length 过滤无信息量短评
        if min_length and min_length > 0:
            series = series[series.str.len() >= min_length]

        # 关键词过滤
        if keyword:
            series = series[series.str.contains(keyword, case=False, na=False)]

        # 粗去重：用前 15 字作为指纹
        if dedup and not series.empty:
            fingerprint = series.str[:15]
            series = series[~fingerprint.duplicated(keep="first")]

        matched = int(len(series))

        # 长评优先排序
        if sort_by_length and not series.empty:
            series = series.sort_values(key=lambda s: s.str.len(), ascending=False)

        samples = series.head(n).tolist()
        return safe_return({
            "column": column,
            "filter": filter,
            "keyword": keyword,
            "total_non_empty": total_raw,      # 原始非空条数
            "matched": matched,                # 过滤+去重后剩余
            "returned": len(samples),
            "samples": samples,
        }, response_type=RESP_SAMPLES)
    except Exception as e:
        log.exception("sample_text 失败")
        return error_return(e)


# ============================================================
# 6. execute_pandas_code —— 兜底
# ============================================================

@function_tool(strict_mode=False)
def execute_pandas_code(code: str) -> dict:
    """兜底：当上述工具不够用时执行 pandas 代码。环境已提供 df（当前数据集）和 pd。

    重要契约：
    - 结果赋值给 result 变量。
    - result 应该是 **DataFrame / Series / list[dict] / dict / 标量**，前端会自动渲染为表格+图表。
    - 禁止把 result 设为 `str(df)` / `df.to_string()` 等字符串形式，否则前端无法识别。
    - 禁止文件/网络 IO、import、eval/exec。

    执行失败时返回结构化错误(response_type=error)，请读懂 traceback_tail 后修正代码重试
    （最多 2 次）；连续失败请改用其他工具或告知用户数据不支持。

    Args:
        code: Python 代码。
    """
    log.info("tool=execute_pandas_code code=%s", (code or "")[:500])
    try:
        banned = ["import os", "open(", "subprocess", "__import__", "eval(", "exec("]
        for b in banned:
            if b in code:
                return {
                    "response_type": RESP_ERROR,
                    "error": f"代码包含禁用片段：{b}",
                    "error_type": "SecurityError",
                    "hint": "移除禁用片段后重试；本工具禁止 import / 文件 IO / eval 等执行。",
                    "code_preview": (code or "")[:500],
                }
        # 关键：globals 与 locals 必须是同一个 dict，否则 exec 中定义的函数
        # （如 def / lambda / 生成器表达式）读不到外层变量，报 NameError。
        ns: dict[str, Any] = {
            "__builtins__": __builtins__,
            "df": ds.require_active().df,
            "pd": pd,
            "result": None,
        }
        exec(code, ns)  # noqa: S102
        result = ns.get("result")

        # 记录空结果检测（让 Agent 意识到结果异常而非静默交卷）
        empty_warning: str | None = None
        if isinstance(result, pd.DataFrame) and result.empty:
            empty_warning = (
                "执行成功但结果为空 DataFrame。可能原因："
                "① 过滤条件匹配 0 行；② 日期/数值列解析全部失败（NaT/NaN）导致 groupby 后为空；"
                "③ 代码逻辑未覆盖到有效数据。请先用 describe 或直接访问 df.head() 检查数据形态后再重写代码。"
            )
        elif isinstance(result, pd.Series) and len(result) == 0:
            empty_warning = "执行成功但结果 Series 为空；请检查 groupby 键或过滤条件。"

        # 推断 response_type：DataFrame/Series/list[dict] → table；标量 → scalar；其他 → text
        resp_type = RESP_TABLE
        if isinstance(result, pd.DataFrame):
            result = result.reset_index().to_dict(orient="records") \
                if result.index.name or not result.index.equals(pd.RangeIndex(len(result))) \
                else result.to_dict(orient="records")
        elif isinstance(result, pd.Series):
            result = [{"key": str(k), "value": (float(v) if isinstance(v, (int, float)) else v)}
                      for k, v in result.items()]
        elif isinstance(result, (int, float, str, bool)) or result is None:
            resp_type = RESP_SCALAR
        elif isinstance(result, list) and (not result or not isinstance(result[0], dict)):
            resp_type = RESP_TEXT

        # 兜底空列表检测
        if empty_warning is None and isinstance(result, list) and len(result) == 0:
            empty_warning = (
                "执行成功但 result 是空列表。请用 describe 或访问 df[列].head() 检查数据形态后重写代码；"
                "常见原因：日期/数值列 dtype 与 groupby 假设不符、过滤条件过严、列名拼写错误。"
            )

        payload: dict = {"result": result}
        if empty_warning:
            payload["warnings"] = [empty_warning]
        return safe_return(payload, response_type=resp_type)
    except Exception as e:
        log.exception("execute_pandas_code 失败")
        return error_return(e, code=code)


# ============================================================
# 7. plot —— 显式图表工具（借鉴 PandasAI 的 plot_* 系列）
# ============================================================

_ALLOWED_KINDS = {"bar", "pie", "line", "hist"}
_ALLOWED_AGGS = {"count", "sum", "mean", "median", "min", "max", "nunique"}


@function_tool(strict_mode=False)
def plot(
    kind: str,
    x: str,
    y: str | None = None,
    color: str | None = None,
    agg: str = "count",
    filter: dict | None = None,
    top_n: int | None = None,
    title: str | None = None,
) -> dict:
    """显式生成图表。当用户明确要求某种图型（饼图/折线图/直方图等）时调用；
    一般柱状图场景可直接用 value_counts / group_aggregate（前端会自动配柱图）。

    Args:
        kind: 图型，bar=柱状 / pie=饼图 / line=折线 / hist=直方图。
        x: X 轴列名（hist 时即直方图的数值列）。
        y: Y 轴列名；agg=count 时可不传。
        color: 分组/系列列名（可选），bar/line 有效。
        agg: 聚合方式 count/sum/mean/median/min/max/nunique，默认 count。
        filter: 过滤条件。
        top_n: 只保留前 N 项（按 y 值降序）；pie 默认 8，bar 默认 20。
        title: 图表标题。
    """
    log.info("tool=plot kind=%s x=%s y=%s color=%s agg=%s", kind, x, y, color, agg)
    try:
        if kind not in _ALLOWED_KINDS:
            return error_return(
                ValueError(f"不支持的 kind={kind!r}，可选 {sorted(_ALLOWED_KINDS)}"),
                hint="请从 bar/pie/line/hist 中选择图型。",
            )
        if agg not in _ALLOWED_AGGS:
            return error_return(
                ValueError(f"不支持的 agg={agg!r}，可选 {sorted(_ALLOWED_AGGS)}"),
            )

        dataset = ds.require_active()
        sub = dataset.apply_filter(filter)
        for c in [x] + ([y] if y else []) + ([color] if color else []):
            if c and c not in sub.columns:
                return error_return(
                    KeyError(f"列不存在：{c!r}"),
                    hint="请按 Schema 中的精确列名传参。",
                )

        # hist 直方图特殊处理：直接返回数值列原始样本（取前点数限制 token）
        if kind == "hist":
            if not pd.api.types.is_numeric_dtype(sub[x]):
                return error_return(
                    TypeError(f"hist 需要 x 为数值列，但 {x!r} 不是。"),
                    hint="改用 bar + value_counts 适用于分类列。",
                )
            values = sub[x].dropna().astype(float).tolist()
            cap = 2000  # 超过的简单均匀采样
            if len(values) > cap:
                step = len(values) // cap
                values = values[::step][:cap]
            return safe_return({
                "kind": "hist",
                "title": title or f"{x} 的分布",
                "x": x,
                "values": values,
                "filter": filter,
            }, response_type=RESP_CHART)

        # bar/pie/line：先做聚合，结果写入 data=[{x, y, [color]}, ...]
        default_top = 8 if kind == "pie" else 20
        top_n = top_n or default_top

        group_cols = [x] + ([color] if color else [])
        if agg == "count":
            grouped = sub.groupby(group_cols).size().rename("value").reset_index()
            y_name = y or "count"
        else:
            if not y:
                return error_return(
                    ValueError(f"agg={agg} 需要传 y（被聚合的数值列）"),
                )
            grouped = sub.groupby(group_cols)[y].agg(agg).rename("value").reset_index()
            y_name = f"{agg}({y})"

        # 排序 + top_n（在 color 存在时，按 x 维度的总和排序取 top）
        if color:
            totals = grouped.groupby(x)["value"].sum().sort_values(ascending=False)
            keep = set(totals.head(top_n).index)
            grouped = grouped[grouped[x].isin(keep)]
        else:
            grouped = grouped.sort_values("value", ascending=False).head(top_n)

        data = [
            {
                "x": str(row[x]),
                "y": float(row["value"]) if pd.notna(row["value"]) else None,
                **({"color": str(row[color])} if color else {}),
            }
            for _, row in grouped.iterrows()
        ]
        return safe_return({
            "kind": kind,
            "title": title or f"{x} 的 {y_name}",
            "x": x,
            "y": y_name,
            "color": color,
            "data": data,
            "filter": filter,
        }, response_type=RESP_CHART)
    except Exception as e:
        log.exception("plot 失败")
        return error_return(e)


# ============================================================
# 8. time_series —— 时间维度趋势分析（问卷周报/月报场景）
# ============================================================

_ALLOWED_FREQ = {"D", "W", "M", "Q", "Y", "H"}
# pandas 2.2+ 废弃了 M/Q/Y/H 单字母频率，需要映射为 ME/QE/YE/h
_FREQ_ALIAS = {"M": "ME", "Q": "QE", "Y": "YE", "H": "h"}


@function_tool(strict_mode=False)
def time_series(
    date_col: str,
    metric_col: str | None = None,
    agg: str = "count",
    freq: str = "D",
    filter: dict | None = None,
    group_by: str | None = None,
    top_n_groups: int | None = None,
) -> dict:
    """按时间维度聚合（趋势分析）。适用于"按周/月看满意度"、"最近一周访问量趋势"等。

    Args:
        date_col: 日期列名（需为日期型，或能被解析为日期）。
        metric_col: 指标列；agg=count 时可不传。
        agg: 聚合方式 count/sum/mean/median/min/max/nunique，默认 count。
        freq: 重采样频率 D(天)/W(周)/M(月)/Q(季)/Y(年)/H(小时)，默认 D。
        filter: 过滤条件。
        group_by: 可选分组维度，将输出多系列折线（如按性别看满意度趋势）。
        top_n_groups: group_by 存在时保留样本量前 N 的分组，默认 5。
    """
    log.info("tool=time_series date=%s metric=%s agg=%s freq=%s grp=%s",
             date_col, metric_col, agg, freq, group_by)
    try:
        if freq not in _ALLOWED_FREQ:
            return error_return(ValueError(f"不支持的 freq={freq!r}，可选 {sorted(_ALLOWED_FREQ)}"))
        if agg not in _ALLOWED_AGGS:
            return error_return(ValueError(f"不支持的 agg={agg!r}，可选 {sorted(_ALLOWED_AGGS)}"))
        pd_freq = _FREQ_ALIAS.get(freq, freq)  # 映射到 pandas 2.2+ 的真实 offset

        dataset = ds.require_active()
        sub = dataset.apply_filter(filter).copy()
        if date_col not in sub.columns:
            return error_return(KeyError(f"列不存在：{date_col!r}"),
                                hint="请按 Schema 中的精确列名传参。")
        # 尝试把 date_col 转为 datetime（防止用户传了还没解析的字符串列）
        if not pd.api.types.is_datetime64_any_dtype(sub[date_col]):
            sub[date_col] = pd.to_datetime(sub[date_col], errors="coerce")
        sub = sub.dropna(subset=[date_col])
        if sub.empty:
            return error_return(ValueError(f"{date_col!r} 解析后无有效日期数据"),
                                hint="检查原始数据列是否为可解析的日期/时间字符串。")

        for c in [metric_col, group_by]:
            if c and c not in sub.columns:
                return error_return(KeyError(f"列不存在：{c!r}"))

        if agg != "count" and not metric_col:
            return error_return(ValueError(f"agg={agg} 需要 metric_col"))

        sub = sub.set_index(date_col).sort_index()

        # 重采样聚合
        if group_by:
            # 多系列：先筛前 N 个主要分组
            top_n_groups = top_n_groups or 5
            keep = sub[group_by].value_counts().head(top_n_groups).index.tolist()
            sub = sub[sub[group_by].isin(keep)]
            if agg == "count":
                resampled = sub.groupby(group_by).resample(pd_freq).size().rename("value")
            else:
                resampled = sub.groupby(group_by)[metric_col].resample(pd_freq).agg(agg).rename("value")
            resampled = resampled.reset_index()
            data = [
                {
                    "x": row[date_col].strftime("%Y-%m-%d %H:%M:%S" if freq == "H" else "%Y-%m-%d"),
                    "y": float(row["value"]) if pd.notna(row["value"]) else None,
                    "color": str(row[group_by]),
                }
                for _, row in resampled.iterrows()
            ]
            y_name = f"{agg}({metric_col})" if agg != "count" else "count"
            return safe_return({
                "kind": "line",
                "title": f"{y_name} 按 {freq} 趋势（分 {group_by}）",
                "x": date_col,
                "y": y_name,
                "color": group_by,
                "freq": freq,
                "data": data,
            }, response_type=RESP_CHART)

        # 单系列
        if agg == "count":
            resampled = sub.resample(pd_freq).size().rename("value")
        else:
            resampled = sub[metric_col].resample(pd_freq).agg(agg).rename("value")
        resampled = resampled.reset_index()
        data = [
            {
                "x": row[date_col].strftime("%Y-%m-%d %H:%M:%S" if freq == "H" else "%Y-%m-%d"),
                "y": float(row["value"]) if pd.notna(row["value"]) else None,
            }
            for _, row in resampled.iterrows()
        ]
        y_name = f"{agg}({metric_col})" if agg != "count" else "count"
        return safe_return({
            "kind": "line",
            "title": f"{y_name} 按 {freq} 趋势",
            "x": date_col,
            "y": y_name,
            "color": None,
            "freq": freq,
            "data": data,
        }, response_type=RESP_CHART)
    except Exception as e:
        log.exception("time_series 失败")
        return error_return(e)


# ============================================================
# 9. significance_test —— 组间差异显著性检验
# ============================================================

@function_tool(strict_mode=False)
def significance_test(
    group_col: str,
    metric_col: str,
    test: str = "auto",
    filter: dict | None = None,
    alpha: float = 0.05,
) -> dict:
    """组间差异显著性检验，回答"男女/A组B组 的 X 是否真的有差异"这类问题。

    自动策略：metric_col 是数值 → 两组用 t 检验、多组用单因素方差分析(ANOVA)；
    metric_col 是分类 → 卡方独立性检验。

    Args:
        group_col: 分组列（如"性别"、"实验组"）。
        metric_col: 待检验的指标列（满意度评分、是否转化等）。
        test: auto / ttest / anova / chi2，默认 auto。
        filter: 过滤条件。
        alpha: 显著性水平，默认 0.05。
    """
    log.info("tool=significance_test group=%s metric=%s test=%s", group_col, metric_col, test)
    try:
        from scipy import stats as _stats
    except ImportError:
        return error_return(ImportError("需要 scipy：.venv/bin/pip install scipy"))

    try:
        dataset = ds.require_active()
        sub = dataset.apply_filter(filter)
        for c in (group_col, metric_col):
            if c not in sub.columns:
                return error_return(KeyError(f"列不存在：{c!r}"))

        sub = sub.dropna(subset=[group_col, metric_col])
        group_sizes = sub.groupby(group_col).size().to_dict()
        if len(group_sizes) < 2:
            return error_return(ValueError(f"{group_col!r} 至少需要 2 个分组，当前仅 {len(group_sizes)}"))

        is_numeric_metric = pd.api.types.is_numeric_dtype(sub[metric_col])
        # 自动选择检验类型
        if test == "auto":
            if is_numeric_metric:
                test = "ttest" if len(group_sizes) == 2 else "anova"
            else:
                test = "chi2"

        result: dict = {
            "test": test,
            "group_col": group_col,
            "metric_col": metric_col,
            "alpha": alpha,
            "group_sizes": {str(k): int(v) for k, v in group_sizes.items()},
        }
        if test == "chi2":
            ct = pd.crosstab(sub[group_col], sub[metric_col])
            chi2, p, dof, _ = _stats.chi2_contingency(ct)
            result.update({"statistic": round(float(chi2), 4), "p_value": round(float(p), 6), "dof": int(dof)})
        elif test == "ttest":
            groups = list(group_sizes.keys())
            if len(groups) != 2:
                return error_return(ValueError(f"ttest 要求正好 2 组，当前 {len(groups)} 组；考虑改用 anova"))
            a = sub[sub[group_col] == groups[0]][metric_col].astype(float)
            b = sub[sub[group_col] == groups[1]][metric_col].astype(float)
            t_stat, p = _stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
            result.update({
                "statistic": round(float(t_stat), 4),
                "p_value": round(float(p), 6),
                "means": {str(groups[0]): round(float(a.mean()), 4),
                          str(groups[1]): round(float(b.mean()), 4)},
            })
        elif test == "anova":
            groups_data = [sub[sub[group_col] == g][metric_col].astype(float).dropna().values
                           for g in group_sizes.keys()]
            f_stat, p = _stats.f_oneway(*groups_data)
            result.update({
                "statistic": round(float(f_stat), 4),
                "p_value": round(float(p), 6),
                "means": {str(g): round(float(sub[sub[group_col] == g][metric_col].mean()), 4)
                          for g in group_sizes.keys()},
            })
        else:
            return error_return(ValueError(f"不支持的 test={test!r}，可选 auto/ttest/anova/chi2"))

        # 解读
        sig = result["p_value"] < alpha
        result["significant"] = bool(sig)
        result["interpretation"] = (
            f"p={result['p_value']} {'<' if sig else '≥'} α={alpha}，"
            f"{'差异显著' if sig else '差异不显著'}"
        )

        # 小样本警告
        warnings = _small_sample_warnings(group_sizes, context="显著性检验分组")
        if warnings:
            result["warnings"] = warnings

        return safe_return(result, response_type=RESP_SIGNIFICANCE)
    except Exception as e:
        log.exception("significance_test 失败")
        return error_return(e)


GENERIC_TOOLS = [
    describe,
    value_counts,
    group_aggregate,
    cross_tab,
    sample_text,
    execute_pandas_code,
    plot,
    time_series,
    significance_test,
]
