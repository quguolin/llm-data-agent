#!/usr/bin/env python3
"""真数据集冒烟脚本：在 data/ 目录下第一个数据文件上跑 time_series /
significance_test / sample_text 三个新工具，肉眼验收输出。

不跑 LLM，直接调 FunctionTool.on_invoke_tool，几秒内完成。
运行：.venv/bin/python tests/smoke_live.py
"""
from __future__ import annotations

import asyncio
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.tool_context import ToolContext

from core import dataset as ds
from core.tools import GENERIC_TOOLS


# ---------- 加载真数据 ----------

files = sorted(glob.glob("data/*.xlsx") + glob.glob("data/*.csv"))
if not files:
    print("❌ data/ 下无数据文件")
    sys.exit(2)

dataset = ds.load_file(Path(files[0]))
ds.set_active(dataset)

print(f"▶ 数据集：{dataset.name}  shape={dataset.df.shape}")
print(f"  categorical: {dataset.categorical_cols[:8]}")
print(f"  numeric:     {dataset.numeric_cols[:8]}")
print(f"  date_cols:   {dataset.date_cols}")
print(f"  text_cols:   {dataset.text_cols[:3]}")
print()


# ---------- 工具调用封装 ----------

TOOLS = {t.name: t for t in GENERIC_TOOLS}


async def call(name: str, **kwargs):
    tool = TOOLS[name]
    args = json.dumps(kwargs, ensure_ascii=False)
    ctx = ToolContext(
        context=None, tool_name=name, tool_call_id=f"smoke-{name}",
        tool_arguments=args,
    )
    raw = await tool.on_invoke_tool(ctx, args)
    return raw if isinstance(raw, dict) else json.loads(raw)


def dump(label: str, result: dict, keys: list[str] | None = None, max_data: int = 3):
    """精简打印：只展示关键字段 + data 前 N 条。"""
    print(f"=== {label} ===")
    if result.get("response_type") == "error":
        print(f"  ❌ error={result.get('error_type')}: {result.get('error')}")
        print(f"     hint={result.get('hint')}")
        return
    shown = {k: result[k] for k in (keys or []) if k in result}
    for k, v in shown.items():
        print(f"  {k}: {v}")
    data = result.get("data")
    if isinstance(data, list) and data:
        print(f"  data[:{max_data}]:")
        for d in data[:max_data]:
            print(f"    {d}")
        if len(data) > max_data:
            print(f"    ... 共 {len(data)} 项")
    samples = result.get("samples")
    if isinstance(samples, list) and samples:
        print(f"  samples[:{max_data}]:")
        for s in samples[:max_data]:
            print(f"    - {s[:80]}")
    warnings = result.get("warnings")
    if warnings:
        print(f"  ⚠️  warnings:")
        for w in warnings[:3]:
            print(f"    · {w}")
    print()


async def main():
    # 挑一个日期列 + 一个分类列 + 一个文本列做演示
    date_col = dataset.date_cols[0] if dataset.date_cols else None
    cat_col = next((c for c in dataset.categorical_cols if dataset.df[c].nunique() >= 2), None)
    text_col = dataset.text_cols[0] if dataset.text_cols else None

    # ---------- 1. time_series ----------
    if date_col:
        r = await call("time_series", date_col=date_col, freq="D")
        dump(f"[1.1] 按日期 {date_col!r} 的提交量日趋势", r,
             keys=["kind", "title", "x", "y", "freq"])

        r = await call("time_series", date_col=date_col, freq="W")
        dump(f"[1.2] 周聚合", r, keys=["kind", "title", "freq"])

        if cat_col:
            r = await call("time_series", date_col=date_col, freq="W",
                           group_by=cat_col, top_n_groups=3)
            dump(f"[1.3] 按 {cat_col!r} 分组的周趋势", r,
                 keys=["kind", "title", "color", "freq"])
    else:
        print("⚠️  无日期列，跳过 time_series\n")

    # ---------- 2. significance_test ----------
    # 需要至少两列：一个分组列 + 一个指标列
    if cat_col and dataset.numeric_cols:
        # 用 describe 找一个有合理取值范围的数值列
        metric = next((c for c in dataset.numeric_cols if dataset.df[c].nunique() > 3), None)
        if metric:
            r = await call("significance_test", group_col=cat_col, metric_col=metric)
            dump(f"[2.1] 显著性检验：{cat_col!r} 组间的 {metric!r} 差异", r,
                 keys=["test", "statistic", "p_value", "significant",
                       "interpretation", "group_sizes", "means"])

    # 分类 × 分类：卡方
    if len(dataset.categorical_cols) >= 2:
        c1, c2 = dataset.categorical_cols[0], dataset.categorical_cols[1]
        r = await call("significance_test", group_col=c1, metric_col=c2, test="chi2")
        dump(f"[2.2] 卡方：{c1!r} 与 {c2!r} 是否独立", r,
             keys=["test", "statistic", "p_value", "dof", "significant",
                   "interpretation"])

    # ---------- 3. sample_text（升级版） ----------
    if text_col:
        r = await call("sample_text", column=text_col, n=20)
        dump(f"[3.1] 文本采样 n=20：{text_col!r}（默认 dedup + min_length=5 + 长评优先）", r,
             keys=["total_non_empty", "matched", "returned"])

        r = await call("sample_text", column=text_col, n=5, min_length=0, dedup=False)
        dump(f"[3.2] 关闭过滤对比", r,
             keys=["total_non_empty", "matched", "returned"])
    else:
        print("⚠️  无文本列，跳过 sample_text\n")

    # ---------- 4. group_aggregate 小样本 warnings ----------
    if cat_col:
        r = await call("group_aggregate", group_by=cat_col, agg="count")
        dump(f"[4] 分组样本量（看 warnings 是否触发）", r,
             keys=["group_by", "agg"])


if __name__ == "__main__":
    asyncio.run(main())
