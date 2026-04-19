#!/usr/bin/env python3
"""工具层回归测试：验证 response_type / self-healing / plot 三项改造。

直接调用 FunctionTool.on_invoke_tool，不经过 Agent / LLM，纯逻辑验证。
运行方式见 tests/README.md，或直接：
    .venv/bin/python tests/test_tools.py
    bash run_tests.sh
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.tool_context import ToolContext

from core import dataset as ds
from core.tools import GENERIC_TOOLS, safe_return, error_return


# ---------- 1. 构造测试数据集 ----------

df = pd.DataFrame({
    "性别": ["男", "女", "男", "女", "男", "女", "男", "女", "男", "女"],
    "年龄": [20, 25, 30, 35, 40, 22, 28, 33, 45, 27],
    "满意度": ["满意", "很满意", "一般", "不满意", "满意",
              "很满意", "一般", "满意", "很满意", "满意"],
    "满意度评分": [4, 5, 3, 2, 4, 5, 3, 4, 5, 4],
    "爱好": ["读书┋电影", "旅游", "读书", "电影┋音乐", "旅游┋读书",
             "音乐", "电影", "读书", "旅游", "读书┋音乐"],
    "评论": [
        "界面太乱了找不到按钮", "物流很快非常满意", "还行",
        "加载慢得要命根本没法用", "UI 不太友好看着累", "客服态度很好",
        "页面布局混乱找商品困难", "速度好慢啊卡得要命", "体验一般",
        "页面设计不直观很难上手",
    ],
    "提交时间": pd.to_datetime([
        "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-08", "2024-01-09",
        "2024-01-15", "2024-01-16", "2024-02-01", "2024-02-05", "2024-02-10",
    ]),
})


class _MiniDataset:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.name = "selftest"
        self.schema_summary = "selftest schema"

    def apply_filter(self, f: dict | None) -> pd.DataFrame:
        if not f:
            return self.df
        sub = self.df
        for k, v in f.items():
            if isinstance(v, list):
                sub = sub[sub[k].isin(v)]
            else:
                sub = sub[sub[k] == v]
        return sub


ds.ACTIVE = _MiniDataset(df)


# ---------- 2. 工具调用封装 ----------

TOOLS = {t.name: t for t in GENERIC_TOOLS}


async def call(name: str, **kwargs):
    tool = TOOLS[name]
    args_json = json.dumps(kwargs, ensure_ascii=False)
    ctx = ToolContext(
        context=None,
        tool_name=name,
        tool_call_id=f"test-{name}",
        tool_arguments=args_json,
    )
    raw = await tool.on_invoke_tool(ctx, args_json)
    return raw if isinstance(raw, dict) else json.loads(raw)


# ---------- 3. 断言辅助 ----------

_passed, _failed = 0, 0


def expect(cond: bool, label: str, detail: str = "") -> None:
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  ✅ {label}")
    else:
        _failed += 1
        print(f"  ❌ {label}  {detail}")


# ---------- 4. 测试用例 ----------

async def test_response_type_tagging():
    print("\n[1] response_type 类型标注")
    r = await call("describe")
    expect(r.get("response_type") == "overview", "describe → overview", str(r)[:120])

    r = await call("value_counts", column="满意度")
    expect(r.get("response_type") == "distribution", "value_counts → distribution")
    expect(isinstance(r.get("items"), list) and r["items"], "items 非空")

    r = await call("value_counts", column="爱好")
    expect(r.get("multi_select") is True, "爱好 列自动识别多选")

    r = await call("group_aggregate", group_by="性别", agg="count")
    expect(r.get("response_type") == "table", "group_aggregate → table")

    r = await call("cross_tab", row_dim="性别", col_dim="满意度")
    expect(r.get("response_type") == "table", "cross_tab → table")

    r = await call("sample_text", column="爱好", n=3)
    expect(r.get("response_type") == "samples", "sample_text → samples")

    # scalar 分支
    r = await call("execute_pandas_code", code="result = int(df['年龄'].mean())")
    expect(r.get("response_type") == "scalar", "execute_pandas_code scalar")
    expect(isinstance(r.get("result"), int), f"result 为 int: {r.get('result')!r}")

    # table 分支
    r = await call(
        "execute_pandas_code",
        code="result = df.groupby('性别')['年龄'].mean().reset_index()",
    )
    expect(r.get("response_type") == "table", "execute_pandas_code table")


async def test_self_healing_error():
    print("\n[2] self-healing 结构化错误")

    # 2.1 列不存在
    r = await call("value_counts", column="不存在的列")
    expect(r.get("response_type") == "error", "列不存在 → error")
    expect("error_type" in r, "带 error_type")
    expect("traceback_tail" in r, "带 traceback_tail")
    expect("hint" in r, "带 hint")

    # 2.2 pandas 代码 NameError
    r = await call("execute_pandas_code", code="result = undefined_var + 1")
    expect(r.get("response_type") == "error", "NameError → error")
    expect(r.get("error_type") == "NameError", f"error_type=NameError 实际={r.get('error_type')!r}")
    expect("code_preview" in r, "错误回传包含 code_preview（供 Agent 看到原代码）")

    # 2.3 安全黑名单命中
    r = await call("execute_pandas_code", code="import os\nresult = 1")
    expect(r.get("response_type") == "error", "禁用片段 → error")
    expect(r.get("error_type") == "SecurityError", "命中 SecurityError")


async def test_plot_tool():
    print("\n[3] plot 工具")

    # bar
    r = await call("plot", kind="bar", x="满意度")
    expect(r.get("response_type") == "chart", "bar → chart")
    expect(r.get("kind") == "bar" and isinstance(r.get("data"), list) and r["data"],
           f"bar data 有效: {len(r.get('data') or [])} 项")
    expect(all("x" in d and "y" in d for d in r["data"]), "每项含 x/y")

    # pie
    r = await call("plot", kind="pie", x="满意度", top_n=3)
    expect(r.get("response_type") == "chart", "pie → chart")
    expect(len(r["data"]) <= 3, f"pie top_n 生效: {len(r['data'])}")

    # line 带 color + agg=mean
    r = await call("plot", kind="line", x="性别", y="年龄", agg="mean")
    expect(r.get("response_type") == "chart", "line+mean → chart")
    expect(r.get("y") == "mean(年龄)", f"y_name={r.get('y')!r}")

    # hist 数值列
    r = await call("plot", kind="hist", x="年龄")
    expect(r.get("response_type") == "chart", "hist → chart")
    expect(isinstance(r.get("values"), list) and len(r["values"]) > 0, "hist values 非空")

    # hist 用到分类列应报错
    r = await call("plot", kind="hist", x="性别")
    expect(r.get("response_type") == "error", "hist + 分类列 → error")

    # 非法 kind
    r = await call("plot", kind="radar", x="性别")
    expect(r.get("response_type") == "error", "非法 kind → error")

    # agg 需要 y 但缺失
    r = await call("plot", kind="bar", x="性别", agg="sum")
    expect(r.get("response_type") == "error", "agg=sum 无 y → error")

    # 过滤 + color
    r = await call("plot", kind="bar", x="性别", color="满意度",
                   filter={"性别": "男"})
    expect(r.get("response_type") == "chart", "bar 带 color + filter → chart")
    expect(all(d["x"] == "男" for d in r["data"]), "filter 生效")


async def test_helpers_direct():
    print("\n[4] safe_return / error_return 直接调用")
    r = safe_return({"table": [{"a": 1}]}, response_type="table")
    expect(r.get("response_type") == "table" and r.get("table"), "safe_return 注入 response_type")

    r = error_return(ValueError("boom"), code="x=1", hint="自定义提示")
    expect(r["response_type"] == "error" and r["error_type"] == "ValueError", "error_return 基本字段")
    expect(r["hint"] == "自定义提示" and r["code_preview"] == "x=1", "error_return 自定义参数")


async def test_time_series():
    print("\n[5] time_series 时间维度分析")

    r = await call("time_series", date_col="提交时间", freq="W")
    expect(r.get("response_type") == "chart", "time_series 周维度 → chart")
    expect(r.get("kind") == "line", "time_series 是折线图")
    expect(isinstance(r.get("data"), list) and r["data"], f"按周聚合返回数据点: {len(r.get('data') or [])}")

    r = await call("time_series", date_col="提交时间", metric_col="满意度评分",
                   agg="mean", freq="M")
    expect(r.get("response_type") == "chart" and r.get("y") == "mean(满意度评分)",
           f"月度均值折线: y={r.get('y')!r}")

    r = await call("time_series", date_col="提交时间", freq="W", group_by="性别")
    expect(r.get("response_type") == "chart" and r.get("color") == "性别", "带分组的多系列折线")
    expect(any("color" in d for d in r.get("data") or []), "data 项含 color 字段")

    # 非日期列报错
    r = await call("time_series", date_col="满意度", freq="D")
    expect(r.get("response_type") == "error", "非日期列 → error")

    # 非法 freq
    r = await call("time_series", date_col="提交时间", freq="XYZ")
    expect(r.get("response_type") == "error", "非法 freq → error")


async def test_significance_test():
    print("\n[6] significance_test 显著性检验")

    # 数值指标 + 二分组 → ttest
    r = await call("significance_test", group_col="性别", metric_col="满意度评分")
    expect(r.get("response_type") == "significance" and r.get("test") == "ttest",
           f"auto 二分组数值 → ttest (response_type=significance): {r.get('test')!r}")
    expect("p_value" in r and "statistic" in r, "含 p_value / statistic")
    expect("interpretation" in r, "含 interpretation 解读")

    # 分类指标 → chi2
    r = await call("significance_test", group_col="性别", metric_col="满意度", test="chi2")
    expect(r.get("test") == "chi2" and "dof" in r, f"chi2 带 dof: {r}")

    # 单分组 → error
    r = await call("significance_test", group_col="性别", metric_col="满意度评分",
                   filter={"性别": "男"})
    expect(r.get("response_type") == "error", "单分组 → error")

    # 小样本 warnings（筛出只有 1 行的分组）
    r = await call("significance_test", group_col="性别", metric_col="满意度评分")
    expect("warnings" in r, f"10 行总样本应触发 warnings: keys={list(r.keys())}")


async def test_sample_text_upgrades():
    print("\n[7] sample_text 升级（去重/min_length/长评优先）")

    # 基本：默认去重 + min_length=5 会过滤"还行"
    r = await call("sample_text", column="评论", n=50)
    expect(r.get("response_type") == "samples", "samples")
    expect("还行" not in r["samples"], f"min_length 过滤 '还行': {r['samples'][:3]}")
    expect(r.get("matched") < r.get("total_non_empty"),
           f"有过滤发生: matched={r.get('matched')} total={r.get('total_non_empty')}")

    # dedup=False 保留全部（不测重复字符串，测长评优先）
    r = await call("sample_text", column="评论", n=3, sort_by_length=True, min_length=0)
    lens = [len(s) for s in r["samples"]]
    expect(lens == sorted(lens, reverse=True), f"长评优先: {lens}")

    # n 上限 100
    r = await call("sample_text", column="评论", n=500)
    expect(r.get("returned") <= 100, f"n 上限 100: returned={r.get('returned')}")


async def test_row_truncation_preserves_structure():
    print("\n[8.4] safe_return 超限时按行截断保留结构")
    from core.tools import MAX_RESULT_CHARS, safe_return

    # 造一个超限的 list[dict]：每行约 300 字符 × 200 行 ≈ 60000，远超 20000
    rows = [{"id": i, "name": f"商品{i}", "desc": "X" * 300} for i in range(200)]
    result = safe_return({"result": rows}, response_type="table")
    expect(result.get("response_type") == "table",
           f"截断后 response_type 应保留: {result.get('response_type')}")
    expect(isinstance(result.get("result"), list) and result["result"],
           f"截断后 result 应仍是非空 list: type={type(result.get('result'))}")
    expect(isinstance(result["result"][0], dict),
           f"截断后每行仍是 dict（结构保留）: {type(result['result'][0])}")
    expect(result.get("truncated") is True, f"应标记 truncated: {result.get('truncated')}")
    expect(result.get("original_rows") == 200,
           f"应记录原始行数 original_rows=200: {result.get('original_rows')}")
    expect(len(json.dumps(result, ensure_ascii=False)) <= MAX_RESULT_CHARS,
           f"截断后总大小应在预算内: {len(json.dumps(result, ensure_ascii=False))}")
    expect(len(result["result"]) < 200, f"截断后行数应少于原始: {len(result['result'])}")

    # 未超限时不应被标 truncated
    small = safe_return({"result": [{"a": 1}]}, response_type="table")
    expect(not small.get("truncated"), "小结果不应被截断标记")


async def test_execute_pandas_empty_warning():
    print("\n[8.5] execute_pandas_code 空结果警告")

    r = await call("execute_pandas_code",
                   code="result = df[df['性别'] == '外星人'].groupby('性别').size().reset_index(name='count')")
    expect(r.get("response_type") == "table" and r.get("result") == [],
           f"空 DataFrame 输出: {r.get('result')!r}")
    expect("warnings" in r, f"空结果应触发 warnings: keys={list(r.keys())}")


async def test_small_sample_warnings():
    print("\n[8] group_aggregate / value_counts 小样本警告")

    r = await call("group_aggregate", group_by="性别", agg="count")
    # 10 行总样本 × 2 分组 = 每组 5，< 30，应有 warnings
    expect("warnings" in r and r["warnings"], f"小样本分组应触发 warnings: {r.get('warnings')}")
    # 每行应带 n 字段（样本量）
    expect(all("n" in row for row in r.get("table", [])),
           "group_aggregate table 每行带 n 字段")

    r = await call("value_counts", column="满意度")
    expect("warnings" in r, f"value_counts 小样本应触发 warnings: keys={list(r.keys())}")


async def main():
    await test_response_type_tagging()
    await test_self_healing_error()
    await test_plot_tool()
    await test_helpers_direct()
    await test_time_series()
    await test_significance_test()
    await test_sample_text_upgrades()
    await test_execute_pandas_empty_warning()
    await test_small_sample_warnings()

    total = _passed + _failed
    print(f"\n结果：{_passed}/{total} 通过，{_failed} 失败")
    sys.exit(0 if _failed == 0 else 1)


if __name__ == "__main__":
    asyncio.run(main())
