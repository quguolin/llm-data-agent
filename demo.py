#!/usr/bin/env python3
"""通用对话式数据分析 Agent（基于 openai-agents + LiteLLM）

特性：
- 加载任意 xlsx/csv/tsv/parquet，自动推断 Schema
- 一套通用工具（describe/value_counts/group_aggregate/cross_tab/sample_text/execute_pandas_code）
- SYSTEM_PROMPT 根据当前数据集动态生成
- Lifecycle Hooks 采集耗时与 token
- 多模型支持（通过 LiteLLM 切 OpenAI/Claude/Gemini/本地）

CLI 用法：
    python demo.py                      # 用 data/ 目录下第一个数据文件
    python demo.py data/xxx.xlsx        # 指定文件
"""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import anyio
import pandas as pd
from agents import (
    Agent,
    AgentHooks,
    ModelSettings,
    Runner,
    RunContextWrapper,
    set_tracing_disabled,
)
from rich.console import Console
from rich.panel import Panel

# 注意：LitellmModel 放到 build_model() 内按需 import，避免首屏启动时加载 litellm（~6s）

from core import dataset as ds
from core.experience import format_fewshot_block, positive_examples
from core.llm_logger import install as install_llm_logger
from core.profiles import active_profile_hints
from core.tools import GENERIC_TOOLS

# 注：install_llm_logger() 改到 build_model() 内延迟调用，避免启动时触发 litellm 导入

# ============================================================
# 〇、日志初始化（保持不变）
# ============================================================

_PROJECT_ROOT = Path(__file__).parent


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("survey_agent")
    logger.handlers.clear()
    logger.propagate = False

    enabled = _env_bool("LOG_ENABLED", True)
    if not enabled:
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.CRITICAL + 1)
        return logger

    level_name = (os.getenv("LOG_LEVEL") or "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))

    log_dir = _PROJECT_ROOT / (os.getenv("LOG_DIR") or "log")
    log_dir.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    max_bytes = int(os.getenv("LOG_MAX_BYTES") or 5 * 1024 * 1024)
    backup = int(os.getenv("LOG_BACKUP_COUNT") or 5)
    fh = RotatingFileHandler(
        log_dir / "agent.log", maxBytes=max_bytes, backupCount=backup, encoding="utf-8",
    )
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    eh = RotatingFileHandler(
        log_dir / "error.log", maxBytes=max_bytes, backupCount=backup, encoding="utf-8",
    )
    eh.setLevel(logging.ERROR)
    eh.setFormatter(fmt)
    logger.addHandler(eh)

    return logger


log = _setup_logger()


# ============================================================
# 一、Lifecycle Hooks + RunStats（保持不变）
# ============================================================

@dataclass
class RunStats:
    tool_timings: list[dict] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_total: int = 0
    tokens_cached: int = 0
    run_started_at: float = 0.0
    run_duration: float = 0.0
    _t0: dict[str, float] = field(default_factory=dict)

    @property
    def tool_calls(self) -> int:
        return len(self.tool_timings)


class AnalystHooks(AgentHooks):
    async def on_start(self, ctx, agent) -> None:  # noqa: ANN001
        stats = getattr(ctx, "context", None)
        if isinstance(stats, RunStats):
            stats.run_started_at = time.time()
        log.info("[hook] run_start agent=%s", agent.name)

    async def on_end(self, ctx, agent, output) -> None:  # noqa: ANN001
        stats = getattr(ctx, "context", None)
        if isinstance(stats, RunStats) and stats.run_started_at:
            stats.run_duration = round(time.time() - stats.run_started_at, 3)
        log.info("[hook] run_end agent=%s", agent.name)

    async def on_tool_start(self, ctx, agent, tool) -> None:  # noqa: ANN001
        stats = getattr(ctx, "context", None)
        if isinstance(stats, RunStats):
            stats._t0[tool.name] = time.time()
        log.info("[hook] tool_start tool=%s", tool.name)

    async def on_tool_end(self, ctx, agent, tool, result) -> None:  # noqa: ANN001
        stats = getattr(ctx, "context", None)
        duration = 0.0
        if isinstance(stats, RunStats):
            t0 = stats._t0.pop(tool.name, time.time())
            duration = round(time.time() - t0, 3)
            stats.tool_timings.append({
                "tool": tool.name,
                "duration": duration,
                "result_size": len(str(result)),
            })
        log.info("[hook] tool_end tool=%s duration=%.3fs result_size=%d",
                 tool.name, duration, len(str(result)))


def _extract_usage_fields(usage: Any) -> tuple[int, int, int, int]:
    """从任意 usage 对象/字典中抽取 (input, output, total, cached) tokens。"""
    if usage is None:
        return 0, 0, 0, 0
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    t_in = get("input_tokens") or get("prompt_tokens") or 0
    t_out = get("output_tokens") or get("completion_tokens") or 0
    t_total = get("total_tokens") or (int(t_in or 0) + int(t_out or 0))

    # cached tokens 可能出现在 input_tokens_details.cached_tokens 或 prompt_tokens_details.cached_tokens
    t_cached = 0
    for key in ("input_tokens_details", "prompt_tokens_details"):
        details = get(key)
        if details is None:
            continue
        d_get = (lambda k, _d=details: _d.get(k)) if isinstance(details, dict) \
            else (lambda k, _d=details: getattr(_d, k, None))
        t_cached = d_get("cached_tokens") or 0
        if t_cached:
            break
    return int(t_in or 0), int(t_out or 0), int(t_total or 0), int(t_cached or 0)


def collect_usage(raw_responses: list, stats: RunStats) -> None:
    for i, resp in enumerate(raw_responses or []):
        usage = getattr(resp, "usage", None)
        t_in, t_out, t_total, t_cached = _extract_usage_fields(usage)
        log.info("[usage] resp#%d in=%d out=%d total=%d cached=%d | raw=%r",
                 i, t_in, t_out, t_total, t_cached, usage)
        stats.tokens_in += t_in
        stats.tokens_out += t_out
        stats.tokens_total += t_total
        stats.tokens_cached += t_cached


# ============================================================
# 二、Agent 构建（通用 System Prompt + 动态 instructions）
# ============================================================

SYSTEM_PROMPT_TEMPLATE = """你是一个专业的数据分析助手，当前加载了一份数据集。

{schema}

【工具使用规则】
1. 必须调用已提供的工具分析数据，不要凭空编造数字。
2. 列名参数必须使用上方 Schema 中的『精确列名』（含中文符号、全角标点），不得缩写或改写。
3. 过滤条件格式：{{<列名>: <值>}} 或 {{<列名>: [<值1>, <值2>]}}。
4. 常用工具：
   - describe：数据概览/统计量
   - value_counts：单列取值分布（自动出柱图）
   - group_aggregate：按列分组聚合（count/sum/mean/median/min/max，自动出柱图，返回值带每组样本量 n）
   - cross_tab：两维度交叉表
   - sample_text：抽取长文本样本（评论/备注/自由填写）。默认 n=10，**用户问"主要反馈/主要原因/常见不满"等需要归纳主题的问题时，传 n=50~80**，然后在回答里归并主题、估算占比、挑代表语录
   - plot：显式图表（bar/pie/line/hist）；**仅当用户明确要求饼图/折线/直方图时调用**，普通柱图走 value_counts / group_aggregate
   - time_series：按时间维度聚合（趋势分析），freq=D/W/M/Q/Y/H；用户问"按周/月看满意度"、"最近趋势"等时调用
   - significance_test：组间差异显著性检验（t 检验/ANOVA/卡方），用户问"男女/A组B组 是否真的有差异"时调用
   - execute_pandas_code：兜底，df/pd 变量已就绪，结果赋给 result

5. 错误自愈：任何工具返回 `response_type="error"` 时，请阅读 `traceback_tail` 与 `hint` 字段定位原因，修正参数或代码后**最多重试 2 次**；若仍失败，改用其他工具或如实告知用户.

6. 样本量与显著性：工具返回里若包含 `warnings` 字段，务必在回答中主动提醒"某分组样本量过小，结论仅供参考"；用户要做组间对比（AB 测试/男女/类目间差异）时，优先调 `significance_test` 给出 p 值与显著性结论，不要只比均值就下结论。

7. 文本归纳方法：调 `sample_text` 拿到评论样本后，**不要逐条复述**，要归并语义相似的表达（如"界面乱" vs "UI 不好用"→同一主题），输出格式建议：
   - ① 主题 A（约 X%，N 条）：代表语录 1 句
   - ② 主题 B（约 X%，N 条）：代表语录 1 句
   - …（最多 5 类，其他归为"其他"）。

8. 缺列处理：用户问的维度没有同名列时——**先检查 Schema 里的列名与样例值**，判断能否从现有列派生出该维度；可以派生就用 `execute_pandas_code` 现场算，不能派生就**如实告知用户"当前数据无此字段且无法从现有列推导"**，不要编造或强行用无关列凑答案。派生前务必用 `describe` 或 `sample_text` 确认 1-3 个真实值的格式。
{extra_hints}
【可视化能力】
- 所有工具输出都带 `response_type` 字段（overview/distribution/table/samples/chart/scalar），前端据此自动渲染表格+图表。
- 用户要求『画图 / 柱状图 / 可视化』时直接调用相应工具即可，饼图/折线/直方图用 plot。
- 严禁回答『我无法生成图片』。

【输出风格】
- 结论优先、数字支撑；中文回答。
- 要点 ≤3 用一句话；>3 用 markdown 列表。
- 发现数据异常（样本过小/缺失严重等）主动提示。
- **工具返回的 table/items/samples 已由前端自动渲染成表格，严禁在回答中用 markdown 表格或逐条列表复述原始记录**——只需一句话说明（如"已展示 20 条记录，详见下表"），或点出明细中的关键规律/异常。
- 若工具返回含 `truncated: True`，说明结果已按行截断但结构完整，前端仍能正常展示已保留的部分；请告知用户原始行数（`original_rows`）与展示行数，询问是否需要进一步筛选或分批查看。
"""


def _detect_dataset_hints(dataset: ds.Dataset | None) -> str:
    """根据数据集自身特征追加场景提示；无匹配特征时返回空串。"""
    if dataset is None:
        return ""
    hints: list[str] = []
    df = dataset.df

    # 1) 多选分隔符 ┋：典型问卷多选场景（扫全部非数值列）
    has_multi = False
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            if df[col].astype(str).str.contains("┋", na=False).any():
                has_multi = True
                break
        except Exception:
            continue
    if has_multi:
        hints.append("- 数据中存在 ┋ 分隔的多选值，value_counts 会自动拆分后再计数。")

    # 2) 含日期/时间列时，主动提示可按天/月维度聚合
    date_like = [c for c in df.columns
                 if pd.api.types.is_datetime64_any_dtype(df[c])
                 or ("时间" in str(c) or "日期" in str(c) or "date" in str(c).lower())]
    if date_like:
        hints.append(
            f"- 检测到日期/时间列（如 {date_like[:3]!r}），"
            "如需按天/月/小时维度统计，请用 execute_pandas_code 做 dt.date/dt.hour 分组。"
        )

    if not hints:
        return ""
    return "\n【数据集特征提示】\n" + "\n".join(hints) + "\n"


def build_dynamic_instructions(ctx: RunContextWrapper[Any], agent: Agent) -> str:
    """每次 run 时根据当前活跃数据集生成 system prompt。

    组装顺序：基础模板 + 通用特征提示（日期/多选） + 业务 profile 提示 + 高置信度 few-shot。
    few-shot 只注入置信度 ≥ 0.8 的获赞样例，避免低质反馈污染 ICL。
    """
    dataset = ds.ACTIVE
    schema = dataset.schema_summary if dataset else "【警告】尚未加载数据集"
    extra = _detect_dataset_hints(dataset)
    profile_hint = active_profile_hints(dataset)
    if profile_hint:
        extra = (extra or "\n") + profile_hint + "\n"
    if dataset is not None:
        examples = positive_examples(dataset.name)
        block = format_fewshot_block(examples)
        if block:
            extra = (extra or "\n") + "\n" + block
    return SYSTEM_PROMPT_TEMPLATE.format(schema=schema, extra_hints=extra)


def build_model():
    # 延迟导入：litellm 首次 import ~6s，只在需要时才付出
    from agents.extensions.models.litellm_model import LitellmModel
    install_llm_logger()  # 同时挂载 litellm 日志探针

    model_name = os.getenv("LLM_MODEL") or "gpt-4o"
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL") or None
    log.info("构建模型：model=%s base_url=%s", model_name, base_url)
    return LitellmModel(model=model_name, api_key=api_key, base_url=base_url)


def build_agent() -> Agent:
    """构建通用分析 Agent。System prompt 根据当前 ACTIVE 数据集动态生成。"""
    return Agent(
        name="data_analyst",
        instructions=build_dynamic_instructions,
        tools=GENERIC_TOOLS,
        model=build_model(),
        hooks=AnalystHooks(),
        model_settings=ModelSettings(include_usage=True),
    )


# ============================================================
# 三、默认数据集加载
# ============================================================

def _pick_default_file() -> Path | None:
    """从 data/ 目录选第一个可识别的数据文件。"""
    data_dir = _PROJECT_ROOT / "data"
    if not data_dir.exists():
        return None
    for suffix in (".xlsx", ".xls", ".csv", ".tsv", ".parquet"):
        for p in sorted(data_dir.glob(f"*{suffix}")):
            if p.name.startswith((".", "~$")):  # 跳过 Office 临时锁文件
                continue
            return p
    return None


def load_default_dataset(path: Path | None = None) -> ds.Dataset:
    path = path or _pick_default_file()
    if path is None:
        raise FileNotFoundError("未指定数据文件，且 data/ 目录下未找到可用文件")
    dataset = ds.load_file(path)
    ds.set_active(dataset)
    log.info("加载默认数据集：%s shape=%s", path.name, dataset.df.shape)
    return dataset


# ============================================================
# 四、CLI 主循环
# ============================================================

async def main() -> None:
    console = Console()

    # 解析 CLI 参数（第一个位置参数为数据文件路径）
    custom_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    dataset = load_default_dataset(custom_path)

    if _env_bool("DISABLE_TRACING", True):
        set_tracing_disabled(True)

    console.print(Panel.fit(
        "[bold cyan]通用数据分析 Agent[/bold cyan]\n"
        f"数据集：[yellow]{dataset.name}[/yellow]  "
        f"[green]{len(dataset.df):,}[/green] 行 × [green]{len(dataset.df.columns)}[/green] 列\n"
        f"模型：[yellow]{os.getenv('LLM_MODEL') or 'gpt-4o'}[/yellow]\n"
        "命令：[yellow]exit[/yellow] 退出 · [yellow]/schema[/yellow] 查看 Schema · "
        "[yellow]/reset[/yellow] 清空上下文",
        border_style="cyan",
    ))

    agent = build_agent()
    history: list[dict] = []

    while True:
        try:
            console.print()
            user_input = console.input("[bold green]你:[/bold green] ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                console.print("[yellow]再见！[/yellow]")
                break
            if user_input == "/schema":
                console.print(Panel(dataset.schema_summary, title="Schema", border_style="magenta"))
                continue
            if user_input in {"/reset", "/clear", "/new"}:
                history = []
                console.print("[yellow]✓ 已清空上下文[/yellow]")
                continue

            current_input = history + [{"role": "user", "content": user_input}]
            console.print()
            stats = RunStats()
            result = Runner.run_streamed(agent, input=current_input, context=stats)

            printed_header = False
            async for event in result.stream_events():
                if event.type == "raw_response_event":
                    data = event.data
                    delta = getattr(data, "delta", None)
                    ev_type = getattr(data, "type", "")
                    if delta and ev_type == "response.output_text.delta":
                        if not printed_header:
                            console.print("[bold blue]Assistant:[/bold blue]", end=" ")
                            printed_header = True
                        console.print(delta, end="", highlight=False)
                    continue
                if event.type == "run_item_stream_event":
                    item = event.item
                    if item.type == "tool_call_item":
                        raw = item.raw_item
                        name = getattr(raw, "name", "?")
                        args = getattr(raw, "arguments", "")
                        args_preview = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                        if len(args_preview) > 160:
                            args_preview = args_preview[:160] + "..."
                        console.print(f"[dim]🔧 {name}({args_preview})[/dim]")

            console.print()
            history = result.to_input_list()
            collect_usage(getattr(result, "raw_responses", None) or [], stats)
            console.print(
                f"[dim]完成 | {stats.run_duration}s | 工具 {stats.tool_calls} 次"
                f" | tokens in/out/total={stats.tokens_in}/{stats.tokens_out}/{stats.tokens_total}[/dim]"
            )
        except KeyboardInterrupt:
            console.print("\n[yellow]再见！[/yellow]")
            break
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]错误：[/red] {e}")
            log.exception("主循环异常")


if __name__ == "__main__":
    anyio.run(main)
